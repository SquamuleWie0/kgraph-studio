"""OpenRouter Batch API client for offline reader evaluations.

Batch jobs can take minutes or hours.  Every submission is persisted by a hash
of its request bodies, so rerunning the same command resumes the existing job
instead of paying for it twice.  API keys are never written to disk.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .llm import LLM, LLMError, load_env
from .openrouter_transport import openrouter_transport


TERMINAL = {"completed", "failed", "expired", "cancelled"}
TRANSIENT_NETWORK_ERRORS = (
    urllib.error.URLError,
    TimeoutError,
    ConnectionError,
    http.client.RemoteDisconnected,
)
# Smaller shards make a provider tail or expiry affect at most a small part of
# a run.  OpenRouter permits up to 150, but a full evaluation must favour
# resumability over the slightly lower submission count.
MAX_REQUESTS_PER_BATCH = 50
SYNC_FALLBACK_ATTEMPTS = 5
SYNC_FALLBACK_BACKOFF_SECONDS = (5, 10, 20, 40)
# ``complete_many`` may poll several Batch shards concurrently, and each shard
# can independently enter synchronous recovery.  A per-shard worker limit alone
# therefore multiplies the actual outbound concurrency (e.g. 4 shards x 4
# workers = 16 requests), which is too aggressive for proxied OpenRouter runs.
# Keep one process-wide cap across all client instances and all shards.
SYNC_FALLBACK_MAX_CONCURRENCY = 4
_SYNC_FALLBACK_SEMAPHORE = threading.BoundedSemaphore(SYNC_FALLBACK_MAX_CONCURRENCY)


def batch_model_slug(model: str) -> str:
    """The submit API takes the normal slug; ``:batch`` selects its price tier."""
    return model[:-len(":batch")] if model.endswith(":batch") else model


class OpenRouterBatch:
    """A small, resumable adapter exposing ``complete_many`` to ``Reader``."""

    def __init__(self, model: str, api_key: str, base_url: str,
                 state_dir: str | Path, poll_seconds: float = 10.0,
                 timeout_seconds: float = 86400.0, proxy_url: str | None = None,
                 event_callback=None, sync_fallback_workers: int = 0,
                 batch_workers: int = 1, max_requests_per_batch: int | None = None,
                 stall_timeout_seconds: float = 1800.0,
                 stalled_sync_fallback_workers: int = 0,
                 allow_unresolved_fallbacks: bool = False):
        load_env()
        load_env(Path.home() / ".config/kg-graphrag/openrouter.env")
        self._open = openrouter_transport(proxy_url)
        api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            raise LLMError("OpenRouter Batch needs OPENROUTER_API_KEY")
        if not 0 < poll_seconds <= 60 or timeout_seconds < 0:
            raise ValueError("poll_seconds must be in (0, 60]; timeout must be nonnegative")
        if not 1 <= batch_workers <= 8:
            raise ValueError("batch_workers must be between 1 and 8")
        max_requests_per_batch = (MAX_REQUESTS_PER_BATCH if max_requests_per_batch is None
                                  else max_requests_per_batch)
        if not 1 <= max_requests_per_batch <= 150:
            raise ValueError("max_requests_per_batch must be between 1 and 150")
        if stall_timeout_seconds < 0:
            raise ValueError("stall_timeout_seconds must be nonnegative")
        if not 0 <= stalled_sync_fallback_workers <= 8:
            raise ValueError("stalled_sync_fallback_workers must be between 0 and 8")
        self.model = model if model.endswith(":batch") else model + ":batch"
        self.submit_model = batch_model_slug(model)
        self.key = api_key
        self.base_url = base_url.rstrip("/")
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.poll_seconds = poll_seconds
        self.timeout_seconds = timeout_seconds
        self.event_callback = event_callback
        self.sync_fallback_workers = sync_fallback_workers
        self.batch_workers = batch_workers
        self.max_requests_per_batch = max_requests_per_batch
        self.stall_timeout_seconds = stall_timeout_seconds
        self.stalled_sync_fallback_workers = stalled_sync_fallback_workers
        self.allow_unresolved_fallbacks = allow_unresolved_fallbacks
        self.proxy_url = proxy_url
        self.calls = 0
        self.request_attempts = 0
        self.usage_missing_requests = 0
        self.failed = 0
        self.in_tokens = 0
        self.out_tokens = 0
        self.cost = 0.0
        self.errors: dict[str, int] = {}
        self.batch_ids: list[str] = []
        self._request_metadata: dict[str, dict] = {}
        self._usage_lock = threading.Lock()

    @staticmethod
    def _meta(data: dict | None, status: str = "exact_provider_usage") -> dict:
        data = data or {}
        return {
            "measurement_status": status,
            "prompt_tokens": data.get("prompt_tokens"),
            "completion_tokens": data.get("completion_tokens"),
            "cost_usd": data.get("cost_usd", data.get("cost")),
            "duration_ms": data.get("duration_ms"),
            "generation_id": data.get("generation_id", data.get("id")),
            "attempts": data.get("attempts"),
        }

    def metadata_for(self, request: dict) -> dict:
        key = self._hash([request], self.submit_model)
        if key in self._request_metadata:
            return dict(self._request_metadata[key])
        path = self.state_dir / ("response-" + key + ".json")
        if not path.exists():
            return self._meta(None, "missing")
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return self._meta(None, "corrupt")
        return dict(saved.get("metadata") or self._meta(None, "missing_historical_usage"))

    def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Authorization": f"Bearer {self.key}",
                     "Content-Type": "application/json"},
            method=method,
        )
        try:
            with self._open(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "ignore")[:500]
            raise LLMError(f"OpenRouter Batch HTTP {exc.code}: {detail}") from exc

    def _get_status(self, batch_id: str) -> dict:
        # GET is safe to retry; POST intentionally is not. A freshly accepted
        # batch can briefly return 404 before it is visible to status readers.
        for attempt in range(5):
            try:
                return self._request("GET", f"/batches/{batch_id}")
            except LLMError as exc:
                cause = exc.__cause__
                transient_http = (isinstance(cause, urllib.error.HTTPError)
                                  and cause.code in (404, 429, 500, 502, 503, 504))
                transient_network = (isinstance(cause, TRANSIENT_NETWORK_ERRORS)
                                     and not isinstance(cause, urllib.error.HTTPError))
                if not (transient_http or transient_network):
                    raise
                if attempt == 4:
                    raise
            except TRANSIENT_NETWORK_ERRORS:
                if attempt == 4:
                    raise
            time.sleep(min(2 ** attempt, 10))
        raise AssertionError("unreachable")

    @staticmethod
    def _hash(requests: list[dict], model: str) -> str:
        # The model is already a top-level part of the cache identity.  Ignore
        # a redundant per-row body.model so adding the field required by some
        # multi-request dispatchers does not orphan or resubmit an older paid
        # Batch created before that wire-format fix.
        canonical = []
        for request in requests:
            request = dict(request)
            body = request.get("body")
            if isinstance(body, dict) and "model" in body:
                body = dict(body)
                body.pop("model", None)
                request["body"] = body
            canonical.append(request)
        raw = json.dumps({"model": model, "requests": canonical},
                         sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def _state_path(self, request_hash: str) -> Path:
        return self.state_dir / f"{request_hash}.json"

    def _response_path(self, request: dict) -> Path:
        """Return the durable per-request receipt path.

        Receipts are written while parsing the provider result, before the
        caller receives the complete batch. This keeps usage/cost metadata
        recoverable if the process is interrupted between polling and cache
        assembly.
        """
        return self.state_dir / ("response-" + self._hash([request], self.submit_model) + ".json")

    def _request_batch_hash(self, requests: list[dict]) -> str:
        bodies = []
        for index, item in enumerate(requests):
            messages = ([{"role": "system", "content": item["system"]}]
                        if item.get("system") else [])
            messages.append({"role": "user", "content": item["prompt"]})
            body = {
                "custom_id": f"request-{index}",
                "body": {
                    "model": self.submit_model,
                    "messages": messages,
                    "temperature": item.get("temperature", 0.0),
                    "max_tokens": item.get("max_tokens", 512),
                },
            }
            for parameter in ("reasoning_effort", "reasoning"):
                if item.get(parameter) is not None:
                    body["body"][parameter] = item[parameter]
            bodies.append(body)
        return self._hash(bodies, self.submit_model)

    def _save_state(self, path: Path, data: dict) -> None:
        safe = {
            "request_hash": data.get("request_hash"),
            "batch_id": data.get("batch_id"),
            "model": self.model,
            "status": data.get("status"),
            "updated_at": int(time.time()),
        }
        for key in ("progress_completed", "progress_failed", "progress_since", "retry_of",
                    "request_hashes"):
            if key in data:
                safe[key] = data[key]
        self._atomic_json(path, safe)

    @staticmethod
    def _atomic_json(path: Path, data: dict) -> None:
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path)

    def _record_error(self, message: str) -> None:
        message = message[:200]
        with self._usage_lock:
            self.failed += 1
            self.errors[message] = self.errors.get(message, 0) + 1

    def complete_many(self, requests: list[dict]) -> list[str]:
        # Persist each paid response before Reader starts writing its stage cache.
        # A crash during those writes may leave a different subset on the next run.
        paths = [self._response_path(request) for request in requests]
        outputs = []
        for request, path in zip(requests, paths, strict=True):
            if not path.exists():
                outputs.append("")
                continue
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                saved = {}
            outputs.append(saved.get("text", ""))
            key = self._hash([request], self.submit_model)
            self._request_metadata[key] = dict(
                saved.get("metadata") or self._meta(None, "missing_historical_usage"))
        missing = [i for i, output in enumerate(outputs) if not output]
        if missing:
            stalled_hashes: set[str] = set()
            stalled_batches: set[str] = set()
            for state_path in self.state_dir.glob("*.json"):
                if state_path.name.startswith("response-"):
                    continue
                try:
                    state = json.loads(state_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if state.get("status") == "stalled":
                    stalled_hashes.update(state.get("request_hashes") or [])
                    if state.get("batch_id"):
                        stalled_batches.add(str(state["batch_id"]))
            stalled_indices = [
                index for index in missing
                if self._hash([requests[index]], self.submit_model) in stalled_hashes
            ]
            if stalled_indices:
                if not self.stalled_sync_fallback_workers:
                    raise LLMError(
                        "missing requests belong to a previously stalled Batch "
                        f"({', '.join(sorted(stalled_batches))}); refusing duplicate "
                        "submission. Explicitly enable synchronous fallback to recover."
                    )
                self._complete_missing_sync(
                    requests, stalled_indices, paths, outputs,
                    workers=self.stalled_sync_fallback_workers,
                )
                if any(not outputs[index] for index in stalled_indices):
                    unresolved = [index for index in stalled_indices if not outputs[index]]
                    if not self.allow_unresolved_fallbacks:
                        raise LLMError("synchronous fallback left stalled Batch rows missing")
                    if self.event_callback:
                        self.event_callback({
                            "event": "stalled_batch_unresolved_allowed",
                            "count": len(unresolved),
                            "request_hashes": [
                                self._hash([requests[index]], self.submit_model)
                                for index in unresolved
                            ],
                            "note": "caller must retain an explicit planner/read error trace",
                        })
                stalled_set = set(stalled_indices)
                missing = [index for index in missing if index not in stalled_set]
        if missing and self.sync_fallback_workers:
            self._complete_missing_sync(requests, missing, paths, outputs)
            return outputs
        # Before applying the smaller default shard size, reconnect to existing
        # larger paid shards from older runs. This is crucial for resumability:
        # splitting an in-flight 150-row batch into three new 50-row batches
        # would otherwise create duplicate provider calls.
        chunks: list[list[int]] = []
        cursor = 0
        while cursor < len(missing):
            reused = False
            for width in range(min(150, len(missing) - cursor),
                               self.max_requests_per_batch, -1):
                candidate_indices = missing[cursor:cursor + width]
                request_hash = self._request_batch_hash(
                    [requests[index] for index in candidate_indices]
                )
                if self._state_path(request_hash).exists():
                    chunks.append(candidate_indices)
                    cursor += width
                    reused = True
                    break
            if reused:
                continue
            width = min(self.max_requests_per_batch, len(missing) - cursor)
            chunks.append(missing[cursor:cursor + width])
            cursor += width

        def run_chunk(chunk: list[int]) -> tuple[list[int], list[str]]:
            return chunk, self._complete_many([requests[i] for i in chunk])

        if self.batch_workers == 1 or len(chunks) <= 1:
            completed_chunks = map(run_chunk, chunks)
            for chunk, fresh in completed_chunks:
                self._store_chunk_receipts(chunk, fresh, requests, paths, outputs)
        else:
            # Queries within one planner wave are independent. Keep a bounded
            # number of provider batches in flight without changing row order.
            with ThreadPoolExecutor(max_workers=self.batch_workers) as pool:
                futures = [pool.submit(run_chunk, chunk) for chunk in chunks]
                for future in as_completed(futures):
                    chunk, fresh = future.result()
                    self._store_chunk_receipts(chunk, fresh, requests, paths, outputs)
        return outputs

    def _store_chunk_receipts(self, chunk: list[int], fresh: list[str],
                              requests: list[dict], paths: list[Path],
                              outputs: list[str]) -> None:
        for i, output in zip(chunk, fresh, strict=True):
            if output:
                metadata = self.metadata_for(requests[i])
                if metadata.get("measurement_status") == "missing":
                    metadata["measurement_status"] = "provider_usage_missing"
                self._request_metadata[self._hash([requests[i]], self.submit_model)] = metadata
                self._atomic_json(paths[i], {"text": output, "metadata": metadata})
            outputs[i] = output

    def _sync_one(self, request: dict) -> tuple[str, int, int, float, dict]:
        in_tokens = 0
        out_tokens = 0
        cost = 0.0
        call_metadata: list[dict] = []
        last_error: Exception = LLMError("synchronous fallback failed")
        for attempt in range(1, SYNC_FALLBACK_ATTEMPTS + 1):
            llm = LLM(
                model=self.submit_model,
                provider="openai",
                base_url=self.base_url,
                api_key=self.key,
                timeout=300,
                retries=3,
                proxy_url=self.proxy_url,
            )
            output = ""
            try:
                output = llm.complete(
                    request["prompt"],
                    system=request.get("system"),
                    temperature=request.get("temperature", 0.0),
                    max_tokens=request.get("max_tokens", 512),
                ).strip()
                if output:
                    current_metadata = dict(getattr(llm, "last_request", {}) or {})
                    attempts_metadata = call_metadata + [current_metadata]
                    in_tokens += llm.in_tokens
                    out_tokens += llm.out_tokens
                    cost += float(llm.cost)
                    metadata = {
                        "measurement_status": (
                            "exact_provider_usage"
                            if all(item.get("status") == "ok" and
                                   isinstance(item.get("prompt_tokens"), (int, float)) and
                                   isinstance(item.get("completion_tokens"), (int, float))
                                   for item in attempts_metadata)
                            else "partial_provider_usage" if in_tokens or out_tokens or cost
                            else "provider_usage_missing"
                        ),
                        "prompt_tokens": in_tokens, "completion_tokens": out_tokens,
                        "cost_usd": cost,
                        "duration_ms": sum(
                            int(item.get("duration_ms") or 0)
                            for item in attempts_metadata),
                        "generation_id": current_metadata.get("generation_id"),
                        "attempts": sum(int(item.get("attempts") or 0)
                                        for item in attempts_metadata),
                        "fallback_attempts": len(call_metadata) + 1,
                        "request_attempts": attempts_metadata,
                    }
                    return output, in_tokens, out_tokens, cost, metadata
                last_error = LLMError("empty synchronous fallback response")
            except Exception as exc:
                last_error = exc
            finally:
                request_metadata = dict(getattr(llm, "last_request", {}) or {})
                call_metadata.append(request_metadata)
                # Providers may bill an empty or failed generation. Preserve
                # any usage returned before retrying so the run cost is honest.
                if not output:
                    in_tokens += llm.in_tokens
                    out_tokens += llm.out_tokens
                    cost += float(llm.cost)

            if self.event_callback:
                self.event_callback({
                    "event": "sync_fallback_retry",
                    "attempt": attempt,
                    "max_attempts": SYNC_FALLBACK_ATTEMPTS,
                    "reason": f"{type(last_error).__name__}: {last_error}"[:200],
                })
            # Authentication, quota/payment and regional/model errors do not
            # heal with retries.  Network resets, timeouts, 408/409/429 and
            # 5xx responses do, so give those enough time for a proxy outage
            # to recover instead of rapidly exhausting the row's retry budget.
            match = re.search(r"\bHTTP\s+(\d{3})\b", str(last_error))
            if match and 400 <= int(match.group(1)) < 500 \
                    and int(match.group(1)) not in (408, 409, 429):
                break
            if attempt < SYNC_FALLBACK_ATTEMPTS:
                time.sleep(SYNC_FALLBACK_BACKOFF_SECONDS[attempt - 1])
        usage_metadata = {
            "prompt_tokens": in_tokens,
            "completion_tokens": out_tokens,
            "cost_usd": cost,
            "provider_request_attempts": sum(
                int(item.get("attempts") or 0) for item in call_metadata),
            "fallback_attempts": len(call_metadata),
            "request_attempts": call_metadata,
            "measurement_status": (
                "exact_provider_usage"
                if all(item.get("status") == "ok" and
                       isinstance(item.get("prompt_tokens"), (int, float)) and
                       isinstance(item.get("completion_tokens"), (int, float))
                       for item in call_metadata)
                else "partial_provider_usage" if in_tokens or out_tokens or cost
                else "provider_usage_missing"
            ),
        }
        if self.event_callback:
            self.event_callback({
                "event": "sync_fallback_empty_exhausted",
                "request_hash": self._hash([request], self.submit_model),
                "attempts": len(call_metadata),
                "request_attempts": call_metadata,
                "provider_usage": usage_metadata,
            })
        error = LLMError(str(last_error))
        error.provider_usage = usage_metadata
        raise error

    def _complete_missing_sync(self, requests: list[dict], missing: list[int],
                               paths: list[Path], outputs: list[str],
                               workers: int | None = None) -> None:
        """Fill only uncached Batch rows through synchronous chat completions."""
        completed = 0
        workers = self.sync_fallback_workers if workers is None else workers

        def limited_sync(request: dict):
            with _SYNC_FALLBACK_SEMAPHORE:
                return self._sync_one(request)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(limited_sync, requests[i]): i for i in missing}
            for future in as_completed(futures):
                i = futures[future]
                try:
                    result = future.result()
                    if len(result) == 4:  # compatibility for callers/tests overriding fallback
                        output, in_tokens, out_tokens, cost = result
                        metadata = {
                            "measurement_status": "provider_usage_missing",
                            "prompt_tokens": in_tokens, "completion_tokens": out_tokens,
                            "cost_usd": cost, "duration_ms": None,
                            "generation_id": None, "attempts": None,
                        }
                    else:
                        output, in_tokens, out_tokens, cost, metadata = result
                    output = output.strip()
                    if not output:
                        raise LLMError("empty synchronous fallback response")
                    key = self._hash([requests[i]], self.submit_model)
                    self._request_metadata[key] = metadata
                    self._atomic_json(paths[i], {"text": output, "metadata": metadata})
                    outputs[i] = output
                    self.calls += 1
                    self.request_attempts += int(metadata.get("attempts") or 0)
                    if metadata.get("measurement_status") == "provider_usage_missing":
                        self.usage_missing_requests += 1
                    self.in_tokens += in_tokens
                    self.out_tokens += out_tokens
                    self.cost += cost
                except Exception as exc:
                    provider_usage = getattr(exc, "provider_usage", None)
                    if isinstance(provider_usage, dict):
                        self.in_tokens += int(provider_usage.get("prompt_tokens") or 0)
                        self.out_tokens += int(provider_usage.get("completion_tokens") or 0)
                        if provider_usage.get("cost_usd") is not None:
                            self.cost += float(provider_usage["cost_usd"])
                        self.request_attempts += int(
                            provider_usage.get("provider_request_attempts") or 0)
                        if provider_usage.get("measurement_status") != "exact_provider_usage":
                            self.usage_missing_requests += 1
                    self._record_error(
                        f"synchronous fallback: {type(exc).__name__}: {exc}"
                    )
                    if self.event_callback:
                        self.event_callback({
                            "event": "sync_fallback_request_unresolved",
                            "request_hash": self._hash([requests[i]], self.submit_model),
                            "error": f"{type(exc).__name__}: {exc}"[:200],
                            "provider_usage": provider_usage,
                        })
                completed += 1
                if self.event_callback and (completed % 25 == 0 or completed == len(missing)):
                    self.event_callback({
                        "event": "sync_fallback_progress",
                        "requests": len(missing),
                        "completed": completed,
                        "failed": self.failed,
                        "prompt_tokens": self.in_tokens,
                        "completion_tokens": self.out_tokens,
                        "cost_usd": self.cost,
                        "provider_request_attempts": self.request_attempts,
                        "usage_missing_requests": self.usage_missing_requests,
                    })

    def _get_results(self, batch_id: str) -> list[dict]:
        """Fetch the terminal result collection when status omits inline rows.

        OpenRouter exposes results as a separate paginated endpoint.  In
        particular, a completed batch may have ``results`` omitted from the
        status object.  The endpoint returns 409 while a batch is still
        running, so callers only use it after observing a terminal status.
        """
        rows: list[dict] = []
        cursor: str | None = None
        for _ in range(100):
            path = f"/batches/{batch_id}/results"
            if cursor:
                path += f"?cursor={quote(cursor, safe='')}"
            payload = self._request("GET", path)
            if not isinstance(payload, dict):
                break
            page = payload.get("data")
            if not isinstance(page, list):
                page = payload.get("results")
            if isinstance(page, list):
                rows.extend(page)
            if not payload.get("has_more"):
                break
            next_cursor = payload.get("next_cursor")
            if not next_cursor or next_cursor == cursor:
                break
            cursor = str(next_cursor)
        return rows

    def _complete_many(self, requests: list[dict], *, _state_path: Path | None = None,
                       _retry_depth: int = 0) -> list[str]:
        """Run chat requests and return outputs in input order.

        Each item has ``prompt``, optional ``system``, and ``max_tokens``.
        Failed individual requests return an empty string and are counted.
        """
        if not requests:
            return []
        bodies: list[dict] = []
        for item in requests:
            messages = ([{"role": "system", "content": item["system"]}]
                        if item.get("system") else [])
            messages.append({"role": "user", "content": item["prompt"]})
            body = {
                "custom_id": f"request-{len(bodies)}",
                "body": {
                    # Keep the per-row model required by OpenRouter's
                    # model-specific Batch examples, in addition to the
                    # top-level model. Singleton batches worked without this,
                    # but multi-row dispatchers may validate each row alone.
                    "model": self.submit_model,
                    "messages": messages,
                    "temperature": item.get("temperature", 0.0),
                    "max_tokens": item.get("max_tokens", 512),
                },
            }
            for parameter in ("reasoning_effort", "reasoning"):
                if item.get(parameter) is not None:
                    body["body"][parameter] = item[parameter]
            bodies.append(body)

        request_hash = self._hash(bodies, self.submit_model)
        request_hashes = [self._hash([request], self.submit_model) for request in requests]
        state_path = _state_path or self._state_path(request_hash)
        state: dict = {}
        if state_path.exists():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise LLMError(f"corrupt batch state {state_path}; refusing duplicate submission") from exc

        # A previous process may have stopped after declaring this shard
        # stalled.  Do not attach a new invocation to the same dead remote
        # Batch; move to a bounded replacement state while keeping the old
        # state and its audit trail intact.
        if state.get("status") == "stalled":
            if self.stalled_sync_fallback_workers:
                paths = [self._response_path(request) for request in requests]
                outputs = [""] * len(requests)
                if self.event_callback:
                    self.event_callback({
                        "event": "stall_sync_fallback_started",
                        "batch_id": state.get("batch_id"),
                        "requests": len(requests),
                        "workers": self.stalled_sync_fallback_workers,
                        "resumed": True,
                    })
                self._complete_missing_sync(
                    requests, list(range(len(requests))), paths, outputs,
                    workers=self.stalled_sync_fallback_workers,
                )
                if all(outputs):
                    return outputs
            raise LLMError(
                f"batch shard {state.get('batch_id')} was previously marked stalled; "
                "refusing to submit duplicate requests. Explicitly enable synchronous "
                "fallback to recover it, which may duplicate provider charges."
            )

        batch_id = state.get("batch_id")
        if not batch_id:
            # Field order is intentional: OpenRouter requires requests last.
            payload = {
                "endpoint": "/v1/chat/completions",
                "model": self.submit_model,
                "completion_window": "24h",
                "requests": bodies,
            }
            submitted = self._request("POST", "/batches", payload)
            batch_id = submitted.get("id")
            if not batch_id:
                raise LLMError(f"batch submission returned no id: {submitted}")
            state = {"request_hash": request_hash, "batch_id": batch_id,
                     "status": submitted.get("status", "validating"),
                     "request_hashes": request_hashes}
            self._save_state(state_path, state)
        with self._usage_lock:
            self.batch_ids.append(batch_id)
        print(f"batch {batch_id}: {len(requests)} requests (resume supported)", flush=True)
        if self.event_callback:
            self.event_callback({"event": "batch_submitted", "batch_id": batch_id,
                                 "requests": len(requests), "model": self.model})

        started = time.monotonic()
        # Preserve a real zero.  Treating 0 as false resets ``progress_since``
        # on every resume, so a shard that never completes any rows can evade
        # the configured stall timeout indefinitely across restarts.
        saved_completed = state.get("progress_completed")
        saved_failed = state.get("progress_failed")
        last_completed = int(saved_completed) if saved_completed is not None else -1
        last_failed = int(saved_failed) if saved_failed is not None else -1
        progress_since = float(state.get("progress_since") or time.time())
        last_progress = time.monotonic() - max(0.0, time.time() - progress_since)
        result_path = state_path.with_suffix(".result.json")
        while True:
            try:
                result = (json.loads(result_path.read_text(encoding="utf-8"))
                          if result_path.exists() else self._get_status(batch_id))
            except (*TRANSIENT_NETWORK_ERRORS, LLMError) as exc:
                cause = exc.__cause__ if isinstance(exc, LLMError) else exc
                transient = (isinstance(cause, TRANSIENT_NETWORK_ERRORS)
                             and (not isinstance(cause, urllib.error.HTTPError)
                                  or cause.code in (429, 500, 502, 503, 504)))
                if not transient or time.monotonic() - started >= self.timeout_seconds:
                    raise
                print(f"batch {batch_id}: status network failure; retrying in "
                      f"{self.poll_seconds:g}s ({type(cause).__name__})", flush=True)
                time.sleep(self.poll_seconds)
                continue
            status = result.get("status", "unknown")
            counts = result.get("request_counts") or {}
            completed_count = int(counts.get("completed", 0) or 0)
            failed_count = int(counts.get("failed", 0) or 0)
            if completed_count > last_completed or failed_count > last_failed:
                last_completed = completed_count
                last_failed = failed_count
                progress_since = time.time()
                last_progress = time.monotonic()
            self._save_state(state_path, {"request_hash": request_hash,
                                          "batch_id": batch_id, "status": status,
                                          "progress_completed": completed_count,
                                          "progress_failed": failed_count,
                                          "progress_since": progress_since,
                                          "request_hashes": request_hashes})
            if self.event_callback:
                usage = result.get("usage") or {}
                self.event_callback({
                    "event": "batch_status", "batch_id": batch_id,
                    "status": status, "requests": len(requests),
                    "request_counts": result.get("request_counts"),
                    "created_at": result.get("created_at"),
                    "expires_at": result.get("expires_at"),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "cost_usd": usage.get("cost"),
                })
            if status in TERMINAL:
                # Some status responses contain no inline rows.  Recover them
                # from the documented results collection before interpreting
                # the batch as empty.
                if not result.get("results"):
                    try:
                        result["results"] = self._get_results(batch_id)
                    except LLMError:
                        # Keep the status response as a fallback; a subsequent
                        # resume can retry the read without resubmitting a
                        # completed batch.
                        result["results"] = []
                self._atomic_json(result_path, result)
                break
            if (self.stall_timeout_seconds and
                    time.monotonic() - last_progress >= self.stall_timeout_seconds):
                self._save_state(state_path, {
                    "request_hash": request_hash, "batch_id": batch_id,
                    "status": "stalled", "progress_completed": completed_count,
                    "progress_failed": failed_count,
                    "request_hashes": request_hashes,
                })
                if self.stalled_sync_fallback_workers:
                    paths = [self._response_path(request) for request in requests]
                    outputs = [""] * len(requests)
                    if self.event_callback:
                        self.event_callback({
                            "event": "stall_sync_fallback_started",
                            "batch_id": batch_id,
                            "requests": len(requests),
                            "workers": self.stalled_sync_fallback_workers,
                        })
                    self._complete_missing_sync(
                        requests, list(range(len(requests))), paths, outputs,
                        workers=self.stalled_sync_fallback_workers,
                    )
                    if all(outputs):
                        return outputs
                raise LLMError(
                    f"batch {batch_id} stalled at {completed_count}/{len(requests)}; "
                    "rerun will submit a bounded replacement shard"
                )
            if time.monotonic() - started >= self.timeout_seconds:
                raise LLMError(f"batch {batch_id} still {status} after timeout; rerun to resume")
            time.sleep(self.poll_seconds)

        usage = result.get("usage") or {}
        with self._usage_lock:
            self.in_tokens += usage.get("prompt_tokens", 0) or 0
            self.out_tokens += usage.get("completion_tokens", 0) or 0
            self.cost += usage.get("cost", 0.0) or 0.0
        rows = result.get("results") or []
        if status == "expired" and not rows:
            # An expired OpenRouter batch can report completed request counts
            # but expose no result rows.  Reusing its state forever was the
            # cause of the previous full-dev run hanging on the same shard.
            # When the caller explicitly enabled synchronous recovery, do not
            # enqueue the same opaque shard again and wait through another
            # 24-hour Batch window.  The provider did not return request-level
            # receipts, so only the synchronous responses can safely complete
            # the local cache and provide per-call usage/latency metadata.
            if self.stalled_sync_fallback_workers:
                paths = [self._response_path(request) for request in requests]
                outputs = [""] * len(requests)
                if self.event_callback:
                    self.event_callback({
                        "event": "expired_batch_sync_fallback_started",
                        "batch_id": batch_id,
                        "requests": len(requests),
                        "workers": self.stalled_sync_fallback_workers,
                        "reason": "expired_without_result_rows",
                    })
                self._complete_missing_sync(
                    requests, list(range(len(requests))), paths, outputs,
                    workers=self.stalled_sync_fallback_workers,
                )
                if all(outputs):
                    if self.event_callback:
                        self.event_callback({
                            "event": "expired_batch_sync_fallback_complete",
                            "batch_id": batch_id,
                            "requests": len(requests),
                            "workers": self.stalled_sync_fallback_workers,
                        })
                    return outputs
                raise LLMError(
                    f"expired batch {batch_id} returned no rows and synchronous "
                    "fallback left requests missing"
                )
            if _retry_depth >= 3:
                raise LLMError(f"batch {batch_id} expired without result rows after retries")
            replacement = state_path.with_name(
                f"{request_hash}.retry{_retry_depth + 1}.json"
            )
            if self.event_callback:
                self.event_callback({
                    "event": "batch_replacement",
                    "batch_id": batch_id,
                    "reason": "expired_without_results",
                    "requests": len(requests),
                    "retry": _retry_depth + 1,
                })
            return self._complete_many(
                requests, _state_path=replacement, _retry_depth=_retry_depth + 1
            )
        if status != "completed" and not rows:
            error = result.get("error") or {}
            raise LLMError(f"batch {batch_id} ended as {status}: {error.get('message', error)}")

        # Expired/failed batches may still contain completed rows. Return those
        # so complete_many() persists each paid response before the caller
        # aborts the incomplete evaluation. A rerun then submits only missing
        # rows instead of losing or repaying for the successful majority.
        outputs = [""] * len(requests)
        expected = {f"request-{i}": i for i in range(len(requests))}
        seen = set()
        for item in rows:
            custom_id = item.get("custom_id", "")
            if custom_id not in expected or custom_id in seen:
                raise LLMError(f"invalid or duplicate custom_id: {custom_id}")
            seen.add(custom_id)
            idx = expected[custom_id]
            err = item.get("error")
            response = item.get("response") or {}
            body = response.get("body") or {}
            if err or response.get("status_code", 200) >= 400:
                self._record_error(str(err or body.get("error") or "request failed"))
                continue
            try:
                if body["choices"][0].get("finish_reason") == "length":
                    self._record_error("truncated batch response; raise output token budget")
                    continue
                outputs[idx] = (body["choices"][0]["message"].get("content") or "").strip()
            except (KeyError, IndexError, TypeError) as exc:
                self._record_error(f"malformed batch result: {exc}")
                continue
            if not outputs[idx]:
                self._record_error("empty batch response")
                continue
            usage = body.get("usage") or {}
            request_key = self._hash([requests[idx]], self.submit_model)
            metadata = {
                "measurement_status": ("exact_provider_usage" if usage and
                                       usage.get("prompt_tokens") is not None and
                                       usage.get("completion_tokens") is not None
                                       else "provider_usage_missing"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "cost_usd": usage.get("cost"),
                "duration_ms": None,
                "generation_id": body.get("id"),
                "attempts": 1,
                "batch_id": batch_id,
            }
            # Persist the provider receipt immediately. The outer
            # ``complete_many`` call may still be assembling a large chunk;
            # writing here means a crash cannot discard already-paid usage.
            self._atomic_json(
                self._response_path(requests[idx]),
                {"text": outputs[idx], "metadata": metadata},
            )
            self._request_metadata[request_key] = metadata
            with self._usage_lock:
                self.calls += 1
        for missing in expected.keys() - seen:
            self._record_error(f"missing result: {missing}")
        return outputs

    @property
    def cost_note(self) -> str:
        ids = ",".join(self.batch_ids[-3:]) or "none"
        return (f"provider=openrouter-batch model={self.model} calls={self.calls} "
                f"in={self.in_tokens} out={self.out_tokens} cost=${self.cost:.4f} "
                f"batches={ids}")
