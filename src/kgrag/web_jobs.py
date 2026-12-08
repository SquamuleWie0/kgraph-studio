"""Paid, explicitly-confirmed jobs used by the local Web console.

Secrets are resolved only when a runner starts.  Task payloads are deliberately
limited to workspace names and questions so API keys can never reach disk or the
browser.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from .config import DEFAULT
from .web_tasks import TaskCancelled

OPENROUTER_URL = "https://openrouter.ai/api/v1"
GRAPH_MODEL = ""
PLANNER_MODEL = ""
READER_MODEL = ""
_workspace_locks_guard = threading.Lock()
_workspace_locks: dict[str, threading.RLock] = {}


def workspace_lock(workspace: Path) -> threading.RLock:
    key = str(workspace.resolve())
    with _workspace_locks_guard:
        return _workspace_locks.setdefault(key, threading.RLock())


def _remote_credentials_available() -> bool:
    return bool(_llm_settings()["api_key"] or os.getenv("Google_API_Key") or
                os.getenv("GOOGLE_API_KEY"))


def _codex_llm_defaults() -> dict[str, str]:
    config_path = Path.home() / ".codex" / "config.toml"
    if not config_path.exists():
        return {}
    try:
        import tomllib

        config = tomllib.loads(config_path.read_text(encoding="utf-8"))
        provider_name = str(config.get("model_provider", ""))
        provider = config.get("model_providers", {}).get(provider_name, {})
        env_key = str(provider.get("env_key", ""))
        settings = {
            "model": str(config.get("model", "")),
            "base_url": str(provider.get("base_url", "")),
            "api_key": os.getenv(env_key, "") if env_key else "",
        }
    except (OSError, ValueError, TypeError):
        return {}
    return settings if all(settings.values()) else {}


def _llm_settings(role: str = "") -> dict[str, str]:
    """Resolve the configured OpenAI-compatible endpoint without exposing secrets."""
    from .llm import load_env

    private_path = Path.home() / ".config/kg-graphrag/openrouter.env"
    load_env(private_path)
    private: dict[str, str] = {}
    if private_path.exists():
        for line in private_path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                private[key.strip()] = value.strip().strip('"').strip("'")
    role_model = private.get(f"KGRAPH_WEB_{role}_MODEL", "") if role else ""
    role_model = role_model or (os.getenv(f"KGRAPH_WEB_{role}_MODEL", "") if role else "")
    explicit_model = private.get("KG_LLM_MODEL", "") or os.getenv("KG_LLM_MODEL", "")
    explicit_base_url = private.get("KG_LLM_BASE_URL", "") or os.getenv("KG_LLM_BASE_URL", "")
    explicit_api_key = private.get("KG_LLM_API_KEY", "") or os.getenv("KG_LLM_API_KEY", "")
    codex = _codex_llm_defaults()
    if codex and not (explicit_model or explicit_base_url or explicit_api_key):
        model = role_model or codex["model"]
        base_url = codex["base_url"]
        api_key = codex["api_key"]
    else:
        load_env(Path.home() / ".env")
        model = role_model or explicit_model or os.getenv("KG_LLM_MODEL", "")
        base_url = explicit_base_url or os.getenv("KG_LLM_BASE_URL", "") or OPENROUTER_URL
        api_key = explicit_api_key or os.getenv("KG_LLM_API_KEY", "")
    if not api_key:
        api_key = private.get("OPENROUTER_API_KEY", "") or os.getenv("OPENROUTER_API_KEY", "")
    return {"model": model, "base_url": base_url, "api_key": api_key}


def _rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _corpus_fingerprint(workspace: Path) -> str:
    digest = hashlib.sha256()
    for relative in ("corpus/paragraphs.jsonl", "index/chunks.jsonl"):
        path = workspace / relative
        digest.update(relative.encode("utf-8"))
        if path.exists():
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
        else:
            digest.update(b"<missing>")
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _usage(llm: Any) -> dict[str, Any]:
    calls = int(getattr(llm, "calls", 0) or 0)
    token_calls = getattr(llm, "token_usage_calls", None)
    cost_calls = getattr(llm, "cost_usage_calls", None)
    input_tokens = getattr(llm, "in_tokens", None)
    output_tokens = getattr(llm, "out_tokens", None)
    cost = getattr(llm, "cost", None)
    if token_calls is None:
        token_status = "legacy_counter" if input_tokens is not None and output_tokens is not None else "unavailable"
    elif token_calls == calls:
        token_status = "complete"
    elif token_calls:
        token_status = "partial"
    else:
        token_status = "unavailable" if calls or getattr(llm, "failed", 0) else "no_calls"
    if cost_calls is None:
        cost_status = "legacy_counter" if cost is not None else "unavailable"
    elif cost_calls == calls:
        cost_status = "complete"
    elif cost_calls:
        cost_status = "partial"
    else:
        cost_status = "unavailable" if calls or getattr(llm, "failed", 0) else "no_calls"
    return {
        "calls": calls,
        "failed": int(getattr(llm, "failed", 0) or 0),
        "inputTokens": int(input_tokens or 0) if token_status in {"complete", "legacy_counter", "no_calls"} else None,
        "outputTokens": int(output_tokens or 0) if token_status in {"complete", "legacy_counter", "no_calls"} else None,
        "reportedInputTokens": int(input_tokens or 0),
        "reportedOutputTokens": int(output_tokens or 0),
        "tokenUsageCalls": int(token_calls if token_calls is not None else calls),
        "tokenUsageStatus": token_status,
        "actualCostUsd": float(cost or 0.0) if cost_status in {"complete", "legacy_counter", "no_calls"} else None,
        "reportedCostUsd": float(cost or 0.0),
        "costUsageCalls": int(cost_calls if cost_calls is not None else calls),
        "costUsageStatus": cost_status,
        "batchIds": list(getattr(llm, "batch_ids", []) or []),
    }


def _merge_usage(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    calls = int(previous.get("calls", 0)) + int(current.get("calls", 0))
    token_calls = int(previous.get("tokenUsageCalls", 0)) + int(current.get("tokenUsageCalls", 0))
    cost_calls = int(previous.get("costUsageCalls", 0)) + int(current.get("costUsageCalls", 0))

    def add_known(key: str, reported_key: str, known_calls: int) -> tuple[int | None, int]:
        reported = int(previous.get(reported_key, previous.get(key) or 0) or 0) + int(
            current.get(reported_key, current.get(key) or 0) or 0)
        before = previous.get(key, 0)
        after = current.get(key, 0)
        total = int(before) + int(after) if before is not None and after is not None else None
        return (total if known_calls == calls else None), reported

    input_tokens, reported_input = add_known("inputTokens", "reportedInputTokens", token_calls)
    output_tokens, reported_output = add_known("outputTokens", "reportedOutputTokens", token_calls)
    previous_cost = previous.get("actualCostUsd", 0)
    current_cost = current.get("actualCostUsd", 0)
    actual_cost = (float(previous_cost) + float(current_cost)
                   if previous_cost is not None and current_cost is not None and cost_calls == calls else None)
    batch_ids = list(dict.fromkeys([*(previous.get("batchIds") or []), *(current.get("batchIds") or [])]))
    return {
        "calls": calls,
        "failed": int(previous.get("failed", 0)) + int(current.get("failed", 0)),
        "inputTokens": input_tokens,
        "outputTokens": output_tokens,
        "reportedInputTokens": reported_input,
        "reportedOutputTokens": reported_output,
        "tokenUsageCalls": token_calls,
        "tokenUsageStatus": "complete" if token_calls == calls else ("partial" if token_calls else "unavailable"),
        "actualCostUsd": actual_cost,
        "reportedCostUsd": float(previous.get("reportedCostUsd", previous_cost or 0) or 0) + float(
            current.get("reportedCostUsd", current_cost or 0) or 0),
        "costUsageCalls": cost_calls,
        "costUsageStatus": "complete" if cost_calls == calls else ("partial" if cost_calls else "unavailable"),
        "batchIds": batch_ids,
    }


def _load_usage_snapshot(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"usage": _usage(SimpleNamespace(
            calls=0, failed=0, in_tokens=0, out_tokens=0, cost=0.0,
            token_usage_calls=0, cost_usage_calls=0, batch_ids=[])), "completedChunks": 0}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"usage": _usage(SimpleNamespace(
            calls=0, failed=0, in_tokens=0, out_tokens=0, cost=0.0,
            token_usage_calls=0, cost_usage_calls=0, batch_ids=[])), "completedChunks": 0}


def _aggregate_usage_receipts(path: Path) -> dict[str, Any]:
    receipts = _rows(path)
    calls = len(receipts)
    failed = sum(row.get("status") == "error" for row in receipts)
    token_rows = [row for row in receipts
                  if isinstance(row.get("prompt_tokens"), (int, float))
                  and isinstance(row.get("completion_tokens"), (int, float))]
    cost_rows = [row for row in receipts if isinstance(row.get("cost_usd"), (int, float))]
    input_tokens = sum(int(row["prompt_tokens"]) for row in token_rows)
    output_tokens = sum(int(row["completion_tokens"]) for row in token_rows)
    reported_cost = sum(float(row["cost_usd"]) for row in cost_rows)
    token_status = "complete" if len(token_rows) == calls and failed == 0 else (
        "partial" if token_rows else ("unavailable" if calls else "no_calls"))
    cost_status = "complete" if len(cost_rows) == calls and failed == 0 else (
        "partial" if cost_rows else ("unavailable" if calls else "no_calls"))
    batch_ids = list(dict.fromkeys(
        batch_id for row in receipts for batch_id in row.get("batch_ids", [])
        if batch_id))
    attempts = [row.get("attempts") for row in receipts if isinstance(row.get("attempts"), int)]
    return {
        "calls": calls, "failed": failed,
        "inputTokens": input_tokens if token_status == "complete" else None,
        "outputTokens": output_tokens if token_status == "complete" else None,
        "reportedInputTokens": input_tokens, "reportedOutputTokens": output_tokens,
        "tokenUsageCalls": len(token_rows), "tokenUsageStatus": token_status,
        "actualCostUsd": reported_cost if cost_status == "complete" else None,
        "reportedCostUsd": reported_cost, "costUsageCalls": len(cost_rows),
        "costUsageStatus": cost_status, "batchIds": batch_ids,
        "requestAttempts": sum(attempts) if len(attempts) == calls else None,
        "attemptsRecorded": len(attempts),
        "measurementSource": "durable_per_request_receipts",
    }


def _extraction_workers(llm: Any, total: int) -> int:
    if getattr(llm, "model", "").endswith(":free"):
        return 1
    return min(2, max(1, total))


def _extraction_batches(chunks: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """One shared plan for the estimate and executor, deduplicated by text."""
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_chars = 0
    seen: set[str] = set()
    for chunk in chunks:
        text = str(chunk.get("text", ""))
        if text in seen:
            continue
        seen.add(text)
        size = len(text) + len(str(chunk.get("title", "")))
        if current and (len(current) >= 8 or current_chars + size > 6000):
            batches.append(current)
            current, current_chars = [], 0
        current.append(chunk)
        current_chars += size
    if current:
        batches.append(current)
    return batches


def graph_estimate(workspace: Path) -> dict[str, Any]:
    chunks = _rows(workspace / "index" / "chunks.jsonl")
    cache_paths = [workspace / "cache" / f"extract.{version}.jsonl" for version in ("e3", "e4")]
    known: dict[str, set[str]] = {"e3": set(), "e4": set()}
    for version, path in zip(("e3", "e4"), cache_paths):
        known[version] = {row.get("k") for row in _rows(path)}
    missing_chunks = []
    for chunk in chunks:
        old_key = hashlib.sha1(f"e3|{chunk['text']}".encode()).hexdigest()[:16]
        new_key = hashlib.sha1(f"e4|{chunk['text']}".encode()).hexdigest()[:16]
        if old_key not in known["e3"] and new_key not in known["e4"]:
            missing_chunks.append(chunk)
    # E4 sends up to eight small passages per request. Estimate CJK at roughly
    # one token/character, Latin at one token/3 characters, and include the
    # structured batch wrapper. This is a token estimate, never a price quote.
    batch_count = 0
    input_tokens = 0
    for batch in _extraction_batches(missing_chunks):
        batch_count += 1
        input_tokens += 240
        for chunk in batch:
            text = str(chunk.get("text", ""))
            cjk = sum("\u3400" <= char <= "\u9fff" for char in text)
            input_tokens += cjk + max(0, len(text) - cjk) // 3 + 24
    missing = len(missing_chunks)
    output_tokens = missing * 140
    model = _llm_settings("GRAPH")["model"] or GRAPH_MODEL
    input_rate = os.getenv("KG_LLM_INPUT_USD_PER_1M")
    output_rate = os.getenv("KG_LLM_OUTPUT_USD_PER_1M")
    price = None
    if input_rate and output_rate:
        try:
            amount = (input_tokens * float(input_rate) + output_tokens * float(output_rate)) / 1_000_000
            price = {"low": round(amount, 4), "high": round(amount * 1.5, 4)}
        except ValueError:
            price = None
    if model.endswith(":free"):
        price = {"low": 0.0, "high": 0.0}
        price_note = "当前模型标价为免费，但资料会发送给在线模型，仍受服务商限流策略约束。"
    else:
        price_note = ("费用按本机配置的单价估算，不是服务商报价。" if price is not None else
                      "服务商单价未配置，无法可靠给出费用；继续前请先核对模型价格和预算。")
    note = "调用数按每批最多 8 段估算；Token 数是粗略估算。" + price_note
    return {
        "model": model or "待配置的模型",
        "freeModel": model.endswith(":free"),
        "promptVersion": "e4",
        "totalChunks": len(chunks),
        "cachedChunks": len(chunks) - missing,
        "remoteCalls": batch_count,
        "uncachedChunks": missing,
        "estimatedInputTokens": input_tokens,
        "estimatedOutputTokens": output_tokens,
        "estimatedCostUsd": price,
        "note": note,
    }


def answer_estimate(question: str) -> dict[str, Any]:
    # IRCoT v3 uses up to four synchronous planning rounds. TSFB then uses two
    # Batch calls and may use one refusal fallback call.
    planner_model = _llm_settings("PLANNER")["model"] or PLANNER_MODEL
    reader_model = _llm_settings("READER")["model"] or READER_MODEL
    free_models = bool(planner_model and reader_model and
                       planner_model.endswith(":free") and reader_model.endswith(":free"))
    return {
        "plannerModel": planner_model or "待配置的模型",
        "readerModel": reader_model or "待配置的模型",
        "plannerCallsMax": 4,
        "readerCallsMax": 3,
        "estimatedInputTokens": 9000 + len(question) * 8,
        "estimatedOutputTokens": 4 * 800 + 3 * 2048,
        "estimatedCostUsd": {"low": 0.0, "high": 0.0} if free_models else {"low": 0.01, "high": 0.20},
        "freeModel": free_models,
        "note": ("Planner 和 Reader 均使用标记为免费的模型，将自动开始；资料会发送给在线模型，且受服务商限流策略约束。"
                 if free_models else "单题保守区间；Batch 最终费用由 OpenRouter 返回并写入任务记录。"),
    }


def _version_id() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def list_versions(workspace: Path) -> list[dict[str, Any]]:
    active = None
    active_path = workspace / "versions" / "active.json"
    if active_path.exists():
        active = json.loads(active_path.read_text(encoding="utf-8")).get("version")
    output = []
    for path in sorted((workspace / "versions").glob("*/manifest.json"), reverse=True):
        row = json.loads(path.read_text(encoding="utf-8"))
        row["active"] = row.get("id") == active
        output.append(row)
    return output


def _activate(workspace: Path, version: str) -> None:
    source = workspace / "versions" / version / "graph.json"
    if not source.exists():
        raise ValueError("graph version does not exist")
    target = workspace / "index" / "graph.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".next")
    shutil.copyfile(source, temporary)
    temporary.replace(target)
    pointer = workspace / "versions" / "active.json"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer_tmp = pointer.with_suffix(".tmp")
    pointer_tmp.write_text(json.dumps({"version": version, "activatedAt": time.time()}),
                           encoding="utf-8")
    pointer_tmp.replace(pointer)


def rollback_version(workspace: Path, version: str) -> dict[str, Any]:
    _activate(workspace, version)
    return next(item for item in list_versions(workspace) if item["id"] == version)


def diff_versions(workspace: Path, left: str, right: str) -> dict[str, Any]:
    def load(version: str) -> tuple[set[str], set[tuple[str, str]]]:
        path = workspace / "versions" / version / "graph.json"
        if not path.exists():
            raise ValueError(f"unknown graph version: {version}")
        graph = json.loads(path.read_text(encoding="utf-8"))
        nodes = set(graph.get("adjacency", {}))
        edges = {tuple(sorted((source, target)))
                 for source, neighbours in graph.get("adjacency", {}).items()
                 for target in neighbours}
        return nodes, edges

    ln, le = load(left)
    rn, re = load(right)
    return {"left": left, "right": right,
            "nodesAdded": len(rn - ln), "nodesRemoved": len(ln - rn),
            "edgesAdded": len(re - le), "edgesRemoved": len(le - re)}


def _workspace(root: Path, name: str) -> Path:
    if not name or Path(name).name != name or name.startswith("."):
        raise ValueError("invalid workspace")
    roots = [root.resolve(), Path(os.getenv("KG_USER_DATA_ROOT", str(root / "data_user_kg"))).resolve()]
    for workspace_root in dict.fromkeys(roots):
        workspace = (workspace_root / name).resolve()
        if workspace.parent == workspace_root and workspace.is_dir():
            return workspace
    raise ValueError("workspace does not exist")


def make_graph_runner(root: Path, llm_factory: Callable[[], Any] | None = None,
                      on_activate: Callable[[], None] | None = None):
    def run(task: dict[str, Any], progress: Callable[..., None]) -> dict[str, Any]:
        if llm_factory is None and not _remote_credentials_available():
            raise ValueError("未配置远程模型凭据；当前处于离线模式，任务未执行")
        workspace = _workspace(root, task["payload"]["workspace"])
        metadata_path = workspace / "workspace.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        if metadata.get("source") != "user":
            raise ValueError("benchmark workspaces are read-only")
        corpus_fingerprint = _corpus_fingerprint(workspace)
        chunks = _rows(workspace / "index" / "chunks.jsonl")
        if not chunks:
            raise ValueError("workspace contains no retrieval chunks")
        paragraph_titles = {
            str(row.get("pid")): str(row.get("title") or row.get("pid") or "Untitled")
            for row in _rows(workspace / "corpus" / "paragraphs.jsonl")
        }
        for chunk in chunks:
            chunk.setdefault("title", paragraph_titles.get(str(chunk.get("pid")), "Untitled"))
        if llm_factory is None:
            from .llm import LLM
            settings = _llm_settings("GRAPH")
            llm = LLM(provider="openai", model=settings["model"] or GRAPH_MODEL,
                      base_url=settings["base_url"], api_key=settings["api_key"],
                      proxy_url=os.getenv("OPENROUTER_PROXY_URL") if settings["base_url"] == OPENROUTER_URL else None)
        else:
            llm = llm_factory()
        task_id = str(task.get("id") or "unknown-task")
        usage_path = workspace / "cache" / "graph_tasks" / f"{task_id}.usage.json"
        receipt_path = workspace / "cache" / "graph_tasks" / f"{task_id}.usage.jsonl"
        previous_snapshot = _load_usage_snapshot(usage_path)
        previous_usage = _aggregate_usage_receipts(receipt_path)
        if not receipt_path.exists() and previous_snapshot.get("usage"):
            previous_usage = previous_snapshot["usage"]
        from .graph.extract import Extractor
        receipt_lock = threading.Lock()

        def record_usage(key: str, request: dict[str, Any]) -> None:
            receipt = {
                "ts": time.time(), "taskId": task_id, "chunkKey": key,
                "status": request.get("status", "unknown"),
                "attempts": request.get("attempts"),
                "prompt_tokens": request.get("prompt_tokens"),
                "completion_tokens": request.get("completion_tokens"),
                "cost_usd": request.get("cost_usd"),
                "generation_id": request.get("generation_id"),
                "batch_ids": list(getattr(llm, "batch_ids", []) or []),
                "error_categories": request.get("error_categories", []),
            }
            receipt_path.parent.mkdir(parents=True, exist_ok=True)
            with receipt_lock, receipt_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(receipt, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())

        cancel_check = getattr(progress, "check_cancel", None)
        extractor = Extractor(llm=llm, cache_path=workspace / "cache" / "extract.e4.jsonl",
                              version="e4", usage_callback=record_usage,
                              cancel_check=cancel_check)
        # Reuse verified Chinese e3 results rather than paying to re-extract them
        # under the batched e4 prompt. The triple schema and filters are compatible.
        previous_extractor = Extractor(llm=llm, cache_path=workspace / "cache" / "extract.e3.jsonl",
                                       version="e3")
        migrated = 0
        for chunk in chunks:
            old_key = previous_extractor._key(chunk["text"])
            new_key = extractor._key(chunk["text"])
            if new_key not in extractor.cache and old_key in previous_extractor.cache:
                triples = previous_extractor.cache[old_key]
                with extractor._lock:
                    extractor.cache[new_key] = triples
                    with extractor.cache_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps({"k": new_key, "triples": triples},
                                                ensure_ascii=False) + "\n")
                migrated += 1
        todo = [chunk for chunk in chunks if extractor._key(chunk["text"]) not in extractor.cache]
        batches = _extraction_batches(todo)
        planned_keys = [extractor._key(chunk["text"]) for chunk in chunks]
        cached_at_start = int(previous_snapshot.get("cachedChunksAtStart", len(chunks) - len(todo)))
        completed_at_start = sum(key in extractor.cache for key in planned_keys)
        snapshot = {"schemaVersion": 1, "taskId": task_id, "workspace": workspace.name,
                    "model": getattr(llm, "model", "unknown"), "updatedAt": time.time(),
                    "promptVersion": "e4", "migratedCachedChunks": migrated,
                    "plannedKeys": planned_keys, "completedChunks": completed_at_start,
                    "totalChunks": len(chunks), "plannedCalls": len(batches),
                    "cachedChunksAtStart": cached_at_start, "usage": previous_usage}
        _atomic_json(usage_path, snapshot)
        progress("extract_started", progress=2, total=len(chunks), calls=len(batches),
                 cached=len(chunks) - len(todo), migrated=migrated,
                 usage=previous_usage)
        workers = _extraction_workers(llm, len(batches))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            remaining = iter(batches)
            futures = set()

            def submit_next() -> None:
                if cancel_check is not None:
                    cancel_check()
                batch = next(remaining, None)
                if batch is not None:
                    futures.add(pool.submit(extractor.get_many, batch))

            for _ in range(workers):
                submit_next()
            index = 0
            while futures:
                done, futures = wait(futures, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
                index += len(done)
                usage = _aggregate_usage_receipts(receipt_path)
                if not receipt_path.exists() and previous_snapshot.get("usage"):
                    usage = _merge_usage(previous_usage, _usage(llm))
                completed = sum(key in extractor.cache for key in planned_keys)
                snapshot = {**snapshot, "updatedAt": time.time(), "completedChunks": completed,
                            "usage": usage}
                _atomic_json(usage_path, snapshot)
                progress("extract_progress", progress=round(2 + 78 * completed / max(1, len(chunks)), 1),
                         completed=completed, total=len(chunks), completedCalls=index,
                         totalCalls=len(batches), failed=extractor.failed,
                         failedCategories=extractor.error_summary(), usage=usage)
                for _ in done:
                    submit_next()
        if extractor.failed:
            categories = json.dumps(extractor.error_summary(), sort_keys=True)
            raise RuntimeError(f"{extractor.failed} extraction calls failed; categories={categories}")

        if _corpus_fingerprint(workspace) != corpus_fingerprint:
            raise RuntimeError("workspace documents changed during graph extraction; graph was not activated")

        from .graph import build as graph_build
        version = _version_id()
        version_dir = workspace / "versions" / version
        suffix = 1
        while version_dir.exists():
            version = f"{_version_id()}-{suffix}"
            version_dir = workspace / "versions" / version
            suffix += 1
        version_dir.mkdir(parents=True)
        graph_path = version_dir / "graph.json"
        progress("graph_build_started", progress=82)
        stats = graph_build.build(
            workspace / "index" / "chunks.jsonl",
            workspace / "corpus" / "paragraphs.jsonl",
            workspace / "cache" / "extract.e4.jsonl", graph_path,
            DEFAULT.retrieval.embed_model, extract_version="e4")
        usage = _aggregate_usage_receipts(receipt_path)
        if not receipt_path.exists() and previous_snapshot.get("usage"):
            usage = _merge_usage(previous_usage, _usage(llm))
        usage.update({"extractionFailed": extractor.failed,
                      "measurementSource": "durable_per_request_receipts"})
        snapshot = {"schemaVersion": 1, "taskId": task_id, "workspace": workspace.name,
                    "model": getattr(llm, "model", "unknown"), "updatedAt": time.time(),
                    "plannedKeys": planned_keys,
                    "promptVersion": "e4", "migratedCachedChunks": migrated,
                    "completedChunks": sum(key in extractor.cache for key in planned_keys),
                    "totalChunks": len(planned_keys),
                    "cachedChunksAtStart": cached_at_start, "usage": usage}
        _atomic_json(usage_path, snapshot)
        manifest_model = (getattr(llm, "model", "unknown") if usage.get("calls")
                          else "未调用模型（复用抽取缓存）")
        manifest = {"id": version, "createdAt": time.time(), "graphSha256": _sha256(graph_path),
                    "model": manifest_model, "stats": stats,
                    "taskId": task_id, "usageSnapshot": str(usage_path), "usage": usage}
        (version_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        with workspace_lock(workspace):
            if _corpus_fingerprint(workspace) != corpus_fingerprint:
                latest = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
                latest["graphStale"] = True
                if metadata_path.exists():
                    metadata_path.write_text(json.dumps(latest, ensure_ascii=False), encoding="utf-8")
                raise RuntimeError("workspace documents changed before graph activation; graph was not activated")
            _activate(workspace, version)
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                metadata["graphStale"] = False
                metadata["graphVersion"] = version
                metadata["graphCorpusUpdatedAt"] = metadata.get("updatedAt")
                metadata_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
        if on_activate is not None:
            on_activate()
        progress("graph_activated", progress=98, version=version)
        return manifest
    return run


def make_answer_runner(root: Path, planner_factory: Callable[[], Any] | None = None,
                       reader_factory: Callable[[], Any] | None = None):
    def run(task: dict[str, Any], progress: Callable[..., None]) -> dict[str, Any]:
        if planner_factory is None and reader_factory is None and not _remote_credentials_available():
            raise ValueError("未配置远程模型凭据；当前处于离线模式，任务未执行")
        workspace = _workspace(root, task["payload"]["workspace"])
        question = str(task["payload"]["question"])
        requested_strategy = str(task.get("payload", {}).get("retrievalStrategy", "auto"))
        if requested_strategy not in {"auto", "ircot", "ircot_graph"}:
            raise ValueError("unsupported answer retrieval strategy")
        metadata_path = workspace / "workspace.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        graph_path = workspace / "index" / "graph.json"
        corpus_fingerprint = _corpus_fingerprint(workspace)
        graph_available = graph_path.exists() and not metadata.get("graphStale", False)
        retrieval_strategy = requested_strategy
        if retrieval_strategy == "auto":
            retrieval_strategy = "ircot_graph" if graph_available else "ircot"
        fallback_reason = None
        if retrieval_strategy == "ircot_graph" and not graph_available:
            fallback_reason = "知识图谱不存在或因资料更新而过期，已回退到文本 IRCoT"
            retrieval_strategy = "ircot"
        # Older workspaces predate the graph-version manifest.  A content hash
        # keeps their answers auditable too: the recorded identifier changes
        # whenever the active graph file changes.
        graph_version = (metadata.get("graphVersion") or
                         f"sha256:{hashlib.sha256(graph_path.read_bytes()).hexdigest()[:16]}"
                         if graph_available else None)
        # Production intentionally runs without a local embedding model.  The
        # old answer path nevertheless selected ``ircot_graph`` which starts
        # with IRCoT's text retriever; on older deployments that caused a
        # BGE model download before the graph walk was ever reached.  When a
        # graph is available, make the web default an actual sparse graph
        # retrieval: BM25 supplies lexical anchors/backfill and PPR supplies
        # the relation expansion.  The resulting evidence then goes directly
        # to the Reader.  Plain IRCoT remains an explicit, labelled control.
        dense_disabled = os.getenv("KG_WEB_DISABLE_DENSE", "").casefold() in {"1", "true", "yes"}
        dense_available = (workspace / "index" / "dense.npz").exists()
        sparse_graph_mode = graph_available and (dense_disabled or not dense_available)
        if retrieval_strategy == "ircot_graph" and sparse_graph_mode:
            retrieval_strategy = "ppr_dual_fill"
            fallback_reason = (
                "本机未启用向量模型：已执行 BM25 锚定 + Personalized PageRank 图关系扩展，"
                "并将图检索证据交给 Reader；未执行纯文本 IRCoT。"
            )
        cfg = copy.deepcopy(DEFAULT)
        cfg.data_dir = str(workspace)
        cfg.retrieval.ircot_prompt = "v3"
        cfg.retrieval.top_k = 15
        settings = _llm_settings("PLANNER")
        cfg.planner_model = settings["model"] or PLANNER_MODEL
        cfg.planner_base_url = settings["base_url"]
        cfg.planner_api_key = settings["api_key"]
        cfg.planner_proxy_url = os.getenv("OPENROUTER_PROXY_URL") if settings["base_url"] == OPENROUTER_URL else None
        cfg.planner_max_tokens = 800
        cfg.planner_cache_path = str(workspace / "cache" / "planner.web.v3.jsonl")

        from .cli import _load, _make_pipeline, _paths
        chunks, ids, matrix, chunk_text, chunk_to_pid = _load(cfg, allow_sparse=True)
        titles = {row["pid"]: row["title"] for row in _rows(_paths(cfg)["paragraphs"])}
        if planner_factory is not None:
            # Pipeline has no public injection point; this hook is used only by
            # zero-cost tests and creates the engine before retrieval.
            cfg._web_planner_factory = planner_factory  # type: ignore[attr-defined]
        pipe = _make_pipeline(cfg, {retrieval_strategy}, no_rerank=True, chunks=chunks, ids=ids,
                              mat=matrix, chunk_text=chunk_text,
                              chunk_to_pid=chunk_to_pid, titles=titles)
        progress("planning_started", progress=5)
        ranked = pipe.candidates(question, {retrieval_strategy})[retrieval_strategy]
        if _corpus_fingerprint(workspace) != corpus_fingerprint:
            raise RuntimeError("workspace documents changed during retrieval; retry the question against the updated library")
        trace = list(getattr(pipe, "_last_plan_trace_by_config", {}).get(retrieval_strategy, []))
        graph_round_trace = list(getattr(pipe, "_last_graph_round_trace", []))
        # PPR is a one-pass graph walk rather than a planner round.  Persist
        # its concrete graph-derived evidence so the UI/result file can prove
        # that this answer actually used the graph.
        if retrieval_strategy == "ppr_dual_fill":
            graph_pids: list[str] = []
            for chunk_id in ranked:
                pid = str(chunk_to_pid.get(chunk_id, ""))
                if pid and pid not in graph_pids:
                    graph_pids.append(pid)
            graph_round_trace = [{
                "round": 1,
                "mode": "bm25_ppr_dual_fill",
                "graphSeeds": int(getattr(pipe, "_last_ppr_nseeds", 0)),
                "graphCandidatePids": list(getattr(pipe, "_last_ppr_candidate_pids", [])),
                "finalCandidatePids": graph_pids,
            }]
        graph_retrieval = {"requestedStrategy": requested_strategy,
                           "strategy": retrieval_strategy,
                           "enabled": retrieval_strategy in {"ircot_graph", "ppr_dual_fill"},
                           "graphVersion": graph_version,
                           "fallbackReason": fallback_reason,
                           "rounds": graph_round_trace}
        progress("retrieval_complete", progress=50, plannerSteps=len(trace), candidates=len(ranked),
                 retrievalStrategy=retrieval_strategy,
                 graphAddedPassages=sum(len(row.get("graphAddedPids", row.get("graphCandidatePids", [])))
                                        for row in graph_round_trace))

        from . import context as context_mod
        offsets = {chunk["chunk_id"]: chunk.get("offset", 0) for chunk in chunks}
        context, passages = context_mod.build(ranked, chunk_text, chunk_to_pid, titles,
                                              chunk_offset=offsets, top_k=15)
        if reader_factory is None:
            settings = _llm_settings("READER")
            if settings["base_url"] != OPENROUTER_URL or os.getenv("KG_LLM_BASE_URL"):
                from .llm import LLM
                reader_llm = LLM(provider="openai", model=settings["model"] or READER_MODEL,
                                 base_url=settings["base_url"], api_key=settings["api_key"],
                                 proxy_url=os.getenv("OPENROUTER_PROXY_URL") if settings["base_url"] == OPENROUTER_URL else None)
            else:
                from .openrouter_batch import OpenRouterBatch
                reader_llm = OpenRouterBatch(
                    model=settings["model"] or READER_MODEL, api_key=settings["api_key"],
                    base_url=settings["base_url"], state_dir=workspace / "cache" / "batches",
                    poll_seconds=20, timeout_seconds=86400,
                    proxy_url=os.getenv("OPENROUTER_PROXY_URL") if settings["base_url"] == OPENROUTER_URL else None,
                    event_callback=lambda event: progress(
                        str(event.get("event", "reader_batch")), progress=65,
                        **{k: v for k, v in event.items() if k != "event"}))
        else:
            reader_llm = reader_factory()
        from .reader import Reader
        reader = Reader(llm=reader_llm, cache_path=workspace / "cache" / "reader.web.jsonl",
                        style="tsfb", max_tokens=2048)
        progress("reader_started", progress=60)
        answer = reader.get(question, context)
        if reader.failed or not answer:
            raise RuntimeError(f"reader failed: {reader.failure_note or 'empty answer'}")
        paragraph_rows = _rows(_paths(cfg)["paragraphs"])
        source_by_pid = {str(row["pid"]): str(row.get("source", "")) for row in paragraph_rows}
        citations = [{"number": passage.n, "pid": passage.pid, "title": passage.title,
                      "source": source_by_pid.get(str(passage.pid), ""),
                      "text": passage.text, "chunkIds": passage.chunk_ids}
                     for passage in passages]
        from .support import map_quotes_to_support
        sentence_rows = {str(row["pid"]): list(row.get("sentences") or []) for row in paragraph_rows}
        support = map_quotes_to_support(reader.quotes_for(question, context), passages, sentence_rows)
        planner_usage = {}
        engines = list(getattr(pipe, "_ircot_by_style", {}).values())
        if engines:
            planner_usage = _usage(engines[0].llm)
        reader_usage = _usage(reader_llm)
        # Reader answers are persisted across restarts.  A non-empty answer
        # with zero reader calls is therefore a cache hit, not a generation
        # performed by this task.  Keep this provenance explicit in the API so
        # the UI never claims a fresh model response when none was made.
        answer_origin = "model" if reader_usage.get("calls", 0) > 0 else "reader_cache"
        return {"answer": answer, "answerOrigin": answer_origin,
                "quotes": reader.quotes_for(question, context),
                "citations": citations, "plannerTrace": trace,
                "graphRetrieval": graph_retrieval,
                "citationAudit": {"matched": len(support.facts),
                                  "unmatched": support.unmatched_quotes,
                                  "valid": not support.unmatched_quotes},
                "usage": {"planner": planner_usage, "reader": reader_usage}}
    return run
