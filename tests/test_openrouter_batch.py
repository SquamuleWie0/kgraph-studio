import json
import http.client
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor

import pytest

from kgrag.llm import LLMError
from kgrag.openrouter_batch import OpenRouterBatch


def client(tmp_path):
    return OpenRouterBatch("openai/gpt-6-luna:batch", "test-secret", "https://example.test/v1",
                           tmp_path, poll_seconds=0.001, timeout_seconds=0,
                           batch_workers=1)


def response(i, text="OK", finish="stop"):
    return {"custom_id": f"request-{i}", "response": {"status_code": 200,
            "body": {"id": f"gen-{i}", "usage": {"prompt_tokens": 5,
                    "completion_tokens": 2, "cost": 0.0001},
                    "choices": [{"message": {"content": text}, "finish_reason": finish}]}},
            "error": None}


def wire(monkeypatch, obj, results):
    calls = []
    def request(method, path, body=None):
        calls.append((method, path, body))
        if method == "POST":
            return {"id": "batch-test", "status": "validating"}
        return {"status": "completed", "results": results,
                "request_counts": {"total": len(results), "completed": len(results),
                                   "failed": 0},
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.001}}
    monkeypatch.setattr(obj, "_request", request)
    return calls


def test_unordered_results_and_paid_subset_replay(tmp_path, monkeypatch):
    obj = client(tmp_path)
    calls = wire(monkeypatch, obj, [response(1, "B"), response(0, "A")])
    events = []
    obj.event_callback = events.append
    specs = [{"prompt": "a"}, {"prompt": "b"}]
    assert obj.complete_many(specs) == ["A", "B"]
    assert [event["event"] for event in events] == ["batch_submitted", "batch_status"]
    assert events[-1]["status"] == "completed"
    assert events[-1]["request_counts"] == {"total": 2, "completed": 2, "failed": 0}
    assert events[-1]["prompt_tokens"] == 10
    assert events[-1]["cost_usd"] == 0.001
    metadata = obj.metadata_for(specs[0])
    assert metadata["prompt_tokens"] == 5
    assert metadata["completion_tokens"] == 2
    assert metadata["generation_id"] == "gen-0"
    assert calls[0][2]["model"] == "openai/gpt-6-luna"
    assert list(calls[0][2])[-1] == "requests"
    assert [row["body"]["model"] for row in calls[0][2]["requests"]] == [
        "openai/gpt-6-luna", "openai/gpt-6-luna"]
    resumed = client(tmp_path)
    monkeypatch.setattr(resumed, "_request", lambda *args: pytest.fail("paid subset resubmitted"))
    assert resumed.complete_many([specs[1]]) == ["B"]
    assert all("test-secret" not in p.read_text() for p in tmp_path.glob("*.json"))


def test_reasoning_effort_is_submitted_and_part_of_resume_identity(tmp_path, monkeypatch):
    obj = client(tmp_path)
    spec = {"prompt": "extract triples", "reasoning_effort": "low", "max_tokens": 4096}
    calls = wire(monkeypatch, obj, [response(0, '{"triples": []}')])
    assert obj.complete_many([spec]) == ['{"triples": []}']
    body = calls[0][2]["requests"][0]["body"]
    assert body["reasoning_effort"] == "low"
    assert body["max_tokens"] == 4096
    assert obj._request_batch_hash([spec]) != obj._request_batch_hash([{"prompt": "extract triples", "max_tokens": 4096}])


def test_completed_batch_fetches_separate_results_collection(tmp_path, monkeypatch):
    obj = client(tmp_path)
    calls = []

    def request(method, path, body=None):
        calls.append((method, path))
        if method == "POST":
            return {"id": "batch-separate", "status": "validating"}
        if path.endswith("/results"):
            return {"object": "list", "data": [response(0, "A")],
                    "has_more": False, "next_cursor": None}
        return {"status": "completed", "results": [],
                "request_counts": {"total": 1, "completed": 1, "failed": 0}}

    monkeypatch.setattr(obj, "_request", request)
    assert obj.complete_many([{"prompt": "a"}]) == ["A"]
    assert ("GET", "/batches/batch-separate/results") in calls


def test_provider_receipt_is_durable_before_chunk_assembly(tmp_path, monkeypatch):
    obj = client(tmp_path)
    specs = [{"prompt": "a"}, {"prompt": "b"}]
    wire(monkeypatch, obj, [response(0, "A"), response(1, "B")])

    # Simulate interruption after the provider result was parsed but before the
    # outer chunk loop finished persisting every row in its reader cache.
    assert obj._complete_many(specs) == ["A", "B"]
    resumed = client(tmp_path)
    for spec, expected_id in zip(specs, ("gen-0", "gen-1"), strict=True):
        metadata = resumed.metadata_for(spec)
        assert metadata["measurement_status"] == "exact_provider_usage"
        assert metadata["prompt_tokens"] == 5
        assert metadata["completion_tokens"] == 2
        assert metadata["cost_usd"] == 0.0001
        assert metadata["generation_id"] == expected_id
        assert metadata["batch_id"] == "batch-test"
    assert len(list(tmp_path.glob("response-*.json"))) == 2


def test_missing_requests_are_sharded_and_persisted_per_chunk(tmp_path, monkeypatch):
    obj = OpenRouterBatch(
        "openai/gpt-6-luna:batch", "test-secret", "https://example.test/v1",
        tmp_path, poll_seconds=0.001, timeout_seconds=0, batch_workers=1,
        max_requests_per_batch=2,
    )
    chunks = []

    def complete_chunk(requests):
        chunks.append([request["prompt"] for request in requests])
        return [request["prompt"].upper() for request in requests]

    monkeypatch.setattr(obj, "_complete_many", complete_chunk)
    specs = [{"prompt": value} for value in ("a", "b", "c", "d", "e")]
    assert obj.complete_many(specs) == ["A", "B", "C", "D", "E"]
    assert chunks == [["a", "b"], ["c", "d"], ["e"]]
    assert len(list(tmp_path.glob("response-*.json"))) == 5
    saved = json.loads(next(tmp_path.glob("response-*.json")).read_text())
    assert saved["metadata"]["measurement_status"] == "provider_usage_missing"

    resumed = client(tmp_path)
    monkeypatch.setattr(
        resumed, "_complete_many", lambda _: pytest.fail("persisted chunk resubmitted")
    )
    assert resumed.complete_many(specs) == ["A", "B", "C", "D", "E"]


def test_smaller_new_shards_reuse_existing_larger_batch_identity(tmp_path, monkeypatch):
    obj = OpenRouterBatch(
        "openai/gpt-6-luna:batch", "test-secret", "https://example.test/v1",
        tmp_path, max_requests_per_batch=2,
    )
    specs = [{"prompt": value} for value in "abcd"]
    request_hash = obj._request_batch_hash(specs)
    obj._atomic_json(obj._state_path(request_hash), {
        "request_hash": request_hash, "batch_id": "old-150-shard",
        "model": obj.model, "status": "in_progress", "updated_at": int(time.time()),
    })
    chunk_sizes = []

    def resume_old_batch(requests):
        chunk_sizes.append(len(requests))
        return [item["prompt"].upper() for item in requests]

    monkeypatch.setattr(obj, "_complete_many", resume_old_batch)
    assert obj.complete_many(specs) == ["A", "B", "C", "D"]
    assert chunk_sizes == [4]


def test_sharded_batches_run_concurrently_and_keep_input_order(tmp_path, monkeypatch):
    obj = OpenRouterBatch(
        "openai/gpt-6-luna:batch", "test-secret", "https://example.test/v1",
        tmp_path, batch_workers=3, max_requests_per_batch=2,
    )
    lock = threading.Lock()
    active = 0
    maximum_active = 0

    def complete_chunk(requests):
        nonlocal active, maximum_active
        with lock:
            active += 1
            maximum_active = max(maximum_active, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return [request["prompt"].upper() for request in requests]

    monkeypatch.setattr(obj, "_complete_many", complete_chunk)
    specs = [{"prompt": value} for value in ("a", "b", "c", "d", "e")]
    assert obj.complete_many(specs) == ["A", "B", "C", "D", "E"]
    assert maximum_active > 1
    assert len(list(tmp_path.glob("response-*.json"))) == 5


def test_sync_fallback_fills_only_missing_and_persists(tmp_path, monkeypatch):
    obj = OpenRouterBatch(
        "openai/gpt-6-luna:batch", "test-secret", "https://example.test/v1",
        tmp_path, sync_fallback_workers=2,
    )
    specs = [{"prompt": "a"}, {"prompt": "b"}, {"prompt": "c"}]
    first = obj.state_dir / (
        "response-" + obj._hash([specs[0]], obj.submit_model) + ".json"
    )
    obj._atomic_json(first, {"text": "CACHED"})
    seen = []

    def sync_one(request):
        seen.append(request["prompt"])
        return request["prompt"].upper(), 10, 2, 0.001

    monkeypatch.setattr(obj, "_sync_one", sync_one)
    assert obj.complete_many(specs) == ["CACHED", "B", "C"]
    assert sorted(seen) == ["b", "c"]
    assert obj.calls == 2
    assert obj.in_tokens == 20
    assert obj.out_tokens == 4
    assert obj.cost == pytest.approx(0.002)
    assert len(list(tmp_path.glob("response-*.json"))) == 3


def test_sync_fallback_concurrency_is_capped_across_clients(tmp_path, monkeypatch):
    clients = [
        OpenRouterBatch(
            "openai/gpt-6-luna:batch", "test-secret", "https://example.test/v1",
            tmp_path / f"client-{i}", sync_fallback_workers=4,
        )
        for i in range(2)
    ]
    lock = threading.Lock()
    active = 0
    maximum_active = 0

    def sync_one(request):
        nonlocal active, maximum_active
        with lock:
            active += 1
            maximum_active = max(maximum_active, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return request["prompt"], 1, 1, 0.0001

    for obj in clients:
        monkeypatch.setattr(obj, "_sync_one", sync_one)

    def recover(obj, prefix):
        specs = [{"prompt": f"{prefix}-{i}"} for i in range(8)]
        paths = [obj._response_path(spec) for spec in specs]
        outputs = [""] * len(specs)
        obj._complete_missing_sync(specs, list(range(len(specs))), paths, outputs)
        return outputs

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda args: recover(*args),
                                [(clients[0], "a"), (clients[1], "b")]))

    assert all(len(rows) == 8 for rows in results)
    assert maximum_active <= 4


def test_sync_fallback_retries_empty_response_in_same_run(tmp_path, monkeypatch):
    obj = OpenRouterBatch(
        "openai/gpt-6-luna:batch", "test-secret", "https://example.test/v1",
        tmp_path, sync_fallback_workers=1,
    )
    events = []
    obj.event_callback = events.append
    replies = iter(["", "OK"])

    class FakeLLM:
        def __init__(self, **kwargs):
            self.in_tokens = 10
            self.out_tokens = 2
            self.cost = 0.001

        def complete(self, *args, **kwargs):
            return next(replies)

    monkeypatch.setattr("kgrag.openrouter_batch.LLM", FakeLLM)
    monkeypatch.setattr("kgrag.openrouter_batch.time.sleep", lambda _: None)

    assert obj.complete_many([{"prompt": "a"}]) == ["OK"]
    assert obj.failed == 0
    assert obj.calls == 1
    assert obj.in_tokens == 20
    assert obj.out_tokens == 4
    assert obj.cost == pytest.approx(0.002)
    assert [event["event"] for event in events] == [
        "sync_fallback_retry", "sync_fallback_progress"
    ]
    assert events[0]["attempt"] == 1
    assert len(list(tmp_path.glob("response-*.json"))) == 1


def test_sync_fallback_records_one_failure_after_retry_budget(tmp_path, monkeypatch):
    obj = OpenRouterBatch(
        "openai/gpt-6-luna:batch", "test-secret", "https://example.test/v1",
        tmp_path, sync_fallback_workers=1,
    )

    class EmptyLLM:
        instances = 0

        def __init__(self, **kwargs):
            type(self).instances += 1
            self.in_tokens = 0
            self.out_tokens = 0
            self.cost = 0.0

        def complete(self, *args, **kwargs):
            return ""

    monkeypatch.setattr("kgrag.openrouter_batch.LLM", EmptyLLM)
    monkeypatch.setattr("kgrag.openrouter_batch.time.sleep", lambda _: None)

    assert obj.complete_many([{"prompt": "a"}]) == [""]
    assert EmptyLLM.instances == 5
    assert obj.failed == 1
    assert not list(tmp_path.glob("response-*.json"))


def test_sync_fallback_stops_retrying_permanent_http_error(tmp_path, monkeypatch):
    obj = OpenRouterBatch(
        "openai/gpt-6-luna:batch", "test-secret", "https://example.test/v1",
        tmp_path, sync_fallback_workers=1,
    )

    class ForbiddenLLM:
        instances = 0

        def __init__(self, **kwargs):
            type(self).instances += 1
            self.in_tokens = self.out_tokens = 0
            self.cost = 0.0

        def complete(self, *args, **kwargs):
            raise LLMError("mock-model HTTP 403")

    monkeypatch.setattr("kgrag.openrouter_batch.LLM", ForbiddenLLM)
    monkeypatch.setattr("kgrag.openrouter_batch.time.sleep", lambda _: None)

    assert obj.complete_many([{"prompt": "a"}]) == [""]
    assert ForbiddenLLM.instances == 1
    assert obj.failed == 1


def test_per_row_model_does_not_change_paid_batch_identity():
    legacy = [{"custom_id": "request-0", "body": {
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0.0, "max_tokens": 16,
    }}]
    current = [{"custom_id": "request-0", "body": {
        "model": "openai/gpt-6-luna",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0.0, "max_tokens": 16,
    }}]
    assert OpenRouterBatch._hash(legacy, "openai/gpt-6-luna") == (
        OpenRouterBatch._hash(current, "openai/gpt-6-luna"))


def test_timeout_then_resume_never_posts_again(tmp_path, monkeypatch):
    obj = client(tmp_path)
    def pending(method, path, body=None):
        return {"id": "batch-existing", "status": "in_progress"}
    monkeypatch.setattr(obj, "_request", pending)
    with pytest.raises(LLMError, match="rerun to resume"):
        obj.complete_many([{"prompt": "a"}])
    resumed = client(tmp_path)
    calls = wire(monkeypatch, resumed, [response(0)])
    assert resumed.complete_many([{"prompt": "a"}]) == ["OK"]
    assert [c[0] for c in calls] == ["GET"]
    assert calls[0][1] == "/batches/batch-existing"


def test_stalled_batch_is_not_resubmitted_implicitly(tmp_path, monkeypatch):
    obj = OpenRouterBatch(
        "openai/gpt-6-luna:batch", "test-secret", "https://example.test/v1",
        tmp_path, poll_seconds=0.005, timeout_seconds=60,
        stall_timeout_seconds=0.01,
    )
    calls = []

    def pending(method, path, body=None):
        calls.append(method)
        if method == "POST":
            return {"id": "stalled-job", "status": "validating"}
        return {"status": "in_progress", "request_counts": {
            "total": 1, "completed": 0, "failed": 0,
        }}

    monkeypatch.setattr(obj, "_request", pending)
    with pytest.raises(LLMError, match="stalled at 0/1"):
        obj.complete_many([{"prompt": "a"}])
    assert calls.count("POST") == 1
    state = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert state["status"] == "stalled"
    assert state["progress_completed"] == 0


def test_resume_with_zero_completed_rows_does_not_reset_stall_clock(tmp_path, monkeypatch):
    obj = OpenRouterBatch(
        "openai/gpt-6-luna:batch", "test-secret", "https://example.test/v1",
        tmp_path, poll_seconds=0.001, timeout_seconds=1,
        stall_timeout_seconds=0.01,
    )
    spec = {"prompt": "a"}
    request_hash = obj._request_batch_hash([spec])
    state_path = obj._state_path(request_hash)
    obj._atomic_json(state_path, {
        "request_hash": request_hash, "batch_id": "stuck-resumed-job",
        "status": "in_progress", "progress_completed": 0, "progress_failed": 0,
        "progress_since": time.time() - 2,
        "request_hashes": [obj._hash([spec], obj.submit_model)],
    })
    calls = []

    def pending(method, path, body=None):
        calls.append(method)
        return {"id": "stuck-resumed-job", "status": "in_progress",
                "request_counts": {"total": 1, "completed": 0, "failed": 0}}

    monkeypatch.setattr(obj, "_request", pending)
    with pytest.raises(LLMError, match="stalled at 0/1"):
        obj.complete_many([spec])
    assert "POST" not in calls


def test_stalled_batch_sync_recovery_is_explicit_and_persisted(tmp_path, monkeypatch):
    obj = OpenRouterBatch(
        "openai/gpt-6-luna:batch", "test-secret", "https://example.test/v1",
        tmp_path, stalled_sync_fallback_workers=1,
    )
    spec = {"prompt": "a"}
    request_hash = obj._hash([{
        "custom_id": "request-0", "body": {
            "model": "openai/gpt-6-luna", "messages": [
                {"role": "user", "content": "a"}],
            "temperature": 0.0, "max_tokens": 512,
        },
    }], obj.submit_model)
    obj._atomic_json(obj._state_path(request_hash), {
        "request_hash": request_hash, "batch_id": "stalled-job",
        "model": obj.model, "status": "stalled", "updated_at": int(time.time()),
    })
    monkeypatch.setattr(obj, "_sync_one", lambda request: (
        "RECOVERED", 3, 2, 0.004, {"measurement_status": "exact_provider_usage",
                                     "prompt_tokens": 3, "completion_tokens": 2,
                                     "cost_usd": 0.004}))
    assert obj.complete_many([spec]) == ["RECOVERED"]
    assert obj.cost == pytest.approx(0.004)
    assert len(list(tmp_path.glob("response-*.json"))) == 1


def test_stalled_shard_fallback_retries_only_rows_without_receipts(tmp_path, monkeypatch):
    specs = [{"prompt": "a"}, {"prompt": "b"}]
    obj = OpenRouterBatch(
        "openai/gpt-6-luna:batch", "test-secret", "https://example.test/v1",
        tmp_path,
    )
    state_path = obj._state_path(obj._request_batch_hash(specs))
    obj._atomic_json(state_path, {
        "request_hash": state_path.stem, "batch_id": "stalled-job",
        "model": obj.model, "status": "stalled", "updated_at": int(time.time()),
        "request_hashes": [obj._hash([spec], obj.submit_model) for spec in specs],
    })
    obj._atomic_json(obj._response_path(specs[0]), {"text": "A"})

    with pytest.raises(LLMError, match="previously stalled"):
        obj.complete_many(specs)

    resumed = OpenRouterBatch(
        "openai/gpt-6-luna:batch", "test-secret", "https://example.test/v1",
        tmp_path, stalled_sync_fallback_workers=1,
    )
    seen = []
    monkeypatch.setattr(resumed, "_sync_one", lambda request: (
        seen.append(request["prompt"]) or request["prompt"].upper(),
        1, 1, 0.001, {"measurement_status": "exact_provider_usage"}))
    assert resumed.complete_many(specs) == ["A", "B"]
    assert seen == ["b"]


def test_opt_in_unresolved_fallback_returns_empty_with_audit_event(tmp_path, monkeypatch):
    spec = {"prompt": "planner row"}
    obj = OpenRouterBatch(
        "openai/gpt-6-luna:batch", "test-secret", "https://example.test/v1",
        tmp_path, stalled_sync_fallback_workers=1,
        allow_unresolved_fallbacks=True,
    )
    state_path = obj._state_path(obj._request_batch_hash([spec]))
    obj._atomic_json(state_path, {
        "request_hash": state_path.stem, "batch_id": "stalled-job",
        "model": obj.model, "status": "stalled", "updated_at": int(time.time()),
        "request_hashes": [obj._hash([spec], obj.submit_model)],
    })
    events = []
    obj.event_callback = events.append

    def unresolved(requests, missing, paths, outputs, workers=None):
        obj._record_error("synchronous fallback: empty response")

    monkeypatch.setattr(obj, "_complete_missing_sync", unresolved)
    assert obj.complete_many([spec]) == [""]
    event = next(row for row in events
                 if row["event"] == "stalled_batch_unresolved_allowed")
    assert event["count"] == 1
    assert event["request_hashes"] == [obj._hash([spec], obj.submit_model)]


def test_failed_empty_sync_fallback_preserves_provider_usage_in_ledger(
        tmp_path, monkeypatch):
    import kgrag.openrouter_batch as batch_module

    class EmptyUsageLLM:
        def __init__(self, **_kwargs):
            self.in_tokens = 0
            self.out_tokens = 0
            self.cost = 0.0
            self.last_request = {}

        def complete(self, *_args, **_kwargs):
            self.in_tokens = 7
            self.out_tokens = 0
            self.cost = 0.002
            self.last_request = {
                "status": "ok", "attempts": 1, "duration_ms": 4,
                "prompt_tokens": 7, "completion_tokens": 0,
                "cost_usd": 0.002, "generation_id": "empty-generation",
            }
            return ""

    monkeypatch.setattr(batch_module, "LLM", EmptyUsageLLM)
    monkeypatch.setattr(batch_module, "SYNC_FALLBACK_BACKOFF_SECONDS", (0, 0, 0, 0))
    obj = OpenRouterBatch(
        "openai/gpt-6-luna:batch", "test-secret", "https://example.test/v1",
        tmp_path, stalled_sync_fallback_workers=1, allow_unresolved_fallbacks=True,
    )
    events = []
    obj.event_callback = events.append
    obj._complete_missing_sync([{"prompt": "a"}], [0],
                               [tmp_path / "response.json"], [""], workers=1)

    assert obj.in_tokens == 35
    assert obj.out_tokens == 0
    assert obj.cost == pytest.approx(0.01)
    assert obj.request_attempts == 5
    exhausted = next(event for event in events
                     if event["event"] == "sync_fallback_empty_exhausted")
    assert exhausted["provider_usage"]["prompt_tokens"] == 35
    assert exhausted["provider_usage"]["cost_usd"] == pytest.approx(0.01)
    unresolved = next(event for event in events
                      if event["event"] == "sync_fallback_request_unresolved")
    assert unresolved["provider_usage"]["provider_request_attempts"] == 5


def test_missing_empty_truncated_and_error_outputs_are_failures(tmp_path, monkeypatch):
    obj = client(tmp_path)
    wire(monkeypatch, obj, [response(0, ""), response(1, "partial", "length"),
                           {"custom_id": "request-2", "error": {"message": "quota"}}])
    assert obj.complete_many([{"prompt": str(i)} for i in range(4)]) == [""] * 4
    assert obj.failed == 4
    assert not list(tmp_path.glob("response-*.json"))


@pytest.mark.parametrize("results", [[response(0), response(0)], [response(-1)]])
def test_invalid_ids_fail_closed(tmp_path, monkeypatch, results):
    obj = client(tmp_path)
    wire(monkeypatch, obj, results)
    with pytest.raises(LLMError, match="custom_id"):
        obj.complete_many([{"prompt": "a"}])


def test_failed_batch_not_scored(tmp_path, monkeypatch):
    obj = client(tmp_path)
    monkeypatch.setattr(obj, "_request", lambda *a: {
        "id": "failed-job", "status": "failed", "error": {"message": "region"}})
    with pytest.raises(LLMError, match="region"):
        obj.complete_many([{"prompt": "a"}])


def test_expired_batch_preserves_successes_and_retries_only_missing(tmp_path, monkeypatch):
    obj = client(tmp_path)
    monkeypatch.setattr(obj, "_request", lambda *a: {
        "id": "expired-job", "status": "expired", "results": [response(0, "A")],
        "error": {"message": "completion window elapsed"},
    })
    specs = [{"prompt": "a"}, {"prompt": "b"}]
    assert obj.complete_many(specs) == ["A", ""]
    assert obj.failed == 1
    assert len(list(tmp_path.glob("response-*.json"))) == 1

    resumed = client(tmp_path)
    calls = wire(monkeypatch, resumed, [response(0, "B")])
    assert resumed.complete_many(specs) == ["A", "B"]
    assert [call[0] for call in calls] == ["POST", "GET"]
    assert len(calls[0][2]["requests"]) == 1


def test_expired_batch_without_result_rows_uses_explicit_sync_recovery(tmp_path, monkeypatch):
    obj = OpenRouterBatch(
        "openai/gpt-6-luna:batch", "test-secret", "https://example.test/v1",
        tmp_path, stalled_sync_fallback_workers=2,
    )
    events = []
    obj.event_callback = events.append
    calls = []

    def expired(method, path, body=None):
        calls.append((method, path))
        if method == "POST":
            return {"id": "expired-no-results", "status": "validating"}
        if method == "GET" and path == "/batches/expired-no-results":
            return {"id": "expired-no-results", "status": "expired",
                    "request_counts": {"total": 2, "completed": 1, "failed": 0}}
        pytest.fail(f"expired shard should not be resubmitted: {method} {path}")

    monkeypatch.setattr(obj, "_request", expired)
    monkeypatch.setattr(obj, "_get_results", lambda _batch_id: [])
    seen = []

    def sync_one(request):
        seen.append(request["prompt"])
        text = request["prompt"].upper()
        return text, 7, 2, 0.0003, {
            "measurement_status": "exact_provider_usage",
            "prompt_tokens": 7, "completion_tokens": 2,
            "cost_usd": 0.0003, "duration_ms": 25,
        }

    monkeypatch.setattr(obj, "_sync_one", sync_one)
    specs = [{"prompt": "first"}, {"prompt": "second"}]
    assert obj.complete_many(specs) == ["FIRST", "SECOND"]
    assert calls[:2] == [("POST", "/batches"),
                         ("GET", "/batches/expired-no-results")]
    assert sorted(seen) == ["first", "second"]
    assert obj.cost == pytest.approx(0.0006)
    event_names = [event["event"] for event in events]
    assert event_names[0] == "batch_submitted"
    assert "expired_batch_sync_fallback_started" in event_names
    assert event_names[-1] == "expired_batch_sync_fallback_complete"


def test_key_environment_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-env")
    obj = OpenRouterBatch("m", "", "https://example.test", tmp_path)
    assert obj.key == "test-env"


def test_transient_status_404_retried_without_another_post(tmp_path, monkeypatch):
    obj = client(tmp_path)
    calls = []
    def request(method, path, body=None):
        calls.append(method)
        if method == "POST":
            return {"id": "b", "status": "validating"}
        if calls.count("GET") == 1:
            raise LLMError("not yet visible") from urllib.error.HTTPError(path, 404, "missing", {}, None)
        return {"status": "completed", "results": [response(0)]}
    monkeypatch.setattr(obj, "_request", request)
    monkeypatch.setattr("kgrag.openrouter_batch.time.sleep", lambda _: None)
    assert obj.complete_many([{"prompt": "a"}]) == ["OK"]
    assert calls == ["POST", "GET", "GET"]


def test_extended_dns_outage_resumes_same_batch(tmp_path, monkeypatch):
    obj = client(tmp_path)
    obj.timeout_seconds = 60
    calls = wire(monkeypatch, obj, [])
    attempts = []
    def status(batch_id):
        attempts.append(batch_id)
        if len(attempts) < 3:
            raise urllib.error.URLError("DNS unavailable")
        return {"status": "completed", "results": [response(0)]}
    monkeypatch.setattr(obj, "_get_status", status)
    monkeypatch.setattr("kgrag.openrouter_batch.time.sleep", lambda _: None)
    assert obj.complete_many([{"prompt": "a"}]) == ["OK"]
    assert attempts == ["batch-test"] * 3
    assert [c[0] for c in calls] == ["POST"]


def test_remote_disconnected_status_retries_same_batch(tmp_path, monkeypatch):
    obj = client(tmp_path)
    obj.timeout_seconds = 60
    calls = []

    def request(method, path, body=None):
        calls.append(method)
        if method == "POST":
            return {"id": "b", "status": "validating"}
        if calls.count("GET") == 1:
            raise http.client.RemoteDisconnected("peer closed connection")
        return {"status": "completed", "results": [response(0)]}

    monkeypatch.setattr(obj, "_request", request)
    monkeypatch.setattr("kgrag.openrouter_batch.time.sleep", lambda _: None)
    assert obj.complete_many([{"prompt": "a"}]) == ["OK"]
    assert calls == ["POST", "GET", "GET"]


def test_status_auth_error_is_not_retried_forever(tmp_path, monkeypatch):
    obj = client(tmp_path)
    obj.timeout_seconds = 60
    wire(monkeypatch, obj, [])
    def status(batch_id):
        raise LLMError("auth failed") from urllib.error.HTTPError("url", 401, "auth", {}, None)
    monkeypatch.setattr(obj, "_get_status", status)
    with pytest.raises(LLMError, match="auth failed"):
        obj.complete_many([{"prompt": "a"}])
