"""LLM request diagnostics are deterministic and do not include response bodies."""

from __future__ import annotations

import io
import threading
import urllib.error

import pytest

from kgrag.llm import LLM, LLMError


class _Response:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return b'{"id":"gen-1","choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":7,"completion_tokens":3,"cost":0.0002}}'


def _llm(opener, retries=2):
    llm = LLM.__new__(LLM)
    llm.provider = "openai"
    llm.model = "mock-model"
    llm.base_url = "https://example.invalid/v1"
    llm.key = "not-a-real-key"
    llm.timeout = 1
    llm.retries = retries
    llm._open = opener
    llm.calls = llm.failed = llm.in_tokens = llm.out_tokens = 0
    llm.cost = 0.0
    llm.token_usage_calls = 0
    llm.cost_usage_calls = 0
    llm._usage_lock = threading.Lock()
    llm.last_request = {}
    return llm


def test_complete_records_success_attempts_and_duration(monkeypatch):
    monkeypatch.setattr("kgrag.llm.time.sleep", lambda *_: None)
    llm = _llm(lambda *_args, **_kwargs: _Response())
    assert llm.complete("hello") == "ok"
    assert llm.last_request == {
        "status": "ok", "attempts": 1, "retries": 0,
        "duration_ms": llm.last_request["duration_ms"], "error_categories": [],
        "prompt_tokens": 7, "completion_tokens": 3,
        "cost_usd": 0.0002, "generation_id": "gen-1",
    }
    assert (llm.calls, llm.in_tokens, llm.out_tokens, llm.cost) == (1, 7, 3, 0.0002)
    assert (llm.token_usage_calls, llm.cost_usage_calls) == (1, 1)


def test_complete_does_not_invent_missing_provider_usage(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda *_: None)

    class NoUsageResponse(_Response):
        def read(self):
            return b'{"id":"gen-2","choices":[{"message":{"content":"ok"}}]}'

    llm = _llm(lambda *_args, **_kwargs: NoUsageResponse())
    assert llm.complete("hello") == "ok"
    assert llm.calls == 1
    assert llm.token_usage_calls == 0
    assert llm.cost_usage_calls == 0
    assert llm.in_tokens == llm.out_tokens == llm.cost == 0


def test_complete_records_safe_http_error_categories(monkeypatch):
    monkeypatch.setattr("kgrag.llm.time.sleep", lambda *_: None)

    def fail(*_args, **_kwargs):
        raise urllib.error.HTTPError("https://example.invalid", 503,
                                     "unavailable", {}, io.BytesIO(b"account secret"))

    llm = _llm(fail, retries=2)
    with pytest.raises(LLMError):
        llm.complete("hello")
    assert llm.last_request["status"] == "error"
    assert llm.last_request["attempts"] == 2
    assert llm.last_request["retries"] == 1
    assert llm.last_request["error_categories"] == ["HTTP_503", "HTTP_503"]
    assert llm.last_request["final_error"] == "HTTP_503"
    assert "secret" not in str(llm.last_request)


def test_complete_does_not_retry_permanent_http_error(monkeypatch):
    monkeypatch.setattr("kgrag.llm.time.sleep", lambda *_: None)

    def fail(*_args, **_kwargs):
        raise urllib.error.HTTPError("https://example.invalid", 403,
                                     "forbidden", {}, None)

    llm = _llm(fail, retries=5)
    with pytest.raises(LLMError):
        llm.complete("hello")
    assert llm.last_request["attempts"] == 1
    assert llm.last_request["error_categories"] == ["HTTP_403"]
