"""Minimal LLM client (stdlib only). Two wire formats, no SDKs.

    provider = gemini  -> generativelanguage.googleapis.com/v1beta
    provider = openai  -> any /v1/chat/completions (relays, DashScope, DeepSeek...)

Config resolution order (first hit wins):
    KG_LLM_PROVIDER / KG_LLM_BASE_URL / KG_LLM_MODEL / KG_LLM_API_KEY
    then ~/.env: Google_API_Key (gemini only)

Kept deliberately small: this is used for query decomposition (~300 output
tokens per call), not as a general chat client.
"""

from __future__ import annotations

import json
import os
import re
import time
import threading
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from pathlib import Path
from .openrouter_transport import openrouter_transport

ENV_PATH = Path.home() / ".env"
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_FALLBACKS = ("gemini-2.0-flash", "gemini-flash-latest", "gemini-1.5-flash")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def load_env(path: Path = ENV_PATH) -> None:
    """Parse a flat KEY=VALUE file into os.environ (no export syntax, no quoting)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, provider: str | None = None, model: str | None = None,
                 base_url: str | None = None, api_key: str | None = None,
                 timeout: int = 60, retries: int = 3, proxy_url: str | None = None):
        load_env()
        self.provider = provider or os.environ.get("KG_LLM_PROVIDER", "gemini")
        self.timeout = timeout
        self.retries = retries
        self.calls = 0
        self.failed = 0
        self.in_tokens = 0
        self.out_tokens = 0
        self.cost = 0.0
        self.token_usage_calls = 0
        self.cost_usage_calls = 0
        self._usage_lock = threading.Lock()
        self._request_local = threading.local()

        if self.provider == "openai":
            self.base_url = (base_url or os.environ.get("KG_LLM_BASE_URL", "")).rstrip("/")
            self.model = model or os.environ.get("KG_LLM_MODEL", "gpt-4o-mini")
            if urlsplit(self.base_url).hostname == "openrouter.ai":
                load_env(Path.home() / ".config/kg-graphrag/openrouter.env")
                self.key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
                self._open = openrouter_transport(proxy_url)
            else:
                self.key = api_key or os.environ.get("KG_LLM_API_KEY", "")
                self._open = urllib.request.urlopen
            if not self.base_url or not self.key:
                raise LLMError("openai provider needs KG_LLM_BASE_URL and KG_LLM_API_KEY")
        else:
            self.key = api_key or os.environ.get("Google_API_Key") or os.environ.get("GOOGLE_API_KEY", "")
            if not self.key:
                raise LLMError("Google_API_Key not found in ~/.env")
            self.model = model or os.environ.get("KG_LLM_MODEL", GEMINI_MODEL)
            self.base_url = ""

    # ---------------- transport ----------------
    def _gemini(self, model: str, prompt: str, system: str | None, temperature: float,
                max_tokens: int, json_out: bool) -> dict:
        gen: dict = {"temperature": temperature, "maxOutputTokens": max_tokens}
        if json_out:
            gen["responseMimeType"] = "application/json"
        body: dict = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": gen}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        url = GEMINI_URL.format(model=model) + f"?key={self.key}"
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        usage = data.get("usageMetadata", {})
        parts = data["candidates"][0]["content"]["parts"]
        return {"text": "".join(p.get("text", "") for p in parts).strip(),
                "prompt_tokens": usage.get("promptTokenCount"),
                "completion_tokens": usage.get("candidatesTokenCount"),
                "cost_usd": None, "generation_id": data.get("responseId")}

    def _openai(self, prompt: str, system: str | None, temperature: float,
                max_tokens: int, json_out: bool) -> dict:
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        body: dict = {"model": self.model, "messages": msgs,
                      "temperature": temperature, "max_tokens": max_tokens}
        if json_out:
            body["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
            method="POST",
        )
        with self._open(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        usage = data.get("usage", {})
        return {"text": (data["choices"][0]["message"]["content"] or "").strip(),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "cost_usd": usage.get("cost"),
                "generation_id": data.get("id")}

    @property
    def last_request(self) -> dict:
        local = getattr(self, "_request_local", None)
        return getattr(local, "last_request", {})

    @last_request.setter
    def last_request(self, value: dict) -> None:
        if not hasattr(self, "_request_local"):
            self._request_local = threading.local()
        self._request_local.last_request = value

    def complete(self, prompt: str, system: str | None = None, temperature: float = 0.0,
                 max_tokens: int = 512, json_out: bool = False) -> str:
        started = time.monotonic()
        self.last_request = {"attempts": 0, "retries": 0, "duration_ms": 0,
                             "error_categories": [], "prompt_tokens": 0,
                             "completion_tokens": 0, "cost_usd": 0.0,
                             "generation_id": None}
        models = [self.model]
        if self.provider == "gemini":
            models += [m for m in GEMINI_FALLBACKS if m != self.model]

        last: Exception | None = None
        errors: list[str] = []
        attempts = 0
        for model in models:
            for attempt in range(self.retries):
                attempts += 1
                try:
                    if self.provider == "openai":
                        out = self._openai(prompt, system, temperature, max_tokens, json_out)
                    else:
                        out = self._gemini(model, prompt, system, temperature, max_tokens, json_out)
                    prompt_tokens = out.get("prompt_tokens")
                    completion_tokens = out.get("completion_tokens")
                    cost_usd = out.get("cost_usd")
                    with self._usage_lock:
                        self.calls += 1
                        if isinstance(prompt_tokens, (int, float)) and isinstance(completion_tokens, (int, float)):
                            self.in_tokens += int(prompt_tokens)
                            self.out_tokens += int(completion_tokens)
                            self.token_usage_calls += 1
                        if isinstance(cost_usd, (int, float)):
                            self.cost += float(cost_usd)
                            self.cost_usage_calls += 1
                    self.last_request = {
                        "status": "ok",
                        "attempts": attempts, "retries": attempts - 1,
                        "duration_ms": round((time.monotonic() - started) * 1000),
                        "error_categories": errors,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "cost_usd": cost_usd,
                        "generation_id": out.get("generation_id"),
                    }
                    return out["text"]
                except urllib.error.HTTPError as exc:
                    last = LLMError(f"{model} HTTP {exc.code}")
                    errors.append(f"HTTP_{exc.code}")
                    # 400/401/403/404 = bad model or key -> try next model
                    if exc.code in (400, 401, 403, 404, 402):
                        break
                    time.sleep(1.5 * (attempt + 1))
                except Exception as exc:  # network, timeout, malformed JSON
                    last = exc
                    if isinstance(exc, urllib.error.URLError):
                        reason = exc.reason
                        category = type(reason).__name__ if isinstance(reason, BaseException) else "URLError"
                    elif isinstance(exc, TimeoutError):
                        category = "TimeoutError"
                    elif isinstance(exc, json.JSONDecodeError):
                        category = "InvalidJSON"
                    else:
                        category = type(exc).__name__
                    errors.append(category)
                    time.sleep(1.5 * (attempt + 1))
        with self._usage_lock:
            self.failed += 1
        self.last_request = {
            "status": "error",
            "attempts": attempts, "retries": max(0, attempts - 1),
            "duration_ms": round((time.monotonic() - started) * 1000),
            "error_categories": errors,
            "final_error": errors[-1] if errors else type(last).__name__,
            "prompt_tokens": 0, "completion_tokens": 0,
            "cost_usd": 0.0, "generation_id": None,
        }
        raise LLMError(str(last))

    # ---------------- helpers ----------------
    def complete_json(self, prompt: str, system: str | None = None, max_tokens: int = 512) -> dict:
        return parse_json(self.complete(prompt, system=system, max_tokens=max_tokens, json_out=True))

    @property
    def cost_note(self) -> str:
        return (f"provider={self.provider} model={self.model} calls={self.calls} "
                f"in={self.in_tokens} out={self.out_tokens} cost=${self.cost:.4f}")


_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S)


def parse_json(text: str) -> dict:
    """Tolerate fences, preamble prose, and trailing commentary."""
    if not text:
        raise LLMError("empty response")
    m = _FENCE.search(text)
    if m:
        text = m.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(text[start : end + 1])
    raise LLMError(f"no JSON object in: {text[:120]}")
