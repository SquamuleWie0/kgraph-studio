import urllib.request

from kgrag.openrouter_transport import openrouter_transport


def test_tunnel_preserves_destination_host_even_with_no_proxy(monkeypatch):
    seen = []

    class Stub:
        def open(self, req, timeout):
            seen.append((req.host, req._tunnel_host, req.get_header("Host"), timeout))

    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: Stub())
    transport = openrouter_transport("http://127.0.0.1:7890")
    for path in ("chat/completions", "batches", "batches/job"):
        transport(urllib.request.Request(f"https://openrouter.ai/api/v1/{path}"), timeout=10)
    assert seen == [("127.0.0.1:7890", "openrouter.ai", "openrouter.ai", 10)] * 3
