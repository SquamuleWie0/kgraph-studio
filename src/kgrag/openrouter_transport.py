"""Per-client HTTP CONNECT proxy for OpenRouter HTTPS requests."""
import os
import urllib.request
from urllib.parse import urlsplit


def openrouter_transport(proxy_url=None):
    proxy_url = proxy_url or os.getenv("OPENROUTER_PROXY_URL")
    if not proxy_url:
        return urllib.request.urlopen
    proxy = urlsplit(proxy_url)
    if (proxy.scheme != "http" or not proxy.hostname or not proxy.port
            or proxy.username is not None or proxy.path not in ("", "/")
            or proxy.query or proxy.fragment):
        raise ValueError("OPENROUTER_PROXY_URL requires http://host:port")
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args):
            return None

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def open_request(req, timeout):
        if req.type != "https":
            raise ValueError("OpenRouter proxy requires an HTTPS API endpoint")
        # Install a CONNECT tunnel on this request even if a parent process
        # exported NO_PROXY. TLS authenticates the destination through the tunnel.
        req.add_unredirected_header("Host", req.host)
        req.set_proxy(proxy.netloc, "http")
        return opener.open(req, timeout=timeout)

    return open_request
