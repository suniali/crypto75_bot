import json
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional


def _build_verified_ssl_context() -> ssl.SSLContext:
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
    return ctx


def _build_unverified_ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    if hasattr(ssl, "OP_IGNORE_UNEXPECTED_EOF"):
        ctx.options |= ssl.OP_IGNORE_UNEXPECTED_EOF
    return ctx


SSL_CONTEXT = _build_unverified_ssl_context()
_VERIFIED_SSL_CONTEXT = _build_verified_ssl_context()


def _open_with_ssl_fallback(req: urllib.request.Request, timeout: int = 12) -> str:
    contexts = [_VERIFIED_SSL_CONTEXT, SSL_CONTEXT]
    last_exc: Optional[BaseException] = None

    for ctx in contexts:
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                    return resp.read().decode("utf-8", errors="replace")
            except urllib.error.URLError as exc:
                last_exc = exc
                reason = getattr(exc, "reason", exc)
                is_ssl = isinstance(reason, ssl.SSLError) or "SSL" in str(reason)
                if not is_ssl and attempt == 1:
                    raise
                time.sleep(0.35)
            except ssl.SSLError as exc:
                last_exc = exc
                time.sleep(0.35)

    if last_exc:
        raise last_exc
    raise RuntimeError("خطای نامشخص در ارتباط شبکه.")


def http_get_text(
    url: str,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = 12,
) -> str:
    if params:
        query = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}{query}"

    req_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "Accept": "application/json, text/xml, */*",
    }
    if headers:
        req_headers.update(headers)

    req = urllib.request.Request(url, headers=req_headers, method="GET")
    return _open_with_ssl_fallback(req, timeout=timeout)


def http_get_json(
    url: str,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = 12,
) -> Any:
    raw = http_get_text(url=url, params=params, headers=headers, timeout=timeout)
    return json.loads(raw)