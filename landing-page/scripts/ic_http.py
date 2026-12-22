"""urlopen for ic_api.py's calls to the IC service, with one error type.

Kept stdlib-only (no fastapi/auth_api import) so CI can test it, like
neon_manifest.py.
"""
import urllib.error
import urllib.request


def read_url(req: urllib.request.Request, timeout: float):
    """Send ``req`` and return ``(status, body_bytes, headers)``.

    urllib only wraps *connect* failures in ``URLError``. A timeout or dropped
    connection while waiting for the reply comes out as a bare ``TimeoutError``
    / ``ConnectionError``, which ic_api.py's ``except URLError`` handlers miss:
    on production on 2026-12-22 a slow first reply from a just-deployed IC
    turned into a 500 instead of the intended 502. ``HTTPError`` (IC answered
    with 4xx/5xx) passes through unchanged.
    """
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), resp.headers
    except (TimeoutError, ConnectionError) as exc:
        raise urllib.error.URLError(exc) from exc
