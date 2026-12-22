"""ic_http.read_url: a slow or dropped IC reply must surface as URLError."""
import http.server
import os
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ic_http import read_url  # noqa: E402


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/slow":
            time.sleep(1)
            return
        if self.path == "/drop":
            self.close_connection = True
            return
        self.send_response(404 if self.path == "/missing" else 200)
        self.end_headers()
        self.wfile.write(b"body")

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def base():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_ok(base):
    status, body, headers = read_url(urllib.request.Request(base + "/ok"), 5)
    assert (status, body) == (200, b"body") and headers is not None


@pytest.mark.parametrize("path, cause", [("/slow", TimeoutError), ("/drop", ConnectionError)])
def test_lost_reply_is_a_urlerror(base, path, cause):
    with pytest.raises(urllib.error.URLError) as err:
        read_url(urllib.request.Request(base + path), 0.2)
    assert isinstance(err.value.reason, cause)


def test_http_error_passes_through(base):
    with pytest.raises(urllib.error.HTTPError) as err:
        read_url(urllib.request.Request(base + "/missing"), 5)
    assert err.value.code == 404
