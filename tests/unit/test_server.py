from __future__ import annotations

import errno
from http.server import BaseHTTPRequestHandler
from types import SimpleNamespace
from typing import cast

import pytest

from anthropic_serpro_llm_proxy.server import _is_client_disconnect_error, _write_json, _write_sse


class _RaisingWriter:
    def __init__(self, exc: OSError):
        self._exc = exc

    def write(self, _data):
        raise self._exc

    def flush(self):
        raise self._exc


class _FakeHandler:
    def __init__(self, *, wfile=None, end_headers_exc: OSError | None = None):
        self.wfile = wfile or SimpleNamespace(write=lambda _data: None, flush=lambda: None)
        self._end_headers_exc = end_headers_exc

    def send_response(self, _status: int):
        return None

    def send_header(self, _name: str, _value: str):
        return None

    def end_headers(self):
        if self._end_headers_exc is not None:
            raise self._end_headers_exc
        return None


def test_is_client_disconnect_error_recognizes_common_socket_errors():
    assert _is_client_disconnect_error(BrokenPipeError(errno.EPIPE, "broken pipe")) is True
    assert _is_client_disconnect_error(ConnectionResetError(errno.ECONNRESET, "reset")) is True
    assert _is_client_disconnect_error(OSError(errno.ECONNABORTED, "aborted")) is True
    assert _is_client_disconnect_error(OSError(errno.EINVAL, "invalid")) is False


def test_write_json_returns_false_on_client_disconnect_during_end_headers():
    handler = _FakeHandler(end_headers_exc=BrokenPipeError(errno.EPIPE, "broken pipe"))
    assert _write_json(cast(BaseHTTPRequestHandler, handler), 200, {"ok": True}) is False


def test_write_sse_returns_false_on_client_disconnect_during_write():
    handler = _FakeHandler(wfile=_RaisingWriter(ConnectionResetError(errno.ECONNRESET, "reset")))
    assert _write_sse(cast(BaseHTTPRequestHandler, handler), "message_stop", {"type": "message_stop"}) is False


def test_write_json_reraises_unexpected_oserror():
    handler = _FakeHandler(end_headers_exc=OSError(errno.EINVAL, "invalid"))
    with pytest.raises(OSError):
        _write_json(cast(BaseHTTPRequestHandler, handler), 200, {"ok": True})
