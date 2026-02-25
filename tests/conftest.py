"""Shared test helpers for unit and end-to-end proxy tests."""

from __future__ import annotations

import json
import socket
import threading
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from anthropic_serpro_llm_proxy.config import ProxyConfig
from anthropic_serpro_llm_proxy.logging_utils import Logger
from anthropic_serpro_llm_proxy.server import make_handler


def find_free_port(host: str = "127.0.0.1") -> int:
    """Return an available TCP port bound to the given host."""
    with socket.socket() as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


@contextmanager
def running_http_server(server: ThreadingHTTPServer):
    """Run a `ThreadingHTTPServer` in a daemon thread for the duration of a context."""
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def http_request(
    method: str,
    url: str,
    *,
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 5,
) -> tuple[int, dict[str, str], bytes]:
    """Perform an HTTP request and return status, headers and raw body bytes."""
    req_headers = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = Request(url, method=method.upper(), headers=req_headers, data=data)
    try:
        with urlopen(req, timeout=timeout) as resp:
            return int(resp.status), dict(resp.headers.items()), resp.read()
    except HTTPError as exc:
        return int(exc.code), dict(exc.headers.items()), exc.read()


def http_json(
    method: str,
    url: str,
    *,
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 5,
) -> tuple[int, dict]:
    """Perform an HTTP request and decode the JSON response body."""
    status, _, raw = http_request(method, url, payload=payload, headers=headers, timeout=timeout)
    return status, json.loads(raw.decode("utf-8"))


def http_text(
    method: str,
    url: str,
    *,
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 5,
) -> tuple[int, str]:
    """Perform an HTTP request and decode the response body as text."""
    status, _, raw = http_request(method, url, payload=payload, headers=headers, timeout=timeout)
    return status, raw.decode("utf-8", errors="replace")


@contextmanager
def running_real_proxy(
    cfg: ProxyConfig,
    *,
    logger: Any | None = None,
    trace_tools: bool | None = None,
):
    """Run the proxy with a temporary localhost port for real-upstream E2E tests."""
    cfg = ProxyConfig(
        **{
            **cfg.__dict__,
            "host": "127.0.0.1",
            "port": find_free_port(),
            **({"trace_tools": trace_tools} if trace_tools is not None else {}),
        }
    )
    proxy_logger = logger or Logger(debug_enabled=False, json_output=False)
    server = ThreadingHTTPServer((cfg.host, cfg.port), make_handler(cfg, proxy_logger))
    with running_http_server(server):
        yield f"http://{cfg.host}:{cfg.port}"
