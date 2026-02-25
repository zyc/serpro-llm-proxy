from __future__ import annotations

import json
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen

from .auth import UpstreamAuthProvider
from .config import ProxyConfig
from .logging_utils import Logger
from .translator import (
    TranslationOptions,
    TranslationError,
    anthropic_error,
    anthropic_stream_events_from_response,
    anthropic_to_openai,
    estimate_input_tokens,
    looks_like_tool_hallucination,
    openai_message_summary,
    openai_to_anthropic,
    request_has_permission_denied_tool_result,
)


def _send_common_headers(handler: BaseHTTPRequestHandler, content_type: str):
    handler.send_header("Content-Type", content_type)
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Access-Control-Allow-Headers", "content-type,x-api-key,authorization,anthropic-version,anthropic-beta")
    handler.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")


def _write_json(handler: BaseHTTPRequestHandler, status: int, payload: dict):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    _send_common_headers(handler, "application/json")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def _write_sse(handler: BaseHTTPRequestHandler, event: str, payload: dict):
    chunk = f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
    handler.wfile.write(chunk)
    handler.wfile.flush()


def _read_json(handler: BaseHTTPRequestHandler):
    length = int(handler.headers.get("Content-Length", "0"))
    raw = handler.rfile.read(length) if length else b"{}"
    return json.loads(raw.decode("utf-8"))


def _extract_local_auth(handler: BaseHTTPRequestHandler) -> str:
    auth = handler.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return handler.headers.get("x-api-key", "")


def _request_upstream_json(
    cfg: ProxyConfig,
    auth: UpstreamAuthProvider,
    *,
    path: str,
    method: str,
    payload_obj: dict | None = None,
    logger: Logger | None = None,
    req_id: str | None = None,
) -> dict:
    def _send_with_token(bearer_token: str) -> dict:
        headers = {"Authorization": f"Bearer {bearer_token}"}
        data = None
        if payload_obj is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload_obj, ensure_ascii=False).encode("utf-8")
        req = Request(f"{cfg.upstream_base}{path}", data=data, headers=headers, method=method)
        with urlopen(req, timeout=cfg.upstream_timeout_secs) as resp:
            return json.loads(resp.read().decode("utf-8"))

    token = auth.get_bearer_token()
    try:
        return _send_with_token(token)
    except HTTPError as exc:
        if exc.code != 401 or not auth.can_refresh:
            raise
        # Discard first unauthorized response body and refresh token once.
        _ = exc.read()
        if logger:
            logger.log("warn", "upstream_401_refreshing_oauth_token", req_id=req_id)
        auth.get_bearer_token(force_refresh=True)
        return _send_with_token(auth.get_bearer_token())


def _call_upstream(cfg: ProxyConfig, auth: UpstreamAuthProvider, payload_obj: dict, logger: Logger, req_id: str) -> dict:
    return _request_upstream_json(
        cfg,
        auth,
        path="/v1/chat/completions",
        method="POST",
        payload_obj=payload_obj,
        logger=logger,
        req_id=req_id,
    )


def _call_upstream_models(cfg: ProxyConfig, auth: UpstreamAuthProvider, logger: Logger) -> dict:
    return _request_upstream_json(cfg, auth, path="/v1/models", method="GET", logger=logger)


def make_handler(cfg: ProxyConfig, logger: Logger):
    translation_opts = TranslationOptions(
        inject_tool_discipline=cfg.inject_tool_discipline,
        force_tool_choice=cfg.force_tool_choice,
    )
    upstream_auth = UpstreamAuthProvider(cfg, logger)

    class Handler(BaseHTTPRequestHandler):
        server_version = "SERPROAnthropicProxy/0.3"

        def _route_key(self):
            parts = urlsplit(self.path)
            return parts.path.rstrip("/") or "/", parse_qs(parts.query)

        def do_OPTIONS(self):
            self.send_response(204)
            _send_common_headers(self, "application/json")
            self.end_headers()

        def do_GET(self):
            path, _ = self._route_key()
            if path in ("/", "/health"):
                return _write_json(
                    self,
                    200,
                    {
                        "ok": True,
                        "service": "anthropic_serpro_llm_proxy",
                        "upstream_base": cfg.upstream_base,
                        "upstream_auth_mode": upstream_auth.mode,
                        "tokenizer_mode": cfg.tokenizer_mode,
                    },
                )
            if path == "/v1/models":
                if not cfg.upstream_base or not upstream_auth.is_configured():
                    return _write_json(self, 500, {"error": "missing_upstream_config"})
                try:
                    return _write_json(self, 200, _call_upstream_models(cfg, upstream_auth, logger))
                except Exception as exc:
                    return _write_json(self, 502, {"error": "upstream_models_failed", "detail": str(exc)})
            return _write_json(self, 404, {"error": "not_found"})

        def do_POST(self):
            req_id = uuid.uuid4().hex[:12]
            path, query = self._route_key()

            if path == "/api/event_logging/batch":
                return _write_json(self, 200, {"ok": True})

            if cfg.local_api_key and _extract_local_auth(self) != cfg.local_api_key:
                return _write_json(self, 401, {"error": "unauthorized", "detail": "invalid local api key"})

            try:
                body = _read_json(self)
            except json.JSONDecodeError as exc:
                return _write_json(self, 400, anthropic_error("invalid_request_error", f"invalid json: {exc}"))

            if path == "/v1/messages/count_tokens":
                return _write_json(self, 200, {"input_tokens": estimate_input_tokens(body.get("messages", []), body.get("system"))})
            if path != "/v1/messages":
                return _write_json(self, 404, {"error": "not_found"})
            if not cfg.upstream_base or not upstream_auth.is_configured():
                return _write_json(
                    self,
                    500,
                    anthropic_error(
                        "api_error",
                        "missing upstream config (set SERPRO_LLM_BASE_URL and OAuth2 vars SERPRO_LLM_AUTH_URL/SERPRO_LLM_CLIENT_ID/SERPRO_LLM_CLIENT_SECRET, or static token SERPRO_LLM_ACCESS_TOKEN)",
                    ),
                )
            if "model" not in body or "messages" not in body:
                return _write_json(self, 400, anthropic_error("invalid_request_error", "model and messages are required"))

            try:
                upstream_payload = anthropic_to_openai(body, translation_opts)
            except TranslationError as exc:
                return _write_json(self, 400, anthropic_error("invalid_request_error", str(exc)))
            logger.log(
                "info",
                "request",
                req_id=req_id,
                path=path,
                beta=bool(query.get("beta")),
                model=body.get("model"),
                stream=bool(body.get("stream")),
                message_count=len(body.get("messages", [])),
                has_tools=bool(body.get("tools")),
            )
            if cfg.trace_tools:
                logger.log(
                    "info",
                    "tools_in_request",
                    req_id=req_id,
                    tool_names=[t.get("name") for t in (body.get("tools") or []) if isinstance(t, dict)],
                    anthropic_tool_choice=body.get("tool_choice"),
                    forced_tool_choice=cfg.force_tool_choice or None,
                )
            if cfg.debug:
                logger.log("debug", "upstream_payload_keys", req_id=req_id, keys=sorted(upstream_payload.keys()))

            try:
                upstream_json = _call_upstream(cfg, upstream_auth, upstream_payload, logger, req_id)
                if cfg.trace_tools:
                    logger.log("info", "tools_in_response", req_id=req_id, **openai_message_summary(upstream_json))

                summary = openai_message_summary(upstream_json)
                permission_denied_context = request_has_permission_denied_tool_result(body.get("messages", []))
                should_retry_no_tool = (
                    cfg.retry_tool_hallucination
                    and body.get("tools")
                    and summary["tool_calls"] == 0
                    and (looks_like_tool_hallucination(summary["text_preview"]) or permission_denied_context)
                )
                if should_retry_no_tool:
                    retry_payload = dict(upstream_payload)
                    retry_instruction = (
                        "A previous tool call failed due to permission/sandbox limits. "
                        "If the task still requires a tool, issue another appropriate tool call "
                        "with an adjusted command/parameters instead of stopping with an apology."
                        if permission_denied_context
                        else "Use an available tool now when relevant. Do not simulate execution or claim lack of access."
                    )
                    retry_payload["messages"] = [
                        {"role": "system", "content": retry_instruction},
                        *list(retry_payload.get("messages", [])),
                    ]
                    retry_payload["tool_choice"] = "required"
                    logger.log(
                        "warn",
                        "retry_tool_hallucination",
                        req_id=req_id,
                        permission_denied_context=permission_denied_context,
                    )
                    upstream_json = _call_upstream(cfg, upstream_auth, retry_payload, logger, req_id)
                    if cfg.trace_tools:
                        logger.log("info", "tools_in_response_retry", req_id=req_id, **openai_message_summary(upstream_json))
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                logger.log("error", "upstream_http_error", req_id=req_id, status=exc.code)
                return _write_json(self, exc.code, anthropic_error("api_error", detail))
            except URLError as exc:
                logger.log("error", "upstream_unreachable", req_id=req_id, detail=str(exc))
                return _write_json(self, 502, anthropic_error("api_error", str(exc)))
            except Exception as exc:
                logger.log("error", "upstream_invalid_response", req_id=req_id, detail=str(exc))
                return _write_json(self, 502, anthropic_error("api_error", str(exc)))

            anthropic_resp = openai_to_anthropic(upstream_json, body["model"])
            logger.log(
                "info",
                "response",
                req_id=req_id,
                stop_reason=anthropic_resp.get("stop_reason"),
                input_tokens=anthropic_resp.get("usage", {}).get("input_tokens", 0),
                output_tokens=anthropic_resp.get("usage", {}).get("output_tokens", 0),
            )

            if body.get("stream"):
                self.send_response(200)
                _send_common_headers(self, "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for event, payload in anthropic_stream_events_from_response(anthropic_resp):
                    _write_sse(self, event, payload)
                self.close_connection = True
                return

            return _write_json(self, 200, anthropic_resp)

        def log_message(self, fmt, *args):
            if cfg.debug:
                super().log_message(fmt, *args)

    return Handler


def run_server(cfg: ProxyConfig, logger: Logger):
    if cfg.has_upstream_oauth():
        auth_mode = "oauth2_client_credentials"
    elif cfg.has_static_upstream_token():
        auth_mode = "static_bearer"
    else:
        auth_mode = "none"
    print(f"proxy listening on http://{cfg.host}:{cfg.port} -> {cfg.upstream_base or '<unset>'} (auth={auth_mode})", flush=True)
    server = ThreadingHTTPServer((cfg.host, cfg.port), make_handler(cfg, logger))
    server.serve_forever()
