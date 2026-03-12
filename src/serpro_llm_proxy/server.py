"""HTTP proxy server that translates Anthropic-compatible requests to SERPRO/OpenAI upstream."""

from __future__ import annotations

import errno
import json
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen

from .auth import UpstreamAuthProvider
from .config import ProxyConfig
from .logging_utils import Logger
from .translator import (
    TranslationError,
    TranslationOptions,
    anthropic_error,
    anthropic_stream_events_from_response,
    anthropic_to_openai,
    estimate_input_tokens,
    looks_like_tool_hallucination,
    openai_message_summary,
    openai_to_anthropic,
    request_has_permission_denied_tool_result,
)


def _truncate_log_text(value: str, limit: int = 500) -> str:
    if len(value) <= limit:
        return value
    return f"{value[:limit]}...<truncated>"


def _is_client_disconnect_error(exc: BaseException) -> bool:
    if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
        return True
    if isinstance(exc, OSError):
        return exc.errno in (errno.EPIPE, errno.ECONNRESET, errno.ECONNABORTED)
    return False


def _send_common_headers(handler: BaseHTTPRequestHandler, content_type: str):
    handler.send_header("Content-Type", content_type)
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header(
        "Access-Control-Allow-Headers",
        "content-type,x-api-key,authorization,anthropic-version,anthropic-beta",
    )
    handler.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")


def _write_json(handler: BaseHTTPRequestHandler, status: int, payload: dict):
    try:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        handler.send_response(status)
        _send_common_headers(handler, "application/json")
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)
        return True
    except OSError as exc:
        if _is_client_disconnect_error(exc):
            return False
        raise


def _write_sse(handler: BaseHTTPRequestHandler, event: str, payload: dict):
    try:
        chunk = f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
        handler.wfile.write(chunk)
        handler.wfile.flush()
        return True
    except OSError as exc:
        if _is_client_disconnect_error(exc):
            return False
        raise


def _read_json(handler: BaseHTTPRequestHandler):
    length = int(handler.headers.get("Content-Length", "0"))
    raw = handler.rfile.read(length) if length else b"{}"
    return json.loads(raw.decode("utf-8"))


def _extract_local_auth(handler: BaseHTTPRequestHandler) -> str:
    auth = handler.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return handler.headers.get("x-api-key", "")


def _request_upstream_json(  # pylint: disable=too-many-arguments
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


def _call_upstream(
    cfg: ProxyConfig,
    auth: UpstreamAuthProvider,
    payload_obj: dict,
    logger: Logger,
    req_id: str,
) -> dict:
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


def make_handler(cfg: ProxyConfig, logger: Any):  # pylint: disable=too-many-statements
    """Build the request handler class bound to the given runtime config."""
    translation_opts = TranslationOptions(
        inject_tool_discipline=cfg.inject_tool_discipline,
        force_tool_choice=cfg.force_tool_choice,
    )
    upstream_auth = UpstreamAuthProvider(cfg, logger)

    class Handler(BaseHTTPRequestHandler):
        # BaseHTTPRequestHandler requires `do_GET`/`do_POST` naming and mutates connection state.
        # pylint: disable=invalid-name,attribute-defined-outside-init
        """Anthropic-compatible HTTP handler backed by the SERPRO/OpenAI upstream."""

        server_version = "SERPROLLMProxy/0.3"

        def _route_key(self):
            parts = urlsplit(self.path)
            return parts.path.rstrip("/") or "/", parse_qs(parts.query)

        def _write_json_response(  # pylint: disable=too-many-arguments
            self,
            status: int,
            payload: dict,
            *,
            method: str,
            phase: str,
            req_id: str | None = None,
            path: str | None = None,
        ):
            if _write_json(self, status, payload) is False:
                logger.log(
                    "info",
                    "client_disconnected",
                    req_id=req_id,
                    method=method,
                    path=path or getattr(self, "path", ""),
                    phase=phase,
                    error_type="BrokenPipeOrConnectionReset",
                )
                self.close_connection = True

        def do_OPTIONS(self):
            """Handle CORS preflight requests."""
            try:
                self.send_response(204)
                _send_common_headers(self, "application/json")
                self.end_headers()
            except OSError as exc:
                if _is_client_disconnect_error(exc):
                    logger.log(
                        "info",
                        "client_disconnected",
                        method="OPTIONS",
                        path=getattr(self, "path", ""),
                        phase="options_headers",
                        error_type=type(exc).__name__,
                        errno=getattr(exc, "errno", None),
                    )
                    self.close_connection = True
                    return
                raise

        def do_GET(self):
            """Handle health and models endpoints."""
            path, _ = self._route_key()
            if path in ("/", "/health"):
                return self._write_json_response(
                    200,
                    {
                        "ok": True,
                        "service": "serpro_llm_proxy",
                        "upstream_base": cfg.upstream_base,
                        "upstream_auth_mode": upstream_auth.mode,
                        "tokenizer_mode": cfg.tokenizer_mode,
                    },
                    method="GET",
                    phase="health_response",
                    path=path,
                )
            if path == "/v1/models":
                if not cfg.upstream_base or not upstream_auth.is_configured():
                    return self._write_json_response(
                        500,
                        {"error": "missing_upstream_config"},
                        method="GET",
                        phase="models_missing_upstream_config",
                        path=path,
                    )
                try:
                    return self._write_json_response(
                        200,
                        _call_upstream_models(cfg, upstream_auth, logger),
                        method="GET",
                        phase="models_response",
                        path=path,
                    )
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    return self._write_json_response(
                        502,
                        {"error": "upstream_models_failed", "detail": str(exc)},
                        method="GET",
                        phase="models_upstream_failed",
                        path=path,
                    )
            return self._write_json_response(404, {"error": "not_found"}, method="GET", phase="not_found", path=path)

        def do_POST(self):  # pylint: disable=too-many-locals,too-many-branches,too-many-statements,too-many-return-statements
            """Handle Anthropic-compatible POST endpoints."""
            req_id = uuid.uuid4().hex[:12]
            path, query = self._route_key()

            if path == "/api/event_logging/batch":
                return self._write_json_response(
                    200,
                    {"ok": True},
                    method="POST",
                    phase="event_logging_batch",
                    req_id=req_id,
                    path=path,
                )

            if cfg.local_api_key and _extract_local_auth(self) != cfg.local_api_key:
                return self._write_json_response(
                    401,
                    {"error": "unauthorized", "detail": "invalid local api key"},
                    method="POST",
                    phase="local_auth_failed",
                    req_id=req_id,
                    path=path,
                )

            try:
                body = _read_json(self)
            except json.JSONDecodeError as exc:
                return self._write_json_response(
                    400,
                    anthropic_error("invalid_request_error", f"invalid json: {exc}"),
                    method="POST",
                    phase="invalid_json",
                    req_id=req_id,
                    path=path,
                )

            if path == "/v1/messages/count_tokens":
                return self._write_json_response(
                    200,
                    {
                        "input_tokens": estimate_input_tokens(
                            body.get("messages", []),
                            body.get("system"),
                            model=body.get("model"),
                            tokenizer_mode=cfg.tokenizer_mode,
                        )
                    },
                    method="POST",
                    phase="count_tokens_response",
                    req_id=req_id,
                    path=path,
                )

            # OpenAI-native endpoint: pass-through with OAuth token management
            if path == "/v1/chat/completions":
                return self._handle_openai_passthrough(body, req_id, path)

            if path != "/v1/messages":
                return self._write_json_response(
                    404,
                    {"error": "not_found"},
                    method="POST",
                    phase="not_found",
                    req_id=req_id,
                    path=path,
                )
            if not cfg.upstream_base or not upstream_auth.is_configured():
                missing_cfg_detail = (
                    "missing upstream config (set SERPRO_LLM_BASE_URL and OAuth2 vars "
                    "SERPRO_LLM_AUTH_URL/SERPRO_LLM_CLIENT_ID/SERPRO_LLM_CLIENT_SECRET, "
                    "or static token SERPRO_LLM_ACCESS_TOKEN)"
                )
                return self._write_json_response(
                    500,
                    anthropic_error(
                        "api_error",
                        missing_cfg_detail,
                    ),
                    method="POST",
                    phase="missing_upstream_config",
                    req_id=req_id,
                    path=path,
                )
            if "model" not in body or "messages" not in body:
                return self._write_json_response(
                    400,
                    anthropic_error("invalid_request_error", "model and messages are required"),
                    method="POST",
                    phase="missing_required_fields",
                    req_id=req_id,
                    path=path,
                )

            try:
                upstream_payload = anthropic_to_openai(body, translation_opts)
            except TranslationError as exc:
                return self._write_json_response(
                    400,
                    anthropic_error("invalid_request_error", str(exc)),
                    method="POST",
                    phase="translation_error",
                    req_id=req_id,
                    path=path,
                )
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
                    anthropic_disable_parallel_tool_use=body.get("disable_parallel_tool_use"),
                    upstream_tool_choice=upstream_payload.get("tool_choice"),
                    upstream_parallel_tool_calls=upstream_payload.get("parallel_tool_calls"),
                    forced_tool_choice=cfg.force_tool_choice or None,
                )
            elif cfg.debug and body.get("tools"):
                logger.log(
                    "debug",
                    "tool_translation",
                    req_id=req_id,
                    anthropic_tool_choice=body.get("tool_choice"),
                    anthropic_disable_parallel_tool_use=body.get("disable_parallel_tool_use"),
                    upstream_tool_choice=upstream_payload.get("tool_choice"),
                    upstream_parallel_tool_calls=upstream_payload.get("parallel_tool_calls"),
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
                        else (
                            "Use an available tool now when relevant. "
                            "Do not simulate execution or claim lack of access."
                        )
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
                        logger.log(
                            "info",
                            "tools_in_response_retry",
                            req_id=req_id,
                            **openai_message_summary(upstream_json),
                        )
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                upstream_url = getattr(exc, "url", None)
                hint = None
                if exc.code == 404 and isinstance(upstream_url, str) and "/v1/v1/" in upstream_url:
                    hint = "SERPRO_LLM_BASE_URL parece incluir '/v1'; configure sem esse sufixo"
                logger.log(
                    "error" if exc.code >= 500 else "warn",
                    "upstream_http_error",
                    req_id=req_id,
                    status=exc.code,
                    upstream_url=upstream_url,
                    detail_preview=_truncate_log_text(detail),
                    hint=hint,
                )
                return self._write_json_response(
                    exc.code,
                    anthropic_error("api_error", detail),
                    method="POST",
                    phase="upstream_http_error_response",
                    req_id=req_id,
                    path=path,
                )
            except URLError as exc:
                logger.log("error", "upstream_unreachable", req_id=req_id, detail=str(exc))
                return self._write_json_response(
                    502,
                    anthropic_error("api_error", str(exc)),
                    method="POST",
                    phase="upstream_unreachable_response",
                    req_id=req_id,
                    path=path,
                )
            except Exception as exc:  # pylint: disable=broad-exception-caught
                logger.log("error", "upstream_invalid_response", req_id=req_id, detail=str(exc))
                return self._write_json_response(
                    502,
                    anthropic_error("api_error", str(exc)),
                    method="POST",
                    phase="upstream_invalid_response_error",
                    req_id=req_id,
                    path=path,
                )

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
                try:
                    self.send_response(200)
                    _send_common_headers(self, "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                except OSError as exc:
                    if _is_client_disconnect_error(exc):
                        logger.log(
                            "info",
                            "client_disconnected",
                            req_id=req_id,
                            method="POST",
                            path=path,
                            phase="stream_headers",
                            error_type=type(exc).__name__,
                            errno=getattr(exc, "errno", None),
                        )
                        self.close_connection = True
                        return None
                    raise
                for event, payload in anthropic_stream_events_from_response(anthropic_resp):
                    if _write_sse(self, event, payload) is False:
                        logger.log(
                            "info",
                            "client_disconnected",
                            req_id=req_id,
                            method="POST",
                            path=path,
                            phase="stream_write_sse",
                            error_type="BrokenPipeOrConnectionReset",
                        )
                        self.close_connection = True
                        return None
                self.close_connection = True
                return None

            return self._write_json_response(
                200,
                anthropic_resp,
                method="POST",
                phase="write_json_response",
                req_id=req_id,
                path=path,
            )

        def _handle_openai_passthrough(self, body: dict, req_id: str, path: str):
            """Handle OpenAI-native requests with pass-through (no translation, only OAuth token)."""
            if not cfg.upstream_base or not upstream_auth.is_configured():
                missing_cfg_detail = (
                    "missing upstream config (set SERPRO_LLM_BASE_URL and OAuth2 vars "
                    "SERPRO_LLM_AUTH_URL/SERPRO_LLM_CLIENT_ID/SERPRO_LLM_CLIENT_SECRET, "
                    "or static token SERPRO_LLM_ACCESS_TOKEN)"
                )
                return self._write_json_response(
                    500,
                    {"error": {"message": missing_cfg_detail, "type": "server_error"}},
                    method="POST",
                    phase="openai_missing_upstream_config",
                    req_id=req_id,
                    path=path,
                )

            if "model" not in body or "messages" not in body:
                return self._write_json_response(
                    400,
                    {"error": {"message": "model and messages are required", "type": "invalid_request_error"}},
                    method="POST",
                    phase="openai_missing_required_fields",
                    req_id=req_id,
                    path=path,
                )

            logger.log(
                "info",
                "request",
                req_id=req_id,
                path=path,
                api_format="openai",
                model=body.get("model"),
                stream=bool(body.get("stream")),
                message_count=len(body.get("messages", [])),
                has_tools=bool(body.get("tools")),
            )

            try:
                upstream_json = _call_upstream(cfg, upstream_auth, body, logger, req_id)
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                logger.log(
                    "error" if exc.code >= 500 else "warn",
                    "upstream_http_error",
                    req_id=req_id,
                    api_format="openai",
                    status=exc.code,
                    detail_preview=_truncate_log_text(detail),
                )
                try:
                    error_json = json.loads(detail)
                except json.JSONDecodeError:
                    error_json = {"error": {"message": detail, "type": "api_error"}}
                return self._write_json_response(
                    exc.code,
                    error_json,
                    method="POST",
                    phase="openai_upstream_http_error",
                    req_id=req_id,
                    path=path,
                )
            except URLError as exc:
                logger.log("error", "upstream_unreachable", req_id=req_id, api_format="openai", detail=str(exc))
                return self._write_json_response(
                    502,
                    {"error": {"message": str(exc), "type": "api_error"}},
                    method="POST",
                    phase="openai_upstream_unreachable",
                    req_id=req_id,
                    path=path,
                )
            except Exception as exc:  # pylint: disable=broad-exception-caught
                logger.log("error", "upstream_invalid_response", req_id=req_id, api_format="openai", detail=str(exc))
                return self._write_json_response(
                    502,
                    {"error": {"message": str(exc), "type": "api_error"}},
                    method="POST",
                    phase="openai_upstream_invalid_response",
                    req_id=req_id,
                    path=path,
                )

            logger.log(
                "info",
                "response",
                req_id=req_id,
                api_format="openai",
                finish_reason=upstream_json.get("choices", [{}])[0].get("finish_reason"),
                prompt_tokens=upstream_json.get("usage", {}).get("prompt_tokens", 0),
                completion_tokens=upstream_json.get("usage", {}).get("completion_tokens", 0),
            )

            # OpenAI streaming not yet implemented - return non-streamed response
            # TODO: implement SSE streaming for OpenAI format if needed
            return self._write_json_response(
                200,
                upstream_json,
                method="POST",
                phase="openai_response",
                req_id=req_id,
                path=path,
            )

        def log_message(self, format: str, *args):  # pylint: disable=arguments-differ,redefined-builtin
            if cfg.debug:
                super().log_message(format, *args)

    return Handler


def run_server(cfg: ProxyConfig, logger: Logger):
    """Start the threaded HTTP server and serve until interrupted."""
    if cfg.has_upstream_oauth():
        auth_mode = "oauth2_client_credentials"
    elif cfg.has_static_upstream_token():
        auth_mode = "static_bearer"
    else:
        auth_mode = "none"
    print(
        f"proxy listening on http://{cfg.host}:{cfg.port} -> "
        f"{cfg.upstream_base or '<unset>'} (auth={auth_mode})",
        flush=True,
    )
    server = ThreadingHTTPServer((cfg.host, cfg.port), make_handler(cfg, logger))
    server.serve_forever()
