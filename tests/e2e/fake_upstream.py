"""Fake SERPRO/OpenAI upstream used by proxy end-to-end tests."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlsplit

# pylint: disable=missing-class-docstring,missing-function-docstring
# pylint: disable=too-many-instance-attributes,invalid-name,inconsistent-return-statements
# pylint: disable=too-many-locals,too-many-return-statements,too-many-branches,too-many-statements


@dataclass
class FakeUpstreamState:
    token_expires_in: int = 3600
    token_response_delay_secs: float = 0.0
    token_requests: int = 0
    models_requests: int = 0
    chat_requests: int = 0
    force_chat_401_once: bool = False
    permission_retry_mode: bool = False
    tool_hallucination_retry_mode: bool = False
    multi_tool_calls_mode: bool = False
    _forced_401_done: bool = False
    current_token: str = ""
    last_chat_payload: dict | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def issue_token(self) -> str:
        with self.lock:
            self.token_requests += 1
            self.current_token = f"fake-token-{self.token_requests}"
            return self.current_token

    def should_force_401(self) -> bool:
        with self.lock:
            if self.force_chat_401_once and not self._forced_401_done:
                self._forced_401_done = True
                return True
            return False

    def record_models(self):
        with self.lock:
            self.models_requests += 1

    def record_chat(self):
        with self.lock:
            self.chat_requests += 1

    def set_last_chat_payload(self, payload: dict):
        with self.lock:
            self.last_chat_payload = payload


def make_fake_upstream_handler(state: FakeUpstreamState):
    class Handler(BaseHTTPRequestHandler):
        server_version = "FakeSERPRO/0.1"

        def _write_json(self, status: int, payload: dict):
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            return json.loads(raw.decode("utf-8"))

        def _bearer_or_empty(self) -> str:
            auth = self.headers.get("Authorization", "")
            if auth.lower().startswith("bearer "):
                return auth[7:].strip()
            return ""

        def _require_valid_bearer(self) -> bool:
            if self._bearer_or_empty() != state.current_token:
                self._write_json(401, {"error": "invalid_token"})
                return False
            return True

        def do_GET(self):
            path = urlsplit(self.path).path.rstrip("/") or "/"
            if path == "/gateway/v1/models":
                if not self._require_valid_bearer():
                    return
                state.record_models()
                return self._write_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {"id": "gpt-oss-120b", "object": "model"},
                            {"id": "mistral-small-3.2-24b-instruct", "object": "model"},
                        ],
                    },
                )
            self._write_json(404, {"error": "not_found"})

        def do_POST(self):
            path = urlsplit(self.path).path.rstrip("/") or "/"
            if path == "/oauth2/token":
                length = int(self.headers.get("Content-Length", "0"))
                form = parse_qs((self.rfile.read(length) if length else b"").decode("utf-8"))
                if (form.get("grant_type") or [""])[0] != "client_credentials":
                    return self._write_json(400, {"error": "unsupported_grant_type"})
                if state.token_response_delay_secs > 0:
                    time.sleep(state.token_response_delay_secs)
                token = state.issue_token()
                return self._write_json(
                    200,
                    {
                        "access_token": token,
                        "token_type": "Bearer",
                        "expires_in": state.token_expires_in,
                    },
                )

            if path == "/gateway/v1/chat/completions":
                if not self._require_valid_bearer():
                    return
                if state.should_force_401():
                    return self._write_json(401, {"error": "expired_token"})

                state.record_chat()
                payload = self._read_json()
                state.set_last_chat_payload(payload)
                messages = payload.get("messages") or []
                has_tools = bool(payload.get("tools"))
                has_tool_result = any(
                    m.get("role") == "tool" for m in messages if isinstance(m, dict)
                )
                tool_contents = [
                    str(m.get("content", ""))
                    for m in messages
                    if isinstance(m, dict) and m.get("role") == "tool"
                ]
                has_permission_tool_error = any(
                    "[tool_error]" in c and ("permission" in c.lower() or "sandbox" in c.lower()) for c in tool_contents
                )
                model = payload.get("model", "test-model")

                if state.permission_retry_mode and has_tools and has_tool_result and has_permission_tool_error:
                    if payload.get("tool_choice") == "required":
                        tool_calls = [
                            {
                                "id": "call_retry_after_permission",
                                "type": "function",
                                "function": {
                                    "name": "read",
                                    "arguments": json.dumps({"path": "README.md"}),
                                },
                            }
                        ]
                        return self._write_json(
                            200,
                            {
                                "id": "chatcmpl_permission_retry",
                                "choices": [
                                    {
                                        "finish_reason": "tool_calls",
                                        "message": {
                                            "role": "assistant",
                                            "content": "",
                                            "tool_calls": tool_calls,
                                        },
                                    }
                                ],
                                "usage": {"prompt_tokens": 120, "completion_tokens": 12},
                                "model": model,
                            },
                        )
                    return self._write_json(
                        200,
                        {
                            "id": "chatcmpl_permission_apology",
                            "choices": [
                                {
                                    "finish_reason": "stop",
                                    "message": {
                                        "role": "assistant",
                                        "content": (
                                            "Desculpe, houve permission denied e não posso continuar."
                                        ),
                                    },
                                }
                            ],
                            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                            "model": model,
                        },
                    )

                if has_tools and not has_tool_result:
                    if state.tool_hallucination_retry_mode:
                        if payload.get("tool_choice") == "required":
                            return self._write_json(
                                200,
                                {
                                    "id": "chatcmpl_tool_retry",
                                    "choices": [
                                        {
                                            "finish_reason": "tool_calls",
                                            "message": {
                                                "role": "assistant",
                                                "content": "",
                                                "tool_calls": [
                                                    {
                                                        "id": "call_retry_after_hallucination",
                                                        "type": "function",
                                                        "function": {
                                                            "name": "read",
                                                            "arguments": json.dumps(
                                                                {"path": "README.md"}
                                                            ),
                                                        },
                                                    }
                                                ],
                                            },
                                        }
                                    ],
                                    "usage": {"prompt_tokens": 120, "completion_tokens": 12},
                                    "model": model,
                                },
                            )
                        return self._write_json(
                            200,
                            {
                                "id": "chatcmpl_tool_hallucination",
                                "choices": [
                                    {
                                        "finish_reason": "stop",
                                        "message": {
                                            "role": "assistant",
                                            "content": (
                                                "We need to follow plan mode and call AskUserQuestion.\n"
                                                '{"questions":[{"header":"Exploration permission",'
                                                '"multiSelect":false}]}'
                                            ),
                                        },
                                    }
                                ],
                                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                                "model": model,
                            },
                        )
                    if state.multi_tool_calls_mode:
                        tools = payload.get("tools") or []
                        names = []
                        for t in tools[:2]:
                            fn = (t.get("function") or {}) if isinstance(t, dict) else {}
                            if fn.get("name"):
                                names.append(fn["name"])
                        if not names:
                            names = ["echo_tool", "echo_tool_2"]
                        if len(names) == 1:
                            names.append(names[0])
                        tool_calls = [
                            {
                                "id": "call_fake_multi_1",
                                "type": "function",
                                "function": {"name": names[0], "arguments": json.dumps({"path": "README.md"})},
                            },
                            {
                                "id": "call_fake_multi_2",
                                "type": "function",
                                "function": {"name": names[1], "arguments": json.dumps({"cmd": "pwd"})},
                            },
                        ]
                        return self._write_json(
                            200,
                            {
                                "id": "chatcmpl_fake_multi_tools",
                                "choices": [
                                    {
                                        "finish_reason": "tool_calls",
                                        "message": {
                                            "role": "assistant",
                                            "content": "",
                                            "tool_calls": tool_calls,
                                        },
                                    }
                                ],
                                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                                "model": model,
                            },
                        )
                    tool = ((payload.get("tools") or [{}])[0].get("function") or {})
                    fn_name = tool.get("name", "echo_tool")
                    arg_key = "text"
                    props = (tool.get("parameters") or {}).get("properties") or {}
                    if "path" in props:
                        arg_key = "path"
                    tool_calls = [
                        {
                            "id": "call_fake_1",
                            "type": "function",
                            "function": {
                                "name": fn_name,
                                "arguments": json.dumps({arg_key: "ping"}),
                            },
                        }
                    ]
                    return self._write_json(
                        200,
                        {
                            "id": "chatcmpl_fake_tools",
                            "choices": [
                                {
                                    "finish_reason": "tool_calls",
                                    "message": {
                                        "role": "assistant",
                                        "content": "",
                                        "tool_calls": tool_calls,
                                    },
                                }
                            ],
                            "usage": {"prompt_tokens": 100, "completion_tokens": 10},
                            "model": model,
                        },
                    )

                if has_tool_result:
                    tool_msg = next(
                        (m for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "tool"),
                        {},
                    )
                    text = f"tool_result:{tool_msg.get('content', '')}"
                else:
                    text = "OK"
                return self._write_json(
                    200,
                    {
                        "id": "chatcmpl_fake_ok",
                        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 5},
                        "model": model,
                    },
                )

            self._write_json(404, {"error": "not_found"})

        def log_message(self, format, *args):  # pragma: no cover  # pylint: disable=unused-argument,redefined-builtin
            return

    return Handler
