"""End-to-end tests against a fake upstream server for proxy behavior validation."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import ThreadingHTTPServer

import pytest

from serpro_llm_proxy.config import ProxyConfig
from serpro_llm_proxy.logging_utils import Logger
from serpro_llm_proxy.server import make_handler
from tests.conftest import find_free_port, http_json, http_text, running_http_server

from .fake_upstream import FakeUpstreamState, make_fake_upstream_handler

# pylint: disable=missing-function-docstring


def _proxy_cfg(
    *,
    upstream_base: str,
    auth_url: str,
    oauth_refresh_skew_secs: int = 0,
    retry_tool_hallucination: bool = False,
) -> ProxyConfig:
    return ProxyConfig(
        upstream_base=upstream_base,
        upstream_key="",
        upstream_auth_url=auth_url,
        upstream_client_id="cid",
        upstream_client_secret="secret",
        upstream_oauth_refresh_skew_secs=oauth_refresh_skew_secs,
        host="127.0.0.1",
        port=find_free_port(),
        debug=False,
        local_api_key=None,
        log_json=False,
        upstream_timeout_secs=5,
        tokenizer_mode="heuristic",
        trace_tools=False,
        force_tool_choice="",
        retry_tool_hallucination=retry_tool_hallucination,
        inject_tool_discipline=True,
    )


@contextmanager
def _running_proxy_against_fake(
    state: FakeUpstreamState,
    *,
    oauth_refresh_skew_secs: int = 0,
    retry_tool_hallucination: bool = False,
    upstream_base_suffix: str = "/gateway",
):
    fake_port = find_free_port()
    fake_server = ThreadingHTTPServer(("127.0.0.1", fake_port), make_fake_upstream_handler(state))
    with running_http_server(fake_server):
        cfg = _proxy_cfg(
            upstream_base=f"http://127.0.0.1:{fake_port}{upstream_base_suffix}",
            auth_url=f"http://127.0.0.1:{fake_port}/oauth2/token",
            oauth_refresh_skew_secs=oauth_refresh_skew_secs,
            retry_tool_hallucination=retry_tool_hallucination,
        )
        proxy_server = ThreadingHTTPServer(
            (cfg.host, cfg.port),
            make_handler(cfg, Logger(debug_enabled=False, json_output=False)),
        )
        with running_http_server(proxy_server):
            yield state, f"http://{cfg.host}:{cfg.port}"


@pytest.mark.e2e
def test_health_and_models_via_oauth():
    state = FakeUpstreamState()
    with _running_proxy_against_fake(state) as (fake, proxy_url):
        status, health = http_json("GET", f"{proxy_url}/health")
        assert status == 200
        assert health["upstream_auth_mode"] == "oauth2_client_credentials"

        status, models = http_json("GET", f"{proxy_url}/v1/models")
        assert status == 200
        ids = [m["id"] for m in models["data"]]
        assert "gpt-oss-120b" in ids
        assert fake.token_requests == 1
        assert fake.models_requests == 1


@pytest.mark.e2e
def test_accepts_upstream_base_url_with_v1_suffix_without_generating_double_v1_paths():
    state = FakeUpstreamState()
    with _running_proxy_against_fake(state, upstream_base_suffix="/gateway/v1") as (fake, proxy_url):
        status, body = http_json(
            "POST",
            f"{proxy_url}/v1/messages",
            payload={
                "model": "gpt-oss-120b",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "Responda apenas OK"}],
            },
            headers={"anthropic-version": "2023-06-01"},
        )
        assert status == 200
        assert body["content"][0]["text"] == "OK"
        assert fake.chat_requests == 1


@pytest.mark.e2e
def test_refreshes_oauth_token_after_expiry():
    state = FakeUpstreamState(token_expires_in=1)
    with _running_proxy_against_fake(state, oauth_refresh_skew_secs=0) as (fake, proxy_url):
        payload = {
            "model": "gpt-oss-120b",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "Responda apenas OK"}],
        }
        headers = {"anthropic-version": "2023-06-01"}

        assert http_json("POST", f"{proxy_url}/v1/messages", payload=payload, headers=headers)[0] == 200
        first_count = fake.token_requests
        time.sleep(1.2)
        assert http_json("POST", f"{proxy_url}/v1/messages", payload=payload, headers=headers)[0] == 200
        assert fake.token_requests >= first_count + 1


@pytest.mark.e2e
def test_retries_once_on_upstream_401_by_refreshing_token():
    state = FakeUpstreamState(force_chat_401_once=True, token_expires_in=3600)
    with _running_proxy_against_fake(state, oauth_refresh_skew_secs=0) as (fake, proxy_url):
        status, body = http_json(
            "POST",
            f"{proxy_url}/v1/messages",
            payload={
                "model": "gpt-oss-120b",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "Responda apenas OK"}],
            },
            headers={"anthropic-version": "2023-06-01"},
        )
        assert status == 200
        assert body["content"][0]["text"] == "OK"
        assert fake.token_requests >= 2
        assert fake.chat_requests >= 1


@pytest.mark.e2e
def test_tool_call_roundtrip_and_stream_sse():
    state = FakeUpstreamState()
    with _running_proxy_against_fake(state) as (_, proxy_url):
        headers = {"anthropic-version": "2023-06-01"}
        request_body = {
            "model": "mistral-small-3.2-24b-instruct",
            "max_tokens": 64,
            "stream": True,
            "messages": [{"role": "user", "content": "Use a tool"}],
            "tools": [
                {
                    "name": "echo_tool",
                    "description": "Echo",
                    "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}},
                }
            ],
            "tool_choice": {"type": "tool", "name": "echo_tool"},
        }
        status, text = http_text("POST", f"{proxy_url}/v1/messages", payload=request_body, headers=headers)
        assert status == 200
        assert "event: content_block_start" in text
        assert '"type": "tool_use"' in text
        assert '"type": "input_json_delta"' in text

        status, first = http_json(
            "POST",
            f"{proxy_url}/v1/messages",
            payload={**request_body, "stream": False},
            headers=headers,
        )
        assert status == 200
        tool_block = next(b for b in first["content"] if b["type"] == "tool_use")

        status, second = http_json(
            "POST",
            f"{proxy_url}/v1/messages",
            payload={
                "model": request_body["model"],
                "max_tokens": 64,
                "messages": [
                    {"role": "user", "content": "Use a tool"},
                    {"role": "assistant", "content": [tool_block]},
                    {
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": tool_block["id"], "content": "pong"}],
                    },
                ],
            },
            headers=headers,
        )
        assert status == 200
        text_blocks = [b for b in second["content"] if b["type"] == "text"]
        assert any("tool_result:pong" in b["text"] for b in text_blocks)


@pytest.mark.e2e
def test_translates_tool_choice_any_and_disable_parallel_tool_use_for_upstream():
    state = FakeUpstreamState()
    with _running_proxy_against_fake(state) as (fake, proxy_url):
        status, body = http_json(
            "POST",
            f"{proxy_url}/v1/messages",
            payload={
                "model": "gpt-oss-120b",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "Use alguma ferramenta obrigatoriamente."}],
                "tools": [
                    {
                        "name": "Bash",
                        "description": "Run command",
                        "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                    }
                ],
                "tool_choice": {"type": "any"},
                "disable_parallel_tool_use": True,
            },
            headers={"anthropic-version": "2023-06-01"},
        )
        assert status == 200
        assert body["stop_reason"] == "tool_use"
        assert fake.last_chat_payload is not None
        assert fake.last_chat_payload.get("tool_choice") == "required"
        assert fake.last_chat_payload.get("parallel_tool_calls") is False


@pytest.mark.e2e
def test_multiple_tool_calls_roundtrip_supports_subagent_style_flow():
    state = FakeUpstreamState(multi_tool_calls_mode=True)
    with _running_proxy_against_fake(state) as (_, proxy_url):
        headers = {"anthropic-version": "2023-06-01"}
        status, body = http_json(
            "POST",
            f"{proxy_url}/v1/messages",
            payload={
                "model": "gpt-oss-120b",
                "max_tokens": 128,
                "messages": [
                    {
                        "role": "user",
                        "content": "Use múltiplas ferramentas em paralelo se fizer sentido.",
                    }
                ],
                "tools": [
                    {
                        "name": "Read",
                        "description": "Read file",
                        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
                    },
                    {
                        "name": "Bash",
                        "description": "Run command",
                        "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                    },
                ],
            },
            headers=headers,
        )
        assert status == 200
        tool_blocks = [b for b in body["content"] if isinstance(b, dict) and b.get("type") == "tool_use"]
        assert len(tool_blocks) == 2
        assert [b["name"] for b in tool_blocks] == ["Read", "Bash"]
        assert body["stop_reason"] == "tool_use"


@pytest.mark.e2e
def test_multimodal_image_request_is_translated_to_openai_image_url_parts():
    state = FakeUpstreamState()
    with _running_proxy_against_fake(state) as (fake, proxy_url):
        status, body = http_json(
            "POST",
            f"{proxy_url}/v1/messages",
            payload={
                "model": "mistral-small-3.2-24b-instruct",
                "max_tokens": 64,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "analise"},
                            {
                                "type": "image",
                                "source": {"type": "base64", "media_type": "image/png", "data": "ZmFrZQ=="},
                            },
                            {"type": "image", "source": {"type": "url", "url": "https://example.com/img.png"}},
                        ],
                    }
                ],
            },
            headers={"anthropic-version": "2023-06-01"},
        )
        assert status == 200
        assert body["role"] == "assistant"
        assert fake.last_chat_payload is not None
        user_msg = next(m for m in fake.last_chat_payload["messages"] if m["role"] == "user")
        parts = user_msg["content"]
        assert any(
            p.get("type") == "image_url" and p["image_url"]["url"].startswith("data:image/png;base64,")
            for p in parts
        )
        assert any(
            p.get("type") == "image_url" and p["image_url"]["url"] == "https://example.com/img.png"
            for p in parts
        )


@pytest.mark.e2e
def test_document_pdf_block_returns_400_instead_of_silent_drop():
    state = FakeUpstreamState()
    with _running_proxy_against_fake(state) as (_, proxy_url):
        status, body = http_json(
            "POST",
            f"{proxy_url}/v1/messages",
            payload={
                "model": "mistral-small-3.2-24b-instruct",
                "max_tokens": 64,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "document",
                                "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0x"},
                            }
                        ],
                    }
                ],
            },
            headers={"anthropic-version": "2023-06-01"},
        )
        assert status == 400
        assert body["error"]["type"] == "invalid_request_error"
        assert "document" in body["error"]["message"].lower()


@pytest.mark.e2e
def test_longer_multi_turn_tool_sequence_preserves_tool_errors():
    state = FakeUpstreamState()
    with _running_proxy_against_fake(state) as (fake, proxy_url):
        headers = {"anthropic-version": "2023-06-01"}
        status, _ = http_json(
            "POST",
            f"{proxy_url}/v1/messages",
            payload={
                "model": "gpt-oss-120b",
                "max_tokens": 128,
                "messages": [
                    {"role": "user", "content": "Execute uma sequência de passos usando ferramentas."},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": "t1", "name": "bash", "input": {"cmd": "ls -la"}},
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "t1",
                                "is_error": True,
                                "content": "SandboxDenied: permission denied to run ls",
                            }
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": "t2", "name": "read", "input": {"path": "README.md"}},
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": "t2", "content": "conteudo lido"},
                            {"type": "text", "text": "continue"},
                        ],
                    },
                ],
                "tools": [
                    {
                        "name": "bash",
                        "description": "Exec",
                        "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                    },
                    {
                        "name": "read",
                        "description": "Read",
                        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
                    },
                ],
            },
            headers=headers,
        )
        assert status == 200
        assert fake.last_chat_payload is not None
        tool_msgs = [m for m in fake.last_chat_payload["messages"] if m.get("role") == "tool"]
        assert any(str(m.get("content", "")).startswith("[tool_error]\n") for m in tool_msgs)


@pytest.mark.e2e
def test_permission_denied_tool_result_can_trigger_retry_with_required_tool_choice():
    state = FakeUpstreamState(permission_retry_mode=True)
    with _running_proxy_against_fake(state, retry_tool_hallucination=True) as (_, proxy_url):
        status, body = http_json(
            "POST",
            f"{proxy_url}/v1/messages",
            payload={
                "model": "gpt-oss-120b",
                "max_tokens": 128,
                "messages": [
                    {"role": "user", "content": "Liste arquivos e se falhar tente outra abordagem."},
                    {
                        "role": "assistant",
                        "content": [{"type": "tool_use", "id": "t1", "name": "bash", "input": {"cmd": "ls -la"}}],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "t1",
                                "is_error": True,
                                "content": "SandboxDenied: permission denied to run ls -la",
                            }
                        ],
                    },
                ],
                "tools": [
                    {
                        "name": "bash",
                        "description": "Exec",
                        "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                    },
                    {
                        "name": "read",
                        "description": "Read",
                        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
                    },
                ],
            },
            headers={"anthropic-version": "2023-06-01"},
        )
        assert status == 200
        assert any(b.get("type") == "tool_use" for b in body["content"])


@pytest.mark.e2e
def test_tool_hallucination_pseudo_json_can_trigger_retry_with_required_tool_choice():
    state = FakeUpstreamState(tool_hallucination_retry_mode=True)
    with _running_proxy_against_fake(state, retry_tool_hallucination=True) as (_, proxy_url):
        status, body = http_json(
            "POST",
            f"{proxy_url}/v1/messages",
            payload={
                "model": "gpt-oss-120b",
                "max_tokens": 128,
                "messages": [
                    {
                        "role": "user",
                        "content": "Peça confirmação ao usuário usando a tool apropriada.",
                    }
                ],
                "tools": [
                    {
                        "name": "read",
                        "description": "Read",
                        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
                    },
                    {
                        "name": "request_user_input",
                        "description": "Ask user",
                        "input_schema": {"type": "object", "properties": {"questions": {"type": "array"}}},
                    },
                ],
            },
            headers={"anthropic-version": "2023-06-01"},
        )
        assert status == 200
        assert any(b.get("type") == "tool_use" for b in body["content"])
        assert not any(
            b.get("type") == "text" and "askuserquestion" in b.get("text", "").lower()
            for b in body["content"]
            if isinstance(b, dict)
        )


@pytest.mark.e2e
def test_concurrent_requests_share_single_oauth_refresh_per_burst():
    state = FakeUpstreamState(token_expires_in=1, token_response_delay_secs=0.2)
    with _running_proxy_against_fake(state, oauth_refresh_skew_secs=0) as (fake, proxy_url):
        headers = {"anthropic-version": "2023-06-01"}
        payload = {
            "model": "gpt-oss-120b",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "Responda apenas OK"}],
        }

        def call_once():
            status, body = http_json("POST", f"{proxy_url}/v1/messages", payload=payload, headers=headers, timeout=10)
            assert status == 200
            assert body["role"] == "assistant"
            return body

        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(lambda _: call_once(), range(8)))
        assert fake.token_requests == 1

        time.sleep(1.2)  # force token expiry
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(lambda _: call_once(), range(8)))
        assert fake.token_requests == 2


@pytest.mark.e2e
def test_openai_native_endpoint_passthrough_with_oauth_token():
    """OpenAI /v1/chat/completions requests pass through without translation, using OAuth token."""
    state = FakeUpstreamState()
    with _running_proxy_against_fake(state) as (fake, proxy_url):
        # Send OpenAI-format request directly
        status, body = http_json(
            "POST",
            f"{proxy_url}/v1/chat/completions",
            payload={
                "model": "gpt-oss-120b",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "Say OK"}],
            },
        )
        assert status == 200
        # Response should be in OpenAI format (not translated to Anthropic)
        assert "choices" in body
        assert body["choices"][0]["message"]["content"] == "OK"
        assert body["choices"][0]["finish_reason"] == "stop"
        # OAuth token should have been used
        assert fake.token_requests >= 1
        assert fake.chat_requests == 1


@pytest.mark.e2e
def test_openai_native_endpoint_with_tools_passthrough():
    """OpenAI /v1/chat/completions with tools passes through without modification."""
    state = FakeUpstreamState()
    with _running_proxy_against_fake(state) as (fake, proxy_url):
        status, body = http_json(
            "POST",
            f"{proxy_url}/v1/chat/completions",
            payload={
                "model": "gpt-oss-120b",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "Use a tool"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "echo_tool",
                            "description": "Echo",
                            "parameters": {"type": "object", "properties": {"text": {"type": "string"}}},
                        },
                    }
                ],
                "tool_choice": {"type": "function", "function": {"name": "echo_tool"}},
            },
        )
        assert status == 200
        assert "choices" in body
        # Tool call should be in OpenAI format
        tool_calls = body["choices"][0]["message"].get("tool_calls", [])
        assert len(tool_calls) >= 1
        assert tool_calls[0]["function"]["name"] == "echo_tool"
        # Payload should have been passed through unchanged (no Anthropic→OpenAI translation)
        assert fake.last_chat_payload is not None
        assert fake.last_chat_payload.get("tool_choice") == {"type": "function", "function": {"name": "echo_tool"}}


@pytest.mark.e2e
def test_openai_native_endpoint_returns_errors_in_openai_format():
    """OpenAI /v1/chat/completions errors should be in OpenAI format."""
    state = FakeUpstreamState()
    with _running_proxy_against_fake(state) as (_, proxy_url):
        # Missing required fields
        status, body = http_json(
            "POST",
            f"{proxy_url}/v1/chat/completions",
            payload={"model": "gpt-oss-120b"},  # missing messages
        )
        assert status == 400
        assert "error" in body
        assert body["error"]["type"] == "invalid_request_error"
        assert "messages" in body["error"]["message"]
