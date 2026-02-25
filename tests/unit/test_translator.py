from __future__ import annotations

import pytest

from anthropic_serpro_llm_proxy.translator import (
    TranslationOptions,
    TranslationError,
    anthropic_stream_events_from_response,
    anthropic_to_openai,
    openai_to_anthropic,
    request_has_permission_denied_tool_result,
)


def test_anthropic_to_openai_maps_tools_and_tool_result():
    body = {
        "model": "mistral-small-3.2-24b-instruct",
        "messages": [
            {"role": "user", "content": "use a tool"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "echo_tool", "input": {"text": "ping"}}
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "pong"},
                    {"type": "text", "text": "continue"},
                ],
            },
        ],
        "tools": [
            {
                "name": "echo_tool",
                "description": "Echo",
                "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}},
            }
        ],
        "tool_choice": {"type": "tool", "name": "echo_tool"},
    }

    payload = anthropic_to_openai(body, TranslationOptions())
    assert payload["tools"][0]["function"]["name"] == "echo_tool"
    assert payload["tool_choice"]["function"]["name"] == "echo_tool"
    assert any(m.get("role") == "tool" and m.get("tool_call_id") == "toolu_1" for m in payload["messages"])


def test_openai_to_anthropic_and_stream_events_include_tool_use():
    openai_resp = {
        "id": "chatcmpl_123",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "echo_tool", "arguments": "{\"text\":\"ping\"}"},
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    anthropic_resp = openai_to_anthropic(openai_resp, "gpt-oss-120b")
    assert anthropic_resp["stop_reason"] == "tool_use"
    assert anthropic_resp["content"][0]["type"] == "tool_use"
    assert anthropic_resp["content"][0]["input"] == {"text": "ping"}

    events = list(anthropic_stream_events_from_response(anthropic_resp))
    names = [name for name, _ in events]
    assert "message_start" in names
    assert "content_block_start" in names
    assert "content_block_delta" in names
    assert "message_stop" in names


def test_anthropic_to_openai_maps_image_blocks():
    body = {
        "model": "mistral-small-3.2-24b-instruct",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "analise"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "ZmFrZQ==",
                        },
                    },
                    {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
                ],
            }
        ],
    }
    payload = anthropic_to_openai(body, TranslationOptions())
    parts = payload["messages"][0]["content"]
    image_parts = [p for p in parts if p["type"] == "image_url"]
    assert len(image_parts) == 2
    assert image_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert image_parts[1]["image_url"]["url"] == "https://example.com/a.png"


def test_tool_result_is_error_is_preserved_and_permission_detected():
    body = {
        "model": "gpt-oss-120b",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_1",
                        "is_error": True,
                        "content": "SandboxDenied: permission denied to run command",
                    }
                ],
            }
        ],
    }
    payload = anthropic_to_openai(body, TranslationOptions())
    tool_msg = payload["messages"][0]
    assert tool_msg["role"] == "tool"
    assert tool_msg["content"].startswith("[tool_error]\n")
    assert "permission denied" in tool_msg["content"].lower()
    assert request_has_permission_denied_tool_result(body["messages"]) is True


def test_document_pdf_block_returns_explicit_translation_error():
    body = {
        "model": "mistral-small-3.2-24b-instruct",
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
    }
    with pytest.raises(TranslationError):
        anthropic_to_openai(body, TranslationOptions())
