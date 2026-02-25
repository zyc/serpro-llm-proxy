from __future__ import annotations

import pytest

from anthropic_serpro_llm_proxy.translator import (
    TranslationError,
    TranslationOptions,
    anthropic_stream_events_from_response,
    anthropic_to_openai,
    estimate_input_tokens,
    looks_like_tool_hallucination,
    openai_message_summary,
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


def test_anthropic_to_openai_injects_plan_mode_followup_discipline_when_request_user_input_available():
    body = {
        "model": "gpt-oss-120b",
        "system": "# Collaboration Mode: Plan\nUse plan mode semantics.",
        "messages": [{"role": "user", "content": "Faça uma análise."}],
        "tools": [
            {"name": "Read", "description": "Read", "input_schema": {"type": "object", "properties": {}}},
            {
                "name": "request_user_input",
                "description": "Ask user",
                "input_schema": {"type": "object", "properties": {"questions": {"type": "array"}}},
            },
        ],
    }
    payload = anthropic_to_openai(body, TranslationOptions())
    system_messages = [m for m in payload["messages"] if m.get("role") == "system"]
    contents = [str(m.get("content", "")) for m in system_messages]
    assert any("Emit tool calls when needed" in c for c in contents)
    assert any("request_user_input" in c and "plan mode" in c.lower() for c in contents)


def test_anthropic_to_openai_maps_tool_choice_any_to_required():
    body = {
        "model": "gpt-oss-120b",
        "messages": [{"role": "user", "content": "Use alguma ferramenta"}],
        "tools": [
            {
                "name": "Bash",
                "description": "Run command",
                "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}},
            }
        ],
        "tool_choice": {"type": "any"},
    }
    payload = anthropic_to_openai(body, TranslationOptions())
    assert payload["tool_choice"] == "required"


@pytest.mark.parametrize(
    ("tool_choice", "expected"),
    [
        ("any", "required"),
        ("required", "required"),
        ("auto", "auto"),
        ("none", "none"),
        ({"type": "required"}, "required"),
        ({"type": "AUTO"}, "auto"),
        ({"type": "NONE"}, "none"),
    ],
)
def test_anthropic_to_openai_normalizes_tool_choice_variants(tool_choice, expected):
    body = {
        "model": "gpt-oss-120b",
        "messages": [{"role": "user", "content": "Use ferramenta se preciso"}],
        "tools": [
            {
                "name": "Read",
                "description": "Read",
                "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
            }
        ],
        "tool_choice": tool_choice,
    }
    payload = anthropic_to_openai(body, TranslationOptions())
    assert payload["tool_choice"] == expected


def test_anthropic_to_openai_maps_disable_parallel_tool_use_to_parallel_tool_calls():
    body = {
        "model": "gpt-oss-120b",
        "messages": [{"role": "user", "content": "Use ferramentas em sequência"}],
        "disable_parallel_tool_use": True,
        "tools": [
            {
                "name": "Bash",
                "description": "Run command",
                "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}},
            }
        ],
    }
    payload = anthropic_to_openai(body, TranslationOptions())
    assert payload["parallel_tool_calls"] is False


def test_estimate_input_tokens_model_aware_varies_by_model_family():
    messages = [
        {
            "role": "user",
            "content": "Texto relativamente longo para comparar estimativas de token entre modelos.",
        }
    ]
    gpt_oss = estimate_input_tokens(messages, None, model="gpt-oss-120b", tokenizer_mode="model-aware")
    mistral = estimate_input_tokens(messages, None, model="mistral-small-3.2-24b-instruct", tokenizer_mode="model-aware")
    assert gpt_oss > 0
    assert mistral > 0
    assert gpt_oss != mistral


def test_estimate_input_tokens_heuristic_mode_ignores_model_family():
    messages = [{"role": "user", "content": "Mesmo texto para ambas estimativas."}]
    a = estimate_input_tokens(messages, None, model="gpt-oss-120b", tokenizer_mode="heuristic")
    b = estimate_input_tokens(messages, None, model="mistral-small-3.2-24b-instruct", tokenizer_mode="heuristic")
    assert a == b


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


def test_openai_to_anthropic_maps_multiple_tool_calls_in_order():
    openai_resp = {
        "id": "chatcmpl_multi_tools",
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
                            "function": {"name": "Read", "arguments": "{\"path\":\"README.md\"}"},
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {"name": "Bash", "arguments": "{\"cmd\":\"pwd\"}"},
                        },
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 8},
    }
    anthropic_resp = openai_to_anthropic(openai_resp, "gpt-oss-120b")
    tool_blocks = [b for b in anthropic_resp["content"] if b["type"] == "tool_use"]
    assert [b["name"] for b in tool_blocks] == ["Read", "Bash"]
    assert tool_blocks[0]["input"] == {"path": "README.md"}
    assert tool_blocks[1]["input"] == {"cmd": "pwd"}


def test_openai_message_summary_includes_tool_call_names():
    openai_resp = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"type": "function", "function": {"name": "Read", "arguments": "{}"}},
                        {"type": "function", "function": {"name": "Bash", "arguments": "{}"}},
                    ],
                },
            }
        ]
    }
    summary = openai_message_summary(openai_resp)
    assert summary["tool_calls"] == 2
    assert summary["tool_call_names"] == ["Read", "Bash"]


def test_openai_to_anthropic_does_not_expose_reasoning_content():
    openai_resp = {
        "id": "chatcmpl_reasoning",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "We need to follow plan mode and ask a question.",
                },
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    anthropic_resp = openai_to_anthropic(openai_resp, "gpt-oss-120b")
    assert anthropic_resp["content"] == [{"type": "text", "text": ""}]


def test_looks_like_tool_hallucination_detects_pseudo_tool_json_patterns():
    text = (
        "We need to follow plan mode and use AskUserQuestion.\n"
        '{"questions":[{"header":"Exploration permission","multiSelect":false}]}'
    )
    assert looks_like_tool_hallucination(text) is True


def test_anthropic_to_openai_does_not_inject_plan_mode_followup_discipline_in_default_mode():
    body = {
        "model": "gpt-oss-120b",
        "system": "# Collaboration Mode: Default",
        "messages": [{"role": "user", "content": "Faça uma análise."}],
        "tools": [
            {
                "name": "request_user_input",
                "description": "Ask user",
                "input_schema": {"type": "object", "properties": {"questions": {"type": "array"}}},
            }
        ],
    }
    payload = anthropic_to_openai(body, TranslationOptions())
    system_messages = [m for m in payload["messages"] if m.get("role") == "system"]
    plan_mode_msgs = [m for m in system_messages if "keyboard-select question" in str(m.get("content", ""))]
    assert plan_mode_msgs == []


def test_anthropic_to_openai_injects_request_user_input_tool_call_reminder():
    body = {
        "model": "gpt-oss-120b",
        "system": "# Collaboration Mode: Default",
        "messages": [{"role": "user", "content": "Pergunte minha preferência"}],
        "tools": [
            {
                "name": "request_user_input",
                "description": "Ask user",
                "input_schema": {"type": "object", "properties": {"questions": {"type": "array"}}},
            }
        ],
    }
    payload = anthropic_to_openai(body, TranslationOptions())
    system_messages = [m for m in payload["messages"] if m.get("role") == "system"]
    contents = [str(m.get("content", "")) for m in system_messages]
    assert any("emit a real tool call" in c.lower() and "request_user_input" in c for c in contents)


def test_anthropic_to_openai_does_not_misdetect_plan_mode_from_documentation_text():
    body = {
        "model": "gpt-oss-120b",
        "system": (
            "<collaboration_mode># Collaboration Mode: Default\n\n"
            "Your active mode changes only when new developer instructions with a different "
            "<collaboration_mode>...</collaboration_mode> change it; user requests do not.\n"
            "Known mode names are Default and Plan.\n\n"
            "## request_user_input availability\n"
            "The request_user_input tool is unavailable in Default mode. If you call it while in "
            "Default mode, it will return an error.\n"
            "</collaboration_mode>"
        ),
        "messages": [{"role": "user", "content": "Faça uma análise."}],
        "tools": [
            {
                "name": "request_user_input",
                "description": "Ask user",
                "input_schema": {"type": "object", "properties": {"questions": {"type": "array"}}},
            }
        ],
    }
    payload = anthropic_to_openai(body, TranslationOptions())
    system_messages = [m for m in payload["messages"] if m.get("role") == "system"]
    plan_mode_msgs = [m for m in system_messages if "keyboard-select question" in str(m.get("content", ""))]
    assert plan_mode_msgs == []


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
