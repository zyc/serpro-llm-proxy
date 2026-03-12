"""Translation helpers between Anthropic-compatible and OpenAI-compatible payloads."""

from __future__ import annotations

import json
import math
import re
import uuid
from dataclasses import dataclass


@dataclass
class TranslationOptions:
    """Options that alter request translation behavior."""

    inject_tool_discipline: bool = True
    force_tool_choice: str = ""


class TranslationError(ValueError):
    """Raised when a request/response payload cannot be translated safely."""


def anthropic_error(err_type: str, message: str) -> dict:
    """Return an Anthropic-compatible error payload."""
    return {"type": "error", "error": {"type": err_type, "message": message}}


def _normalized_tokenizer_mode(tokenizer_mode: str | None) -> str:
    mode = (tokenizer_mode or "model-aware").strip().lower().replace("_", "-")
    if mode in ("model-aware", "heuristic"):
        return mode
    return "model-aware"


def _text_chars_per_token(model: str | None, tokenizer_mode: str) -> float:
    if _normalized_tokenizer_mode(tokenizer_mode) == "heuristic":
        return 4.0

    name = (model or "").strip().lower()
    if not name:
        return 4.0
    if "mistral" in name or "mixtral" in name:
        # SentencePiece-based families tend to tokenize Portuguese a bit denser.
        return 3.6
    if "gpt-oss" in name or "llama" in name:
        return 3.8
    if name.startswith("gpt-") or name.startswith("o"):
        return 4.0
    return 4.0


def estimate_input_tokens(
    messages: list,
    system,
    *,
    model: str | None = None,
    tokenizer_mode: str = "model-aware",
) -> int:
    """Estimate token usage for `count_tokens` compatibility (heuristic/model-aware heuristic)."""
    chars_per_token = _text_chars_per_token(model, tokenizer_mode)

    def est_text(text: str) -> int:
        return max(1, int(math.ceil(len(text) / chars_per_token))) if text else 0

    def est_block(block: dict) -> int:  # pylint: disable=too-many-return-statements
        btype = block.get("type")
        if btype == "text":
            return est_text(block.get("text", ""))
        if btype == "image":
            src = block.get("source") or {}
            if src.get("type") == "base64":
                size = len(src.get("data", ""))
                return max(256, min(8192, size // 16 if size else 512))
            return 512
        if btype == "tool_use":
            return est_text(json.dumps(block.get("input", {}), ensure_ascii=False)) + 16
        if btype == "tool_result":
            c = block.get("content", "")
            if isinstance(c, str):
                return est_text(c) + 16
            if isinstance(c, list):
                total = 16
                for item in c:
                    total += est_block(item if isinstance(item, dict) else {"type": "text", "text": str(item)})
                return total
        return 8

    total = 0
    if isinstance(system, str):
        total += est_text(system) + 8
    elif isinstance(system, list):
        total += sum(est_block(b) for b in system if isinstance(b, dict))

    for msg in messages or []:
        total += 6
        c = msg.get("content", "")
        if isinstance(c, str):
            total += est_text(c)
        elif isinstance(c, list):
            total += sum(est_block(b) for b in c if isinstance(b, dict))
    return max(total, 1)


def anthropic_system_to_openai_messages(system):
    """Convert Anthropic system content into OpenAI-style system messages."""
    out = []
    if isinstance(system, str) and system.strip():
        out.append({"role": "system", "content": system})
    elif isinstance(system, list):
        texts = [b.get("text", "") for b in system if isinstance(b, dict) and b.get("type") == "text"]
        if texts:
            out.append({"role": "system", "content": "\n".join(t for t in texts if t)})
    return out


def _system_text(system) -> str:
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts = []
        for block in system:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(x for x in parts if x)
    return ""


def _tool_names(tools) -> set[str]:
    names = set()
    for tool in tools or []:
        if isinstance(tool, dict):
            name = tool.get("name")
            if isinstance(name, str) and name:
                names.add(name)
    return names


def _looks_like_plan_mode(system) -> bool:
    text = _system_text(system)
    if not text:
        return False
    mode_match = re.search(
        r"(?im)^\s*(?:<[^>\n]+>\s*)?#*\s*collaboration mode\s*:\s*(default|plan)\b",
        text,
    )
    if mode_match:
        return mode_match.group(1).lower() == "plan"

    # Fallback for prompts that expose only a permission-mode style marker.
    return bool(
        re.search(r"(?i)\bplan mode on\b", text)
        or re.search(r"(?i)\bpermission(?:-| )mode\s*:?\s*plan\b", text)
    )


def _tool_discipline_system_message():
    """Inject a guardrail system message encouraging real tool calls."""
    return {
        "role": "system",
        "content": (
            "If tools are available and relevant, call a tool instead of claiming no access or simulating actions. "
            "Do not pretend to run commands, browse, fetch, or inspect files. Emit tool calls when needed. "
            "If a tool call fails due to sandbox, permission, access denied, or similar execution constraints, "
            "prefer another tool call (or an adjusted command) when appropriate rather than stopping with a "
            "generic apology."
        ),
    }


def _plan_mode_followup_system_message():
    """Inject a plan-mode reminder about requesting user confirmation."""
    return {
        "role": "system",
        "content": (
            "You are operating in plan mode. Do not silently end after a substantial plan/analysis/review "
            "if a natural next step requires user confirmation. When the `request_user_input` tool is "
            "available, prefer using it at the end to ask a short keyboard-select question about next "
            "action (for example: implement now, refine scope, or stop). Avoid repeated prompts if the "
            "user already gave a clear next step."
        ),
    }


def _request_user_input_tool_call_system_message():
    """Remind the model to emit a real tool call instead of serializing pseudo-tool JSON."""
    return {
        "role": "system",
        "content": (
            "When using the `request_user_input` tool, emit a real tool call. "
            "Do not print a JSON object with `questions`, `options`, or `multiSelect` in assistant text. "
            "If you want the user to choose via keyboard, call `request_user_input` instead of simulating it."
        ),
    }


def _image_block_to_openai_part(block: dict):
    """Map an Anthropic image block into an OpenAI multimodal content part."""
    source = block.get("source") or {}
    if source.get("type") == "base64":
        return {
            "type": "image_url",
            "image_url": {
                "url": (
                    f"data:{source.get('media_type', 'image/png')};base64,"
                    f"{source.get('data', '')}"
                )
            },
        }
    if source.get("type") == "url":
        return {"type": "image_url", "image_url": {"url": source.get("url", "")}}
    return None


def _tool_result_content_to_text(block: dict) -> str:
    tr = block.get("content", "")
    if isinstance(tr, list):
        parts = []
        for p in tr:
            if not isinstance(p, dict):
                parts.append(str(p))
                continue
            if p.get("type") == "text":
                parts.append(p.get("text", ""))
            else:
                parts.append(json.dumps(p, ensure_ascii=False))
        tr = "\n".join(x for x in parts if x)
    if not isinstance(tr, str):
        tr = json.dumps(tr, ensure_ascii=False)
    if block.get("is_error"):
        return f"[tool_error]\n{tr}".rstrip()
    return tr


def _unsupported_block_error(role: str, btype: str | None) -> TranslationError:
    if btype == "document":
        return TranslationError(
            "unsupported content block type 'document' (PDF/document translation is not implemented for this proxy yet)"
        )
    return TranslationError(f"unsupported content block type {btype!r} in {role} message")


def _permission_error_text(text: str) -> bool:
    if not text:
        return False
    t = text.lower()
    needles = (
        "permission denied",
        "access denied",
        "operation not permitted",
        "sandbox",
        "sandboxdenied",
        "not authorized",
        "forbidden",
    )
    return any(n in t for n in needles)


def request_has_permission_denied_tool_result(messages: list) -> bool:
    """Detect user tool results that indicate a permission/sandbox failure."""
    for msg in messages or []:
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                continue
            if block.get("is_error") and _permission_error_text(_tool_result_content_to_text(block)):
                return True
    return False


def anthropic_messages_to_openai(messages: list):  # pylint: disable=too-many-branches,too-many-statements
    """Translate Anthropic chat messages into OpenAI chat message entries."""
    out = []
    for msg in messages or []:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            out.append({"role": role, "content": str(content)})
            continue

        if role == "user" and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            text_parts = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_result":
                    tr = _tool_result_content_to_text(block)
                    out.append(
                        {
                            "role": "tool",
                            "tool_call_id": block.get("tool_use_id", "tool_call_missing_id"),
                            "content": tr,
                        }
                    )
                elif block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
                else:
                    raise _unsupported_block_error(role, block.get("type"))
            if text_parts:
                out.append({"role": "user", "content": "\n".join(x for x in text_parts if x)})
            continue

        text_parts = []
        multimodal_parts = []
        tool_calls = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                text = block.get("text", "")
                text_parts.append(text)
                multimodal_parts.append({"type": "text", "text": text})
            elif btype == "image":
                img = _image_block_to_openai_part(block)
                if img:
                    multimodal_parts.append(img)
                else:
                    raise TranslationError("unsupported image block source format")
            elif btype == "tool_use" and role == "assistant":
                tool_calls.append(
                    {
                        "id": block.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {
                            "name": block.get("name", "tool"),
                            "arguments": json.dumps(block.get("input", {}), ensure_ascii=False),
                        },
                    }
                )
            elif btype in ("tool_result",):
                raise _unsupported_block_error(role, btype)
            else:
                raise _unsupported_block_error(role, btype)

        if tool_calls:
            out.append(
                {
                    "role": role,
                    "content": "\n".join(x for x in text_parts if x),
                    "tool_calls": tool_calls,
                }
            )
            continue
        if multimodal_parts and any(p.get("type") == "image_url" for p in multimodal_parts):
            out.append({"role": role, "content": multimodal_parts})
        else:
            out.append({"role": role, "content": "\n".join(x for x in text_parts if x)})
    return out


def anthropic_tools_to_openai(tools):
    """Translate Anthropic tool definitions into OpenAI function tools."""
    mapped = []
    for tool in tools or []:
        if not isinstance(tool, dict) or not tool.get("name"):
            continue
        mapped.append(
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get("input_schema") or {"type": "object", "properties": {}},
                },
            }
        )
    return mapped


def _normalized_choice_token(value) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip().lower()


def _map_tool_choice_to_openai(tool_choice):
    """Map Anthropic tool_choice variants into OpenAI-compatible values."""
    if isinstance(tool_choice, str):
        ttype = _normalized_choice_token(tool_choice)
        if ttype in ("any", "required"):
            return "required"
        if ttype in ("auto", "none"):
            return ttype
        return None

    if not isinstance(tool_choice, dict):
        return None

    ttype = _normalized_choice_token(tool_choice.get("type"))
    if ttype in ("any", "required"):
        # Anthropic `any` means "must use one of the provided tools".
        # OpenAI-compatible upstreams express the same requirement as `required`.
        return "required"
    if ttype == "auto":
        return "auto"
    if ttype == "tool" and tool_choice.get("name"):
        return {"type": "function", "function": {"name": tool_choice["name"]}}
    if ttype == "none":
        return "none"
    return None


def anthropic_to_openai(body: dict, options: TranslationOptions) -> dict:
    """Translate an Anthropic `/v1/messages` request into OpenAI chat payload."""
    messages = anthropic_system_to_openai_messages(body.get("system")) + anthropic_messages_to_openai(
        body.get("messages", [])
    )
    if body.get("tools") and options.inject_tool_discipline:
        injected = [_tool_discipline_system_message()]
        tool_names = _tool_names(body.get("tools"))
        if "request_user_input" in tool_names:
            injected.append(_request_user_input_tool_call_system_message())
            if _looks_like_plan_mode(body.get("system")):
                injected.append(_plan_mode_followup_system_message())
        messages = injected + messages

    payload = {"model": body["model"], "messages": messages}
    for k in ("max_tokens", "temperature", "top_p"):
        if k in body:
            payload[k] = body[k]
    if "stop_sequences" in body:
        payload["stop"] = body["stop_sequences"]
    if isinstance(body.get("disable_parallel_tool_use"), bool):
        # Anthropic uses a negative flag; OpenAI-style APIs typically use the positive form.
        payload["parallel_tool_calls"] = not body["disable_parallel_tool_use"]
    if body.get("tools"):
        tools = anthropic_tools_to_openai(body.get("tools"))
        if tools:
            payload["tools"] = tools
            mapped_tool_choice = _map_tool_choice_to_openai(body.get("tool_choice"))
            if mapped_tool_choice is not None:
                payload["tool_choice"] = mapped_tool_choice
            if options.force_tool_choice in ("auto", "required", "none"):
                payload["tool_choice"] = options.force_tool_choice
    return payload


def _openai_finish_to_anthropic_stop(finish_reason):
    """Map OpenAI finish reasons to Anthropic stop reasons."""
    if finish_reason == "length":
        return "max_tokens"
    if finish_reason == "tool_calls":
        return "tool_use"
    return "end_turn"


def openai_to_anthropic(openai_resp: dict, requested_model: str) -> dict:
    """Translate a non-stream OpenAI chat completion response to Anthropic format."""
    choice = (openai_resp.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    # Never surface provider reasoning traces as visible assistant text.
    text = message.get("content") if isinstance(message.get("content"), str) else ""
    blocks = [{"type": "text", "text": text}] if text else []
    for tc in message.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"raw": args}
        if not isinstance(args, dict):
            args = {}
        blocks.append(
            {
                "type": "tool_use",
                "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                "name": fn.get("name", "tool"),
                "input": args,
            }
        )

    usage = openai_resp.get("usage") or {}
    return {
        "id": openai_resp.get("id", f"msg_{uuid.uuid4().hex}"),
        "type": "message",
        "role": "assistant",
        "model": requested_model,
        "content": blocks or [{"type": "text", "text": ""}],
        "stop_reason": _openai_finish_to_anthropic_stop(choice.get("finish_reason")),
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


def anthropic_stream_events_from_response(anthropic_resp: dict):
    """Yield Anthropic SSE events from a translated non-stream response payload."""
    usage = anthropic_resp.get("usage", {})
    msg = dict(anthropic_resp)
    msg["content"] = []
    msg["stop_reason"] = None
    msg["usage"] = {"input_tokens": usage.get("input_tokens", 0), "output_tokens": 0}
    yield ("message_start", {"type": "message_start", "message": msg})
    for idx, block in enumerate(anthropic_resp.get("content", [])):
        if block.get("type") == "text":
            yield (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {"type": "text", "text": ""},
                },
            )
            txt = block.get("text", "")
            if txt:
                yield (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {"type": "text_delta", "text": txt},
                    },
                )
            yield ("content_block_stop", {"type": "content_block_stop", "index": idx})
        elif block.get("type") == "tool_use":
            yield (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {
                        "type": "tool_use",
                        "id": block.get("id"),
                        "name": block.get("name"),
                        "input": {},
                    },
                },
            )
            yield (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": json.dumps(block.get("input", {}), ensure_ascii=False),
                    },
                },
            )
            yield ("content_block_stop", {"type": "content_block_stop", "index": idx})
    yield (
        "message_delta",
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": anthropic_resp.get("stop_reason"),
                "stop_sequence": anthropic_resp.get("stop_sequence"),
            },
            "usage": {"output_tokens": usage.get("output_tokens", 0)},
        },
    )
    yield ("message_stop", {"type": "message_stop"})


def looks_like_tool_hallucination(text: str) -> bool:
    """Heuristic detector for tool-use hallucination/apology responses."""
    if not text:
        return False
    t = text.lower()
    return any(
        x in t
        for x in [
            "vou usar a ferramenta",
            "simulando",
            "não tenho acesso direto",
            "não posso executar comandos",
            "não tenho acesso em tempo real",
            "webfetch",
            "você precisará me fornecer",
            "permission denied",
            "access denied",
            "sandbox",
            "askuserquestion",
            "request_user_input",
            "\"questions\":",
            "multiselect",
        ]
    )


def openai_message_summary(openai_resp: dict) -> dict:
    """Extract a compact summary of an OpenAI response for logging/heuristics."""
    choice = (openai_resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    tool_calls = msg.get("tool_calls") or []
    if isinstance(msg.get("content"), str):
        text = msg.get("content", "")
    else:
        reasoning = msg.get("reasoning_content")
        text = reasoning if isinstance(reasoning, str) else ""
    tool_call_names = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        name = fn.get("name")
        if isinstance(name, str) and name:
            tool_call_names.append(name)
    return {
        "finish_reason": choice.get("finish_reason"),
        "tool_calls": len(tool_calls),
        "tool_call_names": tool_call_names,
        "text_preview": text[:200],
    }
