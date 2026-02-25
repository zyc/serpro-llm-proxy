from __future__ import annotations

import os

import pytest

from anthropic_serpro_llm_proxy.config import (
    ProxyConfig,
    _normalize_upstream_base_url,
    load_dotenv_if_present,
)


def test_load_dotenv_and_serpro_aliases(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "SERPRO_LLM_BASE_URL=https://example.local/gateway",
                "SERPRO_LLM_AUTH_URL=https://example.local/oauth2/token",
                "SERPRO_LLM_CLIENT_ID=test-client",
                "SERPRO_LLM_CLIENT_SECRET=test-secret",
                "PROXY_PORT=9999",
            ]
        ),
        encoding="utf-8",
    )

    for key in list(os.environ):
        if key.startswith("SERPRO_LLM_") or key.startswith("PROXY_"):
            monkeypatch.delenv(key, raising=False)

    loaded = load_dotenv_if_present(str(env_file))
    assert loaded == str(env_file)

    cfg = ProxyConfig.from_env()
    assert cfg.upstream_base == "https://example.local/gateway"
    assert cfg.upstream_auth_url == "https://example.local/oauth2/token"
    assert cfg.upstream_client_id == "test-client"
    assert cfg.upstream_client_secret == "test-secret"
    assert cfg.port == 9999
    assert cfg.has_upstream_oauth() is True
    assert cfg.has_upstream_auth() is True


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://example.local/gateway", "https://example.local/gateway"),
        ("https://example.local/gateway/", "https://example.local/gateway"),
        ("https://example.local/gateway/v1", "https://example.local/gateway"),
        ("https://example.local/gateway/v1/", "https://example.local/gateway"),
        ("https://example.local/gateway/v1/chat/completions", "https://example.local/gateway"),
        ("https://example.local/gateway/v1/models", "https://example.local/gateway"),
    ],
)
def test_normalize_upstream_base_url_handles_common_misconfigurations(raw, expected):
    assert _normalize_upstream_base_url(raw) == expected


def test_proxy_config_normalizes_upstream_base_when_instantiated_directly():
    cfg = ProxyConfig(
        upstream_base="https://example.local/gateway/v1",
        upstream_key="",
        upstream_auth_url="https://example.local/oauth2/token/",
        upstream_client_id="cid",
        upstream_client_secret="secret",
        upstream_oauth_refresh_skew_secs=30,
        host="127.0.0.1",
        port=8787,
        debug=False,
        local_api_key=None,
        log_json=True,
        upstream_timeout_secs=180,
        tokenizer_mode="heuristic",
        trace_tools=False,
        force_tool_choice="",
        retry_tool_hallucination=False,
        inject_tool_discipline=True,
    )
    assert cfg.upstream_base == "https://example.local/gateway"
    assert cfg.upstream_auth_url == "https://example.local/oauth2/token"


def test_proxy_config_normalizes_tokenizer_mode_alias_and_invalid_value():
    cfg_alias = ProxyConfig(
        upstream_base="https://example.local/gateway",
        upstream_key="",
        upstream_auth_url="https://example.local/oauth2/token",
        upstream_client_id="cid",
        upstream_client_secret="secret",
        upstream_oauth_refresh_skew_secs=30,
        host="127.0.0.1",
        port=8787,
        debug=False,
        local_api_key=None,
        log_json=True,
        upstream_timeout_secs=180,
        tokenizer_mode="model_aware",
        trace_tools=False,
        force_tool_choice="",
        retry_tool_hallucination=False,
        inject_tool_discipline=True,
    )
    assert cfg_alias.tokenizer_mode == "model-aware"

    cfg_invalid = ProxyConfig(
        upstream_base="https://example.local/gateway",
        upstream_key="",
        upstream_auth_url="https://example.local/oauth2/token",
        upstream_client_id="cid",
        upstream_client_secret="secret",
        upstream_oauth_refresh_skew_secs=30,
        host="127.0.0.1",
        port=8787,
        debug=False,
        local_api_key=None,
        log_json=True,
        upstream_timeout_secs=180,
        tokenizer_mode="unsupported-mode",
        trace_tools=False,
        force_tool_choice="",
        retry_tool_hallucination=False,
        inject_tool_discipline=True,
    )
    assert cfg_invalid.tokenizer_mode == "model-aware"
