from __future__ import annotations

from anthropic_serpro_llm_proxy.auth import UpstreamAuthProvider
from anthropic_serpro_llm_proxy.config import ProxyConfig
from anthropic_serpro_llm_proxy.logging_utils import Logger


def _cfg(**overrides) -> ProxyConfig:
    base = dict(
        upstream_base="https://example.local/gateway",
        upstream_key="",
        upstream_auth_url="https://example.local/oauth2/token",
        upstream_client_id="cid",
        upstream_client_secret="csecret",
        upstream_oauth_refresh_skew_secs=0,
        host="127.0.0.1",
        port=8787,
        debug=False,
        local_api_key=None,
        log_json=False,
        upstream_timeout_secs=3,
        tokenizer_mode="heuristic",
        trace_tools=False,
        force_tool_choice="",
        retry_tool_hallucination=False,
        inject_tool_discipline=True,
    )
    base.update(overrides)
    return ProxyConfig(**base)  # type: ignore[arg-type]


def test_oauth_token_is_cached_and_force_refresh_reloads(monkeypatch):
    provider = UpstreamAuthProvider(_cfg(), Logger(debug_enabled=False, json_output=False))
    calls = {"n": 0}

    def fake_request():
        calls["n"] += 1
        return {"access_token": f"token-{calls['n']}", "expires_in": 3600}

    monkeypatch.setattr(provider, "_request_oauth_token", fake_request)

    assert provider.get_bearer_token() == "token-1"
    assert provider.get_bearer_token() == "token-1"
    assert calls["n"] == 1
    assert provider.get_bearer_token(force_refresh=True) == "token-2"
    assert calls["n"] == 2


def test_static_token_mode_falls_back_without_oauth():
    provider = UpstreamAuthProvider(
        _cfg(
            upstream_key="static-token",
            upstream_auth_url="",
            upstream_client_id="",
            upstream_client_secret="",
        ),
        Logger(debug_enabled=False, json_output=False),
    )
    assert provider.mode == "static_bearer"
    assert provider.get_bearer_token() == "static-token"

