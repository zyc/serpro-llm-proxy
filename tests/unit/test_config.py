from __future__ import annotations

import os

from anthropic_serpro_llm_proxy.config import ProxyConfig, load_dotenv_if_present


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
