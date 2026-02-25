"""Opt-in end-to-end tests against the real SERPRO upstream through the local proxy."""

from __future__ import annotations

import os

import pytest

from anthropic_serpro_llm_proxy.config import ProxyConfig, load_dotenv_if_present
from tests.conftest import http_json, running_real_proxy

TEST_ENV_FILE = "tests/env/.env.test.e2e"


def _load_real_e2e_env() -> ProxyConfig:
    """Load and validate credentials for opt-in real-upstream E2E tests."""
    loaded = load_dotenv_if_present(TEST_ENV_FILE)
    source_env = os.environ.get("PROXY_TEST_SOURCE_ENV_FILE", ".env")
    if source_env:
        load_dotenv_if_present(source_env)
    enabled = os.environ.get("PROXY_TEST_REAL_UPSTREAM", "0").lower() in ("1", "true", "yes", "on")
    if not enabled:
        pytest.fail(
            "real upstream e2e disabled; set PROXY_TEST_REAL_UPSTREAM=1 "
            f"in {loaded or TEST_ENV_FILE}"
        )
    cfg = ProxyConfig.from_env()
    if not cfg.upstream_base or not cfg.has_upstream_auth():
        pytest.fail("missing SERPRO_LLM_* credentials for real upstream e2e")
    return cfg


@pytest.mark.e2e
@pytest.mark.real_upstream
def test_real_upstream_health_models_and_messages():
    """Smoke-test health, models and messages endpoints against the real upstream."""
    cfg = _load_real_e2e_env()
    models_csv = os.environ.get("PROXY_TEST_REAL_MODELS", "gpt-oss-120b,mistral-small-3.2-24b-instruct")
    models = [m.strip() for m in models_csv.split(",") if m.strip()]

    with running_real_proxy(cfg) as proxy_url:
        status, health = http_json("GET", f"{proxy_url}/health")
        assert status == 200
        assert health["ok"] is True

        status, models_resp = http_json("GET", f"{proxy_url}/v1/models")
        assert status == 200
        upstream_ids = {m.get("id") for m in models_resp.get("data", []) if isinstance(m, dict)}
        for model in models:
            assert model in upstream_ids

        for model in models:
            status, body = http_json(
                "POST",
                f"{proxy_url}/v1/messages",
                payload={
                    "model": model,
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": "Responda apenas OK"}],
                },
                headers={"anthropic-version": "2023-06-01"},
                timeout=30,
            )
            assert status == 200
            assert body["role"] == "assistant"
            assert body["model"] == model
