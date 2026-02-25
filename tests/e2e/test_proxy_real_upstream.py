from __future__ import annotations

import os
from contextlib import contextmanager
from http.server import ThreadingHTTPServer

import pytest

from anthropic_serpro_llm_proxy.config import ProxyConfig, load_dotenv_if_present
from anthropic_serpro_llm_proxy.logging_utils import Logger
from anthropic_serpro_llm_proxy.server import make_handler
from tests.conftest import find_free_port, http_json, running_http_server

TEST_ENV_FILE = "tests/env/.env.test.e2e"


def _load_real_e2e_env(monkeypatch):
    loaded = load_dotenv_if_present(TEST_ENV_FILE)
    source_env = os.environ.get("PROXY_TEST_SOURCE_ENV_FILE", ".env")
    if source_env:
        load_dotenv_if_present(source_env)
    enabled = os.environ.get("PROXY_TEST_REAL_UPSTREAM", "0").lower() in ("1", "true", "yes", "on")
    if not enabled:
        pytest.skip(f"real upstream e2e disabled; set PROXY_TEST_REAL_UPSTREAM=1 in {loaded or TEST_ENV_FILE}")
    cfg = ProxyConfig.from_env()
    if not cfg.upstream_base or not cfg.has_upstream_auth():
        pytest.skip("missing SERPRO_LLM_* credentials for real upstream e2e")
    return cfg


@contextmanager
def _running_real_proxy(cfg: ProxyConfig):
    cfg = ProxyConfig(
        **{
            **cfg.__dict__,
            "host": "127.0.0.1",
            "port": find_free_port(),
        }
    )
    server = ThreadingHTTPServer((cfg.host, cfg.port), make_handler(cfg, Logger(debug_enabled=False, json_output=False)))
    with running_http_server(server):
        yield f"http://{cfg.host}:{cfg.port}"


@pytest.mark.e2e
@pytest.mark.real_upstream
def test_real_upstream_health_models_and_messages(monkeypatch):
    cfg = _load_real_e2e_env(monkeypatch)
    models_csv = os.environ.get("PROXY_TEST_REAL_MODELS", "gpt-oss-120b,mistral-small-3.2-24b-instruct")
    models = [m.strip() for m in models_csv.split(",") if m.strip()]

    with _running_real_proxy(cfg) as proxy_url:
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

