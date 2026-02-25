from __future__ import annotations

import os
import secrets
import shutil
import subprocess
import threading
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from anthropic_serpro_llm_proxy.config import ProxyConfig, load_dotenv_if_present
from anthropic_serpro_llm_proxy.logging_utils import Logger
from anthropic_serpro_llm_proxy.server import make_handler
from tests.conftest import find_free_port, running_http_server

TEST_ENV_FILE = "tests/env/.env.test.e2e"


class RecordingLogger:
    def __init__(self, *, debug_enabled: bool = False, json_output: bool = False):
        self._delegate = Logger(debug_enabled=debug_enabled, json_output=json_output)
        self.entries: list[dict] = []
        self._lock = threading.Lock()

    def log(self, level: str, message: str, **fields):
        with self._lock:
            self.entries.append({"level": level, "msg": message, **fields})
        self._delegate.log(level, message, **fields)


def _load_real_cli_env() -> ProxyConfig:
    loaded = load_dotenv_if_present(TEST_ENV_FILE)
    source_env = os.environ.get("PROXY_TEST_SOURCE_ENV_FILE", ".env")
    if source_env:
        load_dotenv_if_present(source_env)

    enabled = os.environ.get("PROXY_TEST_CLAUDE_CLI", "0").lower() in ("1", "true", "yes", "on")
    if not enabled:
        pytest.fail(f"claude_cli e2e disabled; set PROXY_TEST_CLAUDE_CLI=1 in {loaded or TEST_ENV_FILE}")

    if shutil.which("claude") is None:
        pytest.fail("`claude` CLI not found in PATH")

    cfg = ProxyConfig.from_env()
    if not cfg.upstream_base or not cfg.has_upstream_auth():
        pytest.fail("missing SERPRO_LLM_* credentials for claude_cli e2e")
    return cfg


@contextmanager
def _running_real_proxy(cfg: ProxyConfig, *, logger: Logger | RecordingLogger | None = None, trace_tools: bool | None = None):
    cfg = ProxyConfig(
        **{
            **cfg.__dict__,
            "host": "127.0.0.1",
            "port": find_free_port(),
            **({"trace_tools": trace_tools} if trace_tools is not None else {}),
        }
    )
    proxy_logger = logger or Logger(debug_enabled=False, json_output=False)
    server = ThreadingHTTPServer((cfg.host, cfg.port), make_handler(cfg, proxy_logger))
    with running_http_server(server):
        yield f"http://{cfg.host}:{cfg.port}"


def _run_claude(
    repo_root: Path,
    proxy_url: str,
    model: str,
    prompt: str,
    *,
    tools: str,
    permission_mode: str = "bypassPermissions",
    timeout: int = 120,
) -> str:
    env = os.environ.copy()
    env.update(
        {
            "ANTHROPIC_BASE_URL": proxy_url,
            "ANTHROPIC_AUTH_TOKEN": env.get("PROXY_TEST_CLAUDE_DUMMY_TOKEN", "dummy"),
            "NO_COLOR": "1",
        }
    )
    cmd = [
        "claude",
        "--model",
        model,
        "--tools",
        tools,
        "--dangerously-skip-permissions",
        "--permission-mode",
        permission_mode,
        "--no-session-persistence",
        "-p",
        prompt,
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(f"claude exited {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc.stdout.strip()


@pytest.mark.e2e
@pytest.mark.claude_cli
@pytest.mark.real_upstream
@pytest.mark.parametrize(
    "model",
    [m.strip() for m in os.environ.get("PROXY_TEST_REAL_MODELS", "gpt-oss-120b,mistral-small-3.2-24b-instruct").split(",") if m.strip()],
)
def test_claude_cli_read_and_bash_smoke(model):
    cfg = _load_real_cli_env()
    repo_root = Path(__file__).resolve().parents[2]
    token = "claude-cli-read-" + secrets.token_hex(8)
    probe_file = repo_root / ".tmp_claude_cli_read_probe.txt"
    probe_file.write_text(token + "\n", encoding="utf-8")
    try:
        with _running_real_proxy(cfg) as proxy_url:
            read_out = _run_claude(
                repo_root,
                proxy_url,
                model,
                "Use a tool Read para ler o arquivo .tmp_claude_cli_read_probe.txt e responda apenas com o conteúdo exato do arquivo.",
                tools="Read",
            )
            assert token in read_out

            bash_out = _run_claude(
                repo_root,
                proxy_url,
                model,
                "Use a tool Bash para executar o comando `printf CLAUDE_BASH_OK` e responda apenas CLAUDE_BASH_OK.",
                tools="Bash",
            )
            assert "CLAUDE_BASH_OK" in bash_out
    finally:
        probe_file.unlink(missing_ok=True)


@pytest.mark.e2e
@pytest.mark.claude_cli
@pytest.mark.real_upstream
@pytest.mark.parametrize(
    "model",
    [m.strip() for m in os.environ.get("PROXY_TEST_REAL_MODELS", "gpt-oss-120b,mistral-small-3.2-24b-instruct").split(",") if m.strip()],
)
def test_claude_cli_plan_mode_smoke(model):
    cfg = _load_real_cli_env()
    repo_root = Path(__file__).resolve().parents[2]
    with _running_real_proxy(cfg) as proxy_url:
        out = _run_claude(
            repo_root,
            proxy_url,
            model,
            "Você está em modo de plano. Forneça um plano curto de 2 passos para validar a configuração OAuth2 deste proxy sem executar ferramentas.",
            tools="Read,Bash",
            permission_mode="plan",
        )
        assert out.strip()


@pytest.mark.e2e
@pytest.mark.claude_cli
@pytest.mark.real_upstream
def test_claude_cli_bash_background_server_smoke_gpt_oss_120b():
    cfg = _load_real_cli_env()
    repo_root = Path(__file__).resolve().parents[2]
    port = find_free_port()
    token = "CLAUDE_BG_SERVER_OK_" + secrets.token_hex(8)
    script_path = repo_root / ".tmp_claude_cli_bg_server_probe.sh"
    script = f"""#!/bin/sh
set -eu

PORT="{port}"
TOKEN="{token}"
TMP_DIR="$(mktemp -d)"
SERVER_PID=""

cleanup() {{
  if [ -n "${{SERVER_PID}}" ]; then
    kill "${{SERVER_PID}}" 2>/dev/null || true
    wait "${{SERVER_PID}}" 2>/dev/null || true
  fi
  rm -rf "${{TMP_DIR}}"
}}
trap cleanup EXIT INT TERM

printf %s "${{TOKEN}}" > "${{TMP_DIR}}/index.html"
python3 -m http.server "${{PORT}}" --bind 127.0.0.1 --directory "${{TMP_DIR}}" >/dev/null 2>&1 &
SERVER_PID="$!"

i=0
while [ "$i" -lt 20 ]; do
  body="$(curl -sS "http://127.0.0.1:${{PORT}}/" || true)"
  if [ "$body" = "${{TOKEN}}" ]; then
    printf %s "${{TOKEN}}"
    exit 0
  fi
  i=$((i + 1))
  sleep 0.2
done

echo "FAILED_TO_VALIDATE_BACKGROUND_SERVER" >&2
exit 1
"""
    script_path.write_text(script, encoding="utf-8")
    try:
        with _running_real_proxy(cfg) as proxy_url:
            out = _run_claude(
                repo_root,
                proxy_url,
                "gpt-oss-120b",
                (
                    "Use a tool Bash para executar exatamente o comando "
                    "`bash .tmp_claude_cli_bg_server_probe.sh` e responda apenas com o token retornado pelo comando."
                ),
                tools="Bash",
                timeout=180,
            )
            assert token in out
    finally:
        script_path.unlink(missing_ok=True)


@pytest.mark.e2e
@pytest.mark.claude_cli
@pytest.mark.real_upstream
def test_claude_cli_bash_background_server_across_separate_tool_calls_gpt_oss_120b():
    cfg = _load_real_cli_env()
    repo_root = Path(__file__).resolve().parents[2]
    port = find_free_port()
    token = "CLAUDE_BG_MULTI_CALL_OK_" + secrets.token_hex(8)
    run_id = secrets.token_hex(6)
    base = f".tmp_claude_cli_bg_multi_{run_id}"
    start_script_path = repo_root / f"{base}_start.sh"
    check_script_path = repo_root / f"{base}_check_stop.sh"
    pid_file = repo_root / f"{base}.pid"
    dir_path = repo_root / f"{base}_dir"
    body_file = dir_path / "index.html"

    start_script = f"""#!/bin/sh
set -eu

PORT="{port}"
TOKEN="{token}"
PID_FILE="{pid_file.name}"
SERVE_DIR="{dir_path.name}"

mkdir -p "${{SERVE_DIR}}"
printf %s "${{TOKEN}}" > "${{SERVE_DIR}}/index.html"
nohup python3 -m http.server "${{PORT}}" --bind 127.0.0.1 --directory "${{SERVE_DIR}}" >/dev/null 2>&1 </dev/null &
SERVER_PID="$!"
printf %s "${{SERVER_PID}}" > "${{PID_FILE}}"
printf STARTED
"""
    check_script = f"""#!/bin/sh
set -eu

PORT="{port}"
TOKEN="{token}"
PID_FILE="{pid_file.name}"
SERVE_DIR="{dir_path.name}"

[ -f "${{PID_FILE}}" ]
SERVER_PID="$(cat "${{PID_FILE}}")"
i=0
while [ "$i" -lt 30 ]; do
  body="$(curl -sS "http://127.0.0.1:${{PORT}}/" || true)"
  if [ "$body" = "${{TOKEN}}" ]; then
    kill "${{SERVER_PID}}" 2>/dev/null || true
    wait "${{SERVER_PID}}" 2>/dev/null || true
    rm -f "${{PID_FILE}}"
    rm -rf "${{SERVE_DIR}}"
    printf %s "${{TOKEN}}"
    exit 0
  fi
  i=$((i + 1))
  sleep 0.2
done

kill "${{SERVER_PID}}" 2>/dev/null || true
wait "${{SERVER_PID}}" 2>/dev/null || true
rm -f "${{PID_FILE}}"
rm -rf "${{SERVE_DIR}}"
echo "FAILED_TO_VALIDATE_BACKGROUND_SERVER_ACROSS_CALLS" >&2
exit 1
"""

    start_script_path.write_text(start_script, encoding="utf-8")
    check_script_path.write_text(check_script, encoding="utf-8")
    recording_logger = RecordingLogger(debug_enabled=False, json_output=False)
    try:
        with _running_real_proxy(cfg, logger=recording_logger, trace_tools=True) as proxy_url:
            out = _run_claude(
                repo_root,
                proxy_url,
                "gpt-oss-120b",
                (
                    "Use a ferramenta Bash em duas chamadas separadas (obrigatório, não combine comandos). "
                    f"Primeira chamada: execute exatamente `bash {start_script_path.name}` e aguarde o resultado. "
                    f"Segunda chamada: execute exatamente `bash {check_script_path.name}`. "
                    "Depois responda apenas com o token retornado na segunda chamada."
                ),
                tools="Bash",
                timeout=240,
            )
            assert token in out

        tool_use_turns = [
            e for e in recording_logger.entries if e.get("msg") == "response" and e.get("stop_reason") == "tool_use"
        ]
        assert len(tool_use_turns) >= 2
    finally:
        start_script_path.unlink(missing_ok=True)
        check_script_path.unlink(missing_ok=True)
        pid_file.unlink(missing_ok=True)
        try:
            if body_file.exists():
                body_file.unlink(missing_ok=True)
        except Exception:
            pass
        try:
            dir_path.rmdir()
        except Exception:
            pass


@pytest.mark.e2e
@pytest.mark.claude_cli
@pytest.mark.real_upstream
def test_claude_cli_background_server_with_read_and_bash_tools_same_session_gpt_oss_120b():
    cfg = _load_real_cli_env()
    repo_root = Path(__file__).resolve().parents[2]
    port = find_free_port()
    token = "CLAUDE_BG_READ_BASH_OK_" + secrets.token_hex(8)
    run_id = secrets.token_hex(6)
    base = f".tmp_claude_cli_bg_read_bash_{run_id}"
    token_file = repo_root / f"{base}.token"
    start_script_path = repo_root / f"{base}_start.sh"
    check_script_path = repo_root / f"{base}_check_stop.sh"
    pid_file = repo_root / f"{base}.pid"
    dir_path = repo_root / f"{base}_dir"
    body_file = dir_path / "index.html"

    token_file.write_text(token, encoding="utf-8")
    start_script = f"""#!/bin/sh
set -eu

PORT="{port}"
TOKEN_FILE="{token_file.name}"
PID_FILE="{pid_file.name}"
SERVE_DIR="{dir_path.name}"

mkdir -p "${{SERVE_DIR}}"
cat "${{TOKEN_FILE}}" > "${{SERVE_DIR}}/index.html"
nohup python3 -m http.server "${{PORT}}" --bind 127.0.0.1 --directory "${{SERVE_DIR}}" >/dev/null 2>&1 </dev/null &
SERVER_PID="$!"
printf %s "${{SERVER_PID}}" > "${{PID_FILE}}"
printf STARTED
"""
    check_script = f"""#!/bin/sh
set -eu

PORT="{port}"
TOKEN_FILE="{token_file.name}"
PID_FILE="{pid_file.name}"
SERVE_DIR="{dir_path.name}"

[ -f "${{PID_FILE}}" ]
SERVER_PID="$(cat "${{PID_FILE}}")"
EXPECTED="$(cat "${{TOKEN_FILE}}")"
i=0
while [ "$i" -lt 30 ]; do
  body="$(curl -sS "http://127.0.0.1:${{PORT}}/" || true)"
  if [ "$body" = "${{EXPECTED}}" ]; then
    kill "${{SERVER_PID}}" 2>/dev/null || true
    wait "${{SERVER_PID}}" 2>/dev/null || true
    rm -f "${{PID_FILE}}"
    rm -rf "${{SERVE_DIR}}"
    printf %s "${{body}}"
    exit 0
  fi
  i=$((i + 1))
  sleep 0.2
done

kill "${{SERVER_PID}}" 2>/dev/null || true
wait "${{SERVER_PID}}" 2>/dev/null || true
rm -f "${{PID_FILE}}"
rm -rf "${{SERVE_DIR}}"
echo "FAILED_TO_VALIDATE_BACKGROUND_SERVER_WITH_READ_BASH" >&2
exit 1
"""

    start_script_path.write_text(start_script, encoding="utf-8")
    check_script_path.write_text(check_script, encoding="utf-8")
    recording_logger = RecordingLogger(debug_enabled=False, json_output=False)
    try:
        with _running_real_proxy(cfg, logger=recording_logger, trace_tools=True) as proxy_url:
            out = _run_claude(
                repo_root,
                proxy_url,
                "gpt-oss-120b",
                (
                    "Você deve usar Read e Bash na mesma sessão. "
                    f"Primeiro use Read para ler exatamente o arquivo `{token_file.name}` (não use Bash para isso). "
                    f"Depois use Bash para executar exatamente `bash {start_script_path.name}`. "
                    f"Depois use Bash para executar exatamente `bash {check_script_path.name}`. "
                    "Responda apenas com o token final."
                ),
                tools="Read,Bash",
                timeout=240,
            )
            assert token in out

        response_tool_names: set[str] = set()
        for entry in recording_logger.entries:
            if entry.get("msg") not in ("tools_in_response", "tools_in_response_retry"):
                continue
            for name in entry.get("tool_call_names") or []:
                if isinstance(name, str):
                    response_tool_names.add(name.lower())
        assert "read" in response_tool_names
        assert "bash" in response_tool_names
    finally:
        token_file.unlink(missing_ok=True)
        start_script_path.unlink(missing_ok=True)
        check_script_path.unlink(missing_ok=True)
        pid_file.unlink(missing_ok=True)
        try:
            if body_file.exists():
                body_file.unlink(missing_ok=True)
        except Exception:
            pass
        try:
            dir_path.rmdir()
        except Exception:
            pass
