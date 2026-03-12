"""Configuration handling for the Anthropic SERPRO LLM proxy."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.lower() in ("1", "true", "yes", "on")


def _env_bool_default_true(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.lower() in ("1", "true", "yes", "on")


def _parse_dotenv_line(line: str) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if stripped.startswith("export "):
        stripped = stripped[len("export ") :].strip()
    if "=" not in stripped:
        return None
    key, value = stripped.split("=", 1)
    key = key.strip()
    value = value.strip()
    if not key:
        return None
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        value = value[1:-1]
    return key, value


def _normalize_upstream_base_url(value: str | None) -> str:
    base = (value or "").strip().rstrip("/")
    if not base:
        return ""
    for suffix in ("/v1/chat/completions", "/v1/models", "/v1"):
        if base.endswith(suffix):
            return base[: -len(suffix)].rstrip("/")
    return base


def _normalize_tokenizer_mode(value: str | None) -> str:
    mode = (value or "model-aware").strip().lower().replace("_", "-")
    if mode in ("heuristic", "model-aware"):
        return mode
    return "model-aware"


def load_dotenv_if_present(path: str | None = None, *, override: bool = False) -> str | None:
    """Load env vars from a dotenv file if it exists and return the path used."""
    env_path = Path(path or os.environ.get("PROXY_ENV_FILE") or ".env")
    if not env_path.is_file():
        return None
    for line in env_path.read_text(encoding="utf-8").splitlines():
        parsed = _parse_dotenv_line(line)
        if not parsed:
            continue
        key, value = parsed
        if override or key not in os.environ:
            os.environ[key] = value
    return str(env_path)


@dataclass
class ProxyConfig:  # pylint: disable=too-many-instance-attributes
    """Runtime configuration for the local proxy process."""
    upstream_base: str
    upstream_key: str
    upstream_auth_url: str
    upstream_client_id: str
    upstream_client_secret: str
    upstream_oauth_refresh_skew_secs: int
    host: str
    port: int
    debug: bool
    local_api_key: str | None
    log_json: bool
    upstream_timeout_secs: int
    tokenizer_mode: str
    trace_tools: bool
    force_tool_choice: str
    retry_tool_hallucination: bool
    inject_tool_discipline: bool

    def __post_init__(self):
        """Normalize derived values after dataclass initialization."""
        self.upstream_base = _normalize_upstream_base_url(self.upstream_base)
        self.upstream_auth_url = (self.upstream_auth_url or "").rstrip("/")
        self.tokenizer_mode = _normalize_tokenizer_mode(self.tokenizer_mode)

    @classmethod
    def from_env(cls) -> "ProxyConfig":
        """Build configuration from process environment variables."""
        return cls(
            upstream_base=os.environ.get("SERPRO_LLM_BASE_URL") or "",
            upstream_key=(os.environ.get("SERPRO_LLM_ACCESS_TOKEN") or ""),
            upstream_auth_url=os.environ.get("SERPRO_LLM_AUTH_URL") or "",
            upstream_client_id=os.environ.get("SERPRO_LLM_CLIENT_ID", ""),
            upstream_client_secret=os.environ.get("SERPRO_LLM_CLIENT_SECRET", ""),
            upstream_oauth_refresh_skew_secs=int(os.environ.get("PROXY_OAUTH_REFRESH_SKEW_SECS", "30")),
            host=os.environ.get("PROXY_HOST", "127.0.0.1"),
            port=int(os.environ.get("PROXY_PORT", "8787")),
            debug=_env_bool("PROXY_DEBUG"),
            local_api_key=os.environ.get("PROXY_LOCAL_API_KEY"),
            log_json=_env_bool_default_true("PROXY_LOG_JSON", True),
            upstream_timeout_secs=int(os.environ.get("PROXY_UPSTREAM_TIMEOUT", "180")),
            tokenizer_mode=_normalize_tokenizer_mode(os.environ.get("PROXY_TOKENIZER_MODE", "model-aware")),
            trace_tools=_env_bool("PROXY_TRACE_TOOLS"),
            force_tool_choice=os.environ.get("PROXY_FORCE_TOOL_CHOICE", "").strip().lower(),
            retry_tool_hallucination=_env_bool("PROXY_RETRY_TOOL_HALLUCINATION"),
            inject_tool_discipline=_env_bool_default_true("PROXY_INJECT_TOOL_DISCIPLINE", True),
        )

    def has_static_upstream_token(self) -> bool:
        """Return whether a static bearer token is configured."""
        return bool(self.upstream_key)

    def has_upstream_oauth(self) -> bool:
        """Return whether OAuth2 client-credentials settings are configured."""
        return bool(self.upstream_auth_url and self.upstream_client_id and self.upstream_client_secret)

    def has_upstream_auth(self) -> bool:
        """Return whether any upstream authentication method is configured."""
        return self.has_static_upstream_token() or self.has_upstream_oauth()


def build_arg_parser(defaults: ProxyConfig) -> argparse.ArgumentParser:
    """Create the CLI argument parser using environment-derived defaults."""
    parser = argparse.ArgumentParser(
        description="Proxy local Anthropic -> OpenAI para usar Claude Code com gateway SERPRO LLM"
    )
    parser.add_argument("--host", default=defaults.host)
    parser.add_argument("--port", type=int, default=defaults.port)
    parser.add_argument("--serpro-llm-base-url", dest="upstream_base", default=defaults.upstream_base)
    parser.add_argument(
        "--serpro-llm-access-token",
        dest="upstream_key",
        default=defaults.upstream_key,
        help="Token Bearer estático para o upstream (opcional se OAuth2 client credentials estiver configurado)",
    )
    parser.add_argument("--serpro-llm-auth-url", dest="upstream_auth_url", default=defaults.upstream_auth_url)
    parser.add_argument("--serpro-llm-client-id", dest="upstream_client_id", default=defaults.upstream_client_id)
    parser.add_argument(
        "--serpro-llm-client-secret",
        dest="upstream_client_secret",
        default=defaults.upstream_client_secret,
    )
    parser.add_argument(
        "--oauth-refresh-skew-secs",
        dest="upstream_oauth_refresh_skew_secs",
        type=int,
        default=defaults.upstream_oauth_refresh_skew_secs,
        help="Antecipação (segundos) para renovar token OAuth2 antes do vencimento",
    )
    parser.add_argument("--local-api-key", default=defaults.local_api_key)
    parser.add_argument("--debug", action="store_true", default=defaults.debug)
    parser.add_argument("--log-text", action="store_true", help="Desativa logs JSON e usa texto")
    parser.add_argument("--upstream-timeout", type=int, default=defaults.upstream_timeout_secs)
    parser.add_argument(
        "--tokenizer-mode",
        default=defaults.tokenizer_mode,
        choices=["heuristic", "model-aware", "model_aware"],
    )
    parser.add_argument("--trace-tools", action="store_true", default=defaults.trace_tools)
    parser.add_argument(
        "--force-tool-choice",
        default=defaults.force_tool_choice,
        choices=["", "auto", "required", "none"],
    )
    parser.add_argument(
        "--retry-tool-hallucination",
        action="store_true",
        default=defaults.retry_tool_hallucination,
    )
    parser.add_argument(
        "--no-tool-discipline",
        action="store_true",
        help="Não injeta system prompt reforçando uso de tools",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> ProxyConfig:
    """Build the final runtime configuration from parsed CLI arguments."""
    return ProxyConfig(
        upstream_base=args.upstream_base or "",
        upstream_key=args.upstream_key or "",
        upstream_auth_url=args.upstream_auth_url or "",
        upstream_client_id=args.upstream_client_id or "",
        upstream_client_secret=args.upstream_client_secret or "",
        upstream_oauth_refresh_skew_secs=max(0, int(args.upstream_oauth_refresh_skew_secs)),
        host=args.host,
        port=args.port,
        debug=bool(args.debug),
        local_api_key=args.local_api_key,
        log_json=not bool(args.log_text),
        upstream_timeout_secs=int(args.upstream_timeout),
        tokenizer_mode=_normalize_tokenizer_mode(args.tokenizer_mode),
        trace_tools=bool(args.trace_tools),
        force_tool_choice=(args.force_tool_choice or "").strip().lower(),
        retry_tool_hallucination=bool(args.retry_tool_hallucination),
        inject_tool_discipline=not bool(args.no_tool_discipline),
    )
