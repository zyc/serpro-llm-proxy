# Checklist de Regressão

Use este checklist antes de alterar tradução, autenticação, ou comportamento do proxy.

## Configuração / Startup

- `poetry run serpro-anthropic-proxy --help` funciona
- `.env` é carregado automaticamente
- `GET /health` expõe `upstream_auth_mode`

## OAuth2 / Auth

- token é obtido via `SERPRO_LLM_AUTH_URL` (client credentials)
- token é reutilizado enquanto válido
- token é renovado antes do vencimento (`PROXY_OAUTH_REFRESH_SKEW_SECS`)
- `401` do upstream dispara refresh + retry (uma vez)
- fallback com `SERPRO_LLM_ACCESS_TOKEN` continua funcional

## Tradução Anthropic/OpenAI

- `POST /v1/messages` simples (texto) funciona
- `stream=true` gera eventos SSE Anthropic válidos
- `tools` -> `tools.function`
- `tool_use` -> `tool_calls`
- `tool_result` -> `role=tool`
- `tool_result.is_error` é preservado (marcador `[tool_error]`)
- `document`/PDF retorna `400` explícito (sem drop silencioso)
- imagens Anthropic viram `image_url` no payload upstream
- `finish_reason` mapeia corretamente para `stop_reason`

## Sandbox / Permissões (Cliente Claude Code)

- após `tool_result` com erro de permissão/sandbox, o proxy mantém contexto suficiente para o modelo retentar
- com `PROXY_RETRY_TOOL_HALLUCINATION=1`, respostas sem `tool_calls` após erro de permissão podem ser retentadas com `tool_choice=required`
- prompts de aprovação ao usuário continuam sendo responsabilidade do Claude Code (cliente), não do proxy

## Claude Code (smoke)

- `claude -p "Responda apenas OK"` funciona via proxy
- `ANTHROPIC_AUTH_TOKEN` dummy funciona (cliente aceita)
- tool-calling básico (ex.: `Read`) funciona com `gpt-oss-120b`
- tool-calling básico (ex.: `Read`) funciona com `mistral-small-3.2-24b-instruct`

## Modelos / Upstream

- `GET /v1/models` retorna lista do gateway
- `gpt-oss-120b` responde
- `mistral-small-3.2-24b-instruct` responde

## Observabilidade

- logs JSON continuam válidos com `PROXY_LOG_JSON=1`
- modo texto continua utilizável com `--log-text`
- `PROXY_TRACE_TOOLS=1` não quebra requests
