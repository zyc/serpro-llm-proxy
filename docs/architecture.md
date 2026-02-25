# Arquitetura

## Objetivo

Traduzir chamadas Anthropic Messages (usadas pelo Claude Code) para o gateway SERPRO LLM OpenAI-compatible.

## Estrutura de código

- `src/anthropic_serpro_llm_proxy/cli.py`
  - Entry point (CLI)
  - Carrega `.env`
  - Monta `ProxyConfig`
  - Inicializa logger e servidor
- `src/anthropic_serpro_llm_proxy/config.py`
  - Leitura de env/CLI
  - Loader simples de `.env`
- `src/anthropic_serpro_llm_proxy/auth.py`
  - `UpstreamAuthProvider`
  - OAuth2 Client Credentials com cache e refresh
  - Fallback opcional para token estático
- `src/anthropic_serpro_llm_proxy/server.py`
  - HTTP server local (`ThreadingHTTPServer`)
  - Endpoints Anthropic-compatible
  - Chamada upstream + retry em `401` com refresh de token
  - Validação de erros de tradução (`400 invalid_request_error`)
- `src/anthropic_serpro_llm_proxy/translator.py`
  - Tradução Anthropic -> OpenAI
  - Tradução OpenAI -> Anthropic
  - Eventos SSE para streaming
  - Estimativa heurística de tokens
  - Preservação de `tool_result.is_error` para melhorar retentativas de tool
- `src/anthropic_serpro_llm_proxy/logging_utils.py`
  - Logger JSON/texto

## Fluxo de autenticação (SERPRO LLM)

1. Proxy recebe request do Claude Code.
2. `server.py` pede Bearer token ao `UpstreamAuthProvider`.
3. `auth.py`:
   - usa token em cache se ainda válido;
   - renova via OAuth2 (`client_credentials`) se expirado ou prestes a expirar;
   - faz fallback para token estático se configurado.
4. Proxy chama o upstream (`/v1/chat/completions` ou `/v1/models`).
5. Se upstream responder `401`, o proxy força refresh e tenta 1 vez novamente.

## Fluxo de tradução

### Request (Claude/Anthropic -> SERPRO/OpenAI)

- `POST /v1/messages` -> `POST /v1/chat/completions`
- `tools` (Anthropic) -> `tools.function` (OpenAI)
- `tool_use` (assistant) -> `tool_calls`
- `tool_result` (user) -> `role=tool`
  - `is_error=true` é preservado no conteúdo com marcador `[tool_error]`
- `image` -> `image_url` (OpenAI multimodal)
- `document`/PDF -> erro explícito `400` (ainda não suportado)

### Response (SERPRO/OpenAI -> Claude/Anthropic)

- `message.content` -> blocos `text`
- `tool_calls` -> blocos `tool_use`
- `finish_reason` -> `stop_reason`
- `usage.prompt_tokens/completion_tokens` -> `usage.input_tokens/output_tokens`

## Considerações de concorrência

- O servidor local é multi-thread (`ThreadingHTTPServer`).
- O cache de token em `auth.py` usa `threading.Lock` para evitar corridas durante refresh.

## Compatibilidade / limitações atuais

- `count_tokens` é heurístico
- Streaming SSE é compatível para os fluxos principais, mas `tool_use` é emitido com `input_json_delta` em chunk único
- PDFs/documentos (`type=document`) ainda não suportados no tradutor atual (erro explícito)
- Compatibilidade avançada de alguns recursos do Claude Code ainda precisa de validação (ver `docs/pending-verification-and-gaps.md`)

## Limite de responsabilidade (Claude Code / permissões / MCP)

- O proxy não controla prompts de permissão do Claude Code.
- Quando o sandbox/local runtime do cliente nega um comando, quem decide pedir aprovação ao usuário é o próprio Claude Code.
- O que o proxy faz para ajudar:
  - preserva erros de tool (`is_error`)
  - injeta instruções para evitar “apologia sem tool call”
  - pode retentar a chamada ao modelo forçando `tool_choice=required` em cenários heurísticos de erro de permissão/sandbox
- MCPs: o proxy transporta o protocolo de tool-calling (schemas, `tool_use`, `tool_result`), mas não participa da execução dos servers MCP.
