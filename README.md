# Anthropic -> SERPRO LLM Proxy

Proxy local que expõe endpoints compatíveis com Anthropic (`/v1/messages`) e encaminha para o gateway SERPRO LLM (OpenAI-compatible, `/v1/chat/completions`), permitindo uso com Claude Code.

## Status

- OAuth2 Client Credentials para SERPRO LLM com cache e renovação automática de token
- Compatibilidade Anthropic básica (`messages`, `count_tokens`, streaming SSE, `tools/tool_use/tool_result`)
- Preservação de `tool_result.is_error` (mapeado em `role=tool` com marcador de erro)
- Retentativa heurística quando há erro de permissão/sandbox e o modelo deixa de emitir `tool_calls`
- Estrutura em pacote Python (`src/`) com `Poetry`
- Testes unitários + e2e local (fake upstream) + e2e real opcional
- Suíte opcional de regressão com `claude` CLI real (`Read`/`Bash`) via proxy
- Suíte opcional de regressão com `claude` CLI real em `--permission-mode plan`

## Requisitos

- `python >= 3.10`
- `poetry` (recomendado para dev/testes)
- Acesso à rede/VPN do SERPRO para uso real

## Quickstart (Poetry)

```bash
cd ~/dev/serpro/anthropic_serpro_llm_proxy
poetry install --with dev
cp .env.example .env  # ajuste com suas credenciais reais
poetry run serpro-anthropic-proxy
```

## Configuração (`.env`)

O proxy carrega automaticamente `.env` (ou `PROXY_ENV_FILE`).

Exemplo:

```bash
SERPRO_LLM_BASE_URL="https://api-serprollm.ni.estaleiro.serpro.gov.br/gateway"
SERPRO_LLM_AUTH_URL="https://api-serprollm.ni.estaleiro.serpro.gov.br/oauth2/token"
SERPRO_LLM_CLIENT_ID="<SEU_CLIENT_ID>"
SERPRO_LLM_CLIENT_SECRET="<SEU_CLIENT_SECRET>"
PROXY_PORT=8787
```

## Uso com Claude Code

```bash
ANTHROPIC_BASE_URL="http://127.0.0.1:8787" \
ANTHROPIC_AUTH_TOKEN="dummy" \
claude --model gpt-oss-120b
```

Notas:

- O proxy não precisa de token estático quando `SERPRO_LLM_AUTH_URL`, `SERPRO_LLM_CLIENT_ID` e `SERPRO_LLM_CLIENT_SECRET` estão configurados.
- O `claude` CLI ainda costuma exigir `ANTHROPIC_AUTH_TOKEN` localmente; pode ser dummy.
- O proxy ignora esse token, exceto se `PROXY_LOCAL_API_KEY` estiver configurada.

## Garantias e Limites (Importante)

O proxy consegue garantir e testar:

- compatibilidade de protocolo HTTP/SSE Anthropic <-> OpenAI-compatible
- tradução de `tools`, `tool_use`, `tool_result`
- preservação de erros de tool (`is_error`) para o modelo
- retentativa no proxy em casos de resposta sem `tool_calls` após erro de permissão/sandbox (heurística)

O proxy não consegue, sozinho, garantir:

- que um modelo específico sempre escolherá a tool correta (`Edit`, `Bash`, `WebFetch`, etc.)
- que o Claude Code sempre solicitará permissão ao usuário (isso é comportamento do cliente Claude Code)
- execução/semântica de MCP servers (o proxy só vê `tools/tool_use/tool_result`, não o runtime MCP interno do cliente)

Suporte a `plan mode`:

- o proxy é agnóstico ao `permission mode` do Claude Code (transporta o mesmo protocolo Anthropic)
- foi adicionada regressão opcional com `claude --permission-mode plan` via proxy para validar compatibilidade ponta a ponta

Para reduzir regressões, o projeto inclui testes e checklist em `docs/`.

## Testes

Instalar dependências:

```bash
poetry install --with dev
```

Rodar unitários + e2e local (fake upstream, sem depender do SERPRO):

```bash
poetry run pytest tests/unit tests/e2e/test_proxy_fake_upstream.py
```

Rodar e2e real usando `tests/env/.env.test.e2e` (reutiliza `.env` por padrão):

```bash
PROXY_TEST_REAL_UPSTREAM=1 \
poetry run pytest tests/e2e/test_proxy_real_upstream.py -m real_upstream
```

Rodar regressão opcional com `claude` CLI real (via proxy + SERPRO):

```bash
PROXY_TEST_CLAUDE_CLI=1 \
poetry run pytest tests/e2e/test_claude_cli_real.py -m claude_cli
```

Por padrão, testes marcados `real_upstream` e `claude_cli` ficam `deselected` (não executados) na suíte padrão. Isso evita `skip` e mantém a suíte local determinística.

Inclui:

- `Read` / `Bash` smoke
- `--permission-mode plan` smoke

## Qualidade (Lint/Tipos)

```bash
poetry run ruff check .
poetry run mypy
```

## CI

Workflow: `.github/workflows/ci.yml`

- `checks` (push/PR): `ruff` + `mypy` + suíte padrão (`pytest`)
- `real-upstream-e2e` (manual): usa segredos `SERPRO_LLM_*`
- `claude-cli-e2e` (manual, runner `self-hosted`): usa `claude` CLI real + segredos `SERPRO_LLM_*`

## Estrutura do projeto

```text
src/anthropic_serpro_llm_proxy/
  cli.py
  config.py
  auth.py
  server.py
  translator.py
  logging_utils.py
tests/
  unit/
  e2e/
  env/
docs/
.env.example
pyproject.toml          # Poetry
poetry.lock
```

## Variáveis úteis

- `SERPRO_LLM_BASE_URL`
- `SERPRO_LLM_AUTH_URL`
- `SERPRO_LLM_CLIENT_ID`
- `SERPRO_LLM_CLIENT_SECRET`
- `SERPRO_LLM_ACCESS_TOKEN` (fallback/manual)
- `PROXY_OAUTH_REFRESH_SKEW_SECS` (default `30`)
- `PROXY_LOCAL_API_KEY`
- `PROXY_HOST` (default `127.0.0.1`)
- `PROXY_PORT` (default `8787`)
- `PROXY_DEBUG=1`
- `PROXY_LOG_JSON=1`
- `PROXY_UPSTREAM_TIMEOUT` (default `180`)
- `PROXY_TOKENIZER_MODE` (default `model-aware`; opções: `model-aware`, `heuristic`)
- `PROXY_TRACE_TOOLS=1`
- `PROXY_FORCE_TOOL_CHOICE=required`
- `PROXY_RETRY_TOOL_HALLUCINATION=1`
  - também ajuda em cenários onde houve `tool_result` com erro de permissão/sandbox e o modelo parou de chamar tools
- `PROXY_INJECT_TOOL_DISCIPLINE=1`

## Endpoints suportados

- `POST /v1/messages` (com `stream`)
- `POST /v1/messages/count_tokens`
- `POST /api/event_logging/batch` (noop/200)
- `GET /health`
- `GET /v1/models`

## Comportamento atual para PDFs/Documentos

- Blocos Anthropic `document` (ex.: PDF) ainda não são traduzidos para o upstream `chat/completions`.
- O proxy retorna `400 invalid_request_error` explicitamente (não descarta silenciosamente).
- Ver status e plano em `docs/pending-verification-and-gaps.md`.

## Documentação detalhada

- `docs/architecture.md` (arquitetura e fluxo de autenticação/tradução)
- `docs/testing.md` (estratégia, como rodar, e2e real/opcional)
- `docs/claude-code-permissions-validation.md` (roteiro manual para validar prompts de permissão/elevação no cliente)
- `docs/regression-checklist.md` (checklist para evitar regressões)
- `docs/pending-verification-and-gaps.md` (funcionalidades ainda não verificadas/implementadas)
