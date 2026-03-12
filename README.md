# SERPRO LLM Proxy

Proxy local que expõe endpoints compatíveis com Anthropic (`/v1/messages`) e OpenAI (`/v1/chat/completions`) e encaminha para o gateway SERPRO LLM, permitindo uso com Claude Code e clientes OpenAI-compatible.

## Status

- OAuth2 Client Credentials para SERPRO LLM com cache e renovação automática de token
- Compatibilidade Anthropic básica (`messages`, `count_tokens`, streaming SSE, `tools/tool_use/tool_result`)
- Endpoint OpenAI nativo (`/v1/chat/completions`) com pass-through (sem tradução, apenas gerenciamento de token OAuth2)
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
cd ~/dev/serpro/serpro_llm_proxy
poetry install --with dev
cp .env.example .env  # ajuste com suas credenciais reais
poetry run serpro-llm-proxy
```

## Quickstart (Docker)

### Com Docker Compose (recomendado)

```bash
cp .env.example .env  # ajuste com suas credenciais reais
docker compose up --build
```

Para rodar em background:

```bash
docker compose up -d --build
```

### Com Docker direto

```bash
# 1. Configurar credenciais
cp .env.example .env  # ajuste com suas credenciais reais

# 2. Criar a imagem
docker build -t serpro-llm-proxy .

# 3. Rodar o container
docker run -p 8787:8787 --env-file .env serpro-llm-proxy

# Ou em background (detached):
docker run -d --name serpro-proxy -p 8787:8787 --env-file .env serpro-llm-proxy
```

### Operações comuns

```bash
# Verificar se está funcionando
curl http://127.0.0.1:8787/health

# Ver logs (Docker Compose)
docker compose logs -f

# Ver logs (Docker direto)
docker logs -f serpro-proxy

# Parar (Docker Compose)
docker compose down

# Parar (Docker direto)
docker stop serpro-proxy && docker rm serpro-proxy

# Reconstruir após mudanças no código
docker compose up -d --build
# ou
docker build -t serpro-llm-proxy . && docker run -d --name serpro-proxy -p 8787:8787 --env-file .env serpro-llm-proxy
```

O proxy estará disponível em `http://127.0.0.1:8787`.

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

## Uso com Clientes

O proxy suporta clientes Anthropic (Claude Code) e OpenAI-compatible. As variáveis abaixo são do **cliente**, não do proxy.

### Claude Code (API Anthropic)

```bash
ANTHROPIC_BASE_URL="http://127.0.0.1:8787" \
ANTHROPIC_AUTH_TOKEN="dummy" \
claude --model gpt-oss-120b
```

### Clientes OpenAI-compatible (Python, curl, etc.)

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8787/v1"
export OPENAI_API_KEY="dummy"
```

Exemplo com Python:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="dummy")
response = client.chat.completions.create(
    model="gpt-oss-120b",
    messages=[{"role": "user", "content": "Olá!"}]
)
```

Exemplo com curl:

```bash
curl http://127.0.0.1:8787/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-oss-120b", "messages": [{"role": "user", "content": "Olá!"}]}'
```

### Notas

- O proxy gerencia OAuth2 automaticamente; o token do cliente (`ANTHROPIC_AUTH_TOKEN`, `OPENAI_API_KEY`) pode ser qualquer valor.
- Se `PROXY_LOCAL_API_KEY` estiver configurada, o proxy valida o token do cliente contra esse valor.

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
src/serpro_llm_proxy/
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

## Variáveis de Ambiente

### Variáveis do Proxy (servidor)

**Upstream SERPRO:**

| Variável | Descrição |
|----------|-----------|
| `SERPRO_LLM_BASE_URL` | URL base do gateway SERPRO LLM |
| `SERPRO_LLM_AUTH_URL` | URL do endpoint OAuth2 token |
| `SERPRO_LLM_CLIENT_ID` | Client ID para OAuth2 |
| `SERPRO_LLM_CLIENT_SECRET` | Client Secret para OAuth2 |
| `SERPRO_LLM_ACCESS_TOKEN` | Token estático (fallback, se não usar OAuth2) |

**Configuração do proxy:**

| Variável | Default | Descrição |
|----------|---------|-----------|
| `PROXY_HOST` | `127.0.0.1` | Host para bind do servidor |
| `PROXY_PORT` | `8787` | Porta do servidor |
| `PROXY_LOCAL_API_KEY` | - | Se definida, valida token do cliente |
| `PROXY_UPSTREAM_TIMEOUT` | `180` | Timeout em segundos para upstream |
| `PROXY_OAUTH_REFRESH_SKEW_SECS` | `30` | Antecedência para renovar token OAuth2 |
| `PROXY_TOKENIZER_MODE` | `model-aware` | Modo de contagem de tokens (`model-aware`, `heuristic`) |
| `PROXY_DEBUG` | - | Ativa logs de debug |
| `PROXY_LOG_JSON` | - | Logs em formato JSON |
| `PROXY_TRACE_TOOLS` | - | Log detalhado de tool calls |
| `PROXY_FORCE_TOOL_CHOICE` | - | Força `tool_choice` (ex: `required`) |
| `PROXY_RETRY_TOOL_HALLUCINATION` | - | Retenta quando modelo para de chamar tools após erro |
| `PROXY_INJECT_TOOL_DISCIPLINE` | - | Injeta instruções de disciplina de tools |

### Variáveis do Cliente (não são do proxy)

Estas variáveis são usadas pelos **clientes** para se conectar ao proxy:

| Cliente | Variável | Valor |
|---------|----------|-------|
| Claude Code | `ANTHROPIC_BASE_URL` | `http://127.0.0.1:8787` |
| Claude Code | `ANTHROPIC_AUTH_TOKEN` | qualquer valor (ex: `dummy`) |
| OpenAI SDK | `OPENAI_BASE_URL` | `http://127.0.0.1:8787/v1` |
| OpenAI SDK | `OPENAI_API_KEY` | qualquer valor (ex: `dummy`) |

**Nota:** O proxy ignora o token do cliente, exceto se `PROXY_LOCAL_API_KEY` estiver configurada.

## Endpoints suportados

### Anthropic API (com tradução Anthropic → OpenAI)

- `POST /v1/messages` (com `stream`) - traduz para `/v1/chat/completions` do upstream
- `POST /v1/messages/count_tokens` - estimativa heurística de tokens

### OpenAI API (pass-through, sem tradução)

- `POST /v1/chat/completions` - passa direto para o upstream, apenas aplica token OAuth2

### Utilitários

- `POST /api/event_logging/batch` (noop/200)
- `GET /health`
- `GET /v1/models`

**Nota:** O endpoint OpenAI `/v1/chat/completions` permite que clientes OpenAI-compatible usem o proxy diretamente, sem tradução de protocolo - apenas com gerenciamento de credenciais OAuth2.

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
