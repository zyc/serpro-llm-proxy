# Testes

## Objetivos

- Cobrir conversões e regras internas (unitários)
- Cobrir comportamento integrado do proxy (e2e local)
- Validar regressões contra upstream real do SERPRO (e2e real opcional)

## Tipos de teste

### Unitários (`tests/unit`)

Cobrem:

- parsing/aliases de env e `.env`
- cache/refresh do provedor OAuth2
- traduções Anthropic/OpenAI e eventos SSE
- multimodal de imagens (tradução para `image_url`)
- erro explícito para `document`/PDF não suportado
- detecção de `tool_result` com erro de permissão/sandbox

Comando:

```bash
poetry run pytest tests/unit
```

### E2E local com upstream falso (`tests/e2e/test_proxy_fake_upstream.py`)

Cobrem:

- `GET /health`
- `GET /v1/models`
- obtenção de token OAuth2
- refresh por expiração
- retry em `401` com refresh
- streaming SSE
- roundtrip `tool_use` / `tool_result`
- multimodal (imagens) -> payload OpenAI `image_url`
- erro explícito de PDF/documento não suportado (`400`)
- fluxo multi-turn mais longo com erro de tool preservado
- retentativa heurística após `permission denied` / sandbox

Não dependem da rede do SERPRO.

Comando:

```bash
poetry run pytest tests/e2e/test_proxy_fake_upstream.py -m e2e
```

### E2E real opcional (`tests/e2e/test_proxy_real_upstream.py`)

Usa `tests/env/.env.test.e2e` e, por padrão, reutiliza credenciais do `.env`.

Arquivo de controle:

- `tests/env/.env.test.e2e`
  - `PROXY_TEST_REAL_UPSTREAM=0` (default, não roda)
  - `PROXY_TEST_SOURCE_ENV_FILE=.env`
  - `PROXY_TEST_REAL_MODELS=...`

Comando:

```bash
PROXY_TEST_REAL_UPSTREAM=1 \
poetry run pytest tests/e2e/test_proxy_real_upstream.py -m real_upstream
```

### Regressão opcional com Claude CLI (`tests/e2e/test_claude_cli_real.py`)

Cobrem (contra upstream real, via proxy):

- `claude -p` com tool `Read`
- `claude -p` com tool `Bash`
- `claude -p --permission-mode plan` (smoke de compatibilidade)
- modelos listados em `PROXY_TEST_REAL_MODELS`

Comando:

```bash
PROXY_TEST_CLAUDE_CLI=1 \
poetry run pytest tests/e2e/test_claude_cli_real.py -m claude_cli
```

Observação:

- Testes `real_upstream` e `claude_cli` ficam `deselected` por padrão (não `skip`) na suíte normal.

## Observações do ambiente desta refatoração

- Em sandboxes restritos, testes e2e podem falhar ao abrir sockets locais (`PermissionError`)
- Nesses casos, é necessário executar com permissão para bind em `127.0.0.1`

## Recomendações de CI

- Rodar sempre: unitários + e2e fake
- Rodar sempre: `ruff` + `mypy`
- Rodar e2e real:
  - manualmente, ou
  - em job protegido com segredos (`SERPRO_LLM_*`) e acesso à rede/VPN
- Rodar `claude_cli`:
  - job manual
  - preferencialmente em runner `self-hosted` com `claude` CLI autenticado

## Futuras extensões de teste (sugeridas)

- Testes de Claude CLI automatizados (smoke + tool-calling real)
- Testes de Claude CLI para `WebFetch` (dependem da disponibilidade/estabilidade da tool no cliente)
- Testes manuais/guiados de prompts de permissão do Claude Code (cliente interativo)
- Casos multimodais (imagens)
- Casos com PDFs/structured input
- Fluxos multi-turn longos com muitas ferramentas
- Testes de carga/concorrência com maior volume (atualmente há cobertura básica)
