# Continuidade - Proxy Anthropic -> SERPRO LLM

## Objetivo

Permitir uso do `Claude Code` contra o gateway SERPRO LLM (OpenAI-compatible) via um proxy local que expõe endpoints Anthropic-compatible (`/v1/messages`).

## Contexto do problema original

- O gateway SERPRO (`https://api-serprollm.ni.estaleiro.serpro.gov.br/gateway`) responde em formato **OpenAI-compatible**.
- `Claude Code` usa API **Anthropic Messages** (`/v1/messages`).
- Tentativa direta com `ANTHROPIC_BASE_URL` apontando para o gateway resultou em `404 Resource not found`.

## Diagnóstico confirmado

- `GET /gateway/v1/models` com `Authorization: Bearer` => `200`
- `POST /gateway/v1/chat/completions` => `200`
- `POST /gateway/v1/messages` => `404`

Conclusão: precisava de proxy de tradução Anthropic -> OpenAI.

## Estrutura atual do projeto

- `proxy.py`: entrypoint/CLI fino
- `config.py`: configuração via env + CLI args
- `logging_utils.py`: logger estruturado (JSON/texto)
- `translator.py`: tradução Anthropic <-> OpenAI, token count heurístico, heurísticas de tools
- `server.py`: servidor HTTP, handler, integração upstream
- `README.md`: instruções de uso
- `pyproject.toml`: pacote/CLI `serpro-anthropic-proxy`

## Funcionalidades implementadas

- `POST /v1/messages` (Anthropic) -> `POST /v1/chat/completions` (OpenAI)
- `POST /v1/messages/count_tokens` (estimativa heurística)
- `POST /api/event_logging/batch` => `200` (noop)
- `GET /health`
- `GET /v1/models` (proxy para upstream)
- Streaming SSE Anthropic básico (inclui `tool_use` com `input_json_delta`)
- Tradução `tools` / `tool_use` / `tool_result`
- Multimodal básico (`image` base64/url -> `image_url`)
- Validação opcional de chave local (`PROXY_LOCAL_API_KEY`)
- Logs estruturados JSON
- CLI (`serpro-anthropic-proxy`)

## Melhorias recentes para tool-calling

Foram adicionadas opções para reduzir respostas "simuladas" em vez de uso real de ferramentas:

- `PROXY_TRACE_TOOLS=1`
  - loga tools recebidas e se o modelo retornou `tool_calls`
- `PROXY_FORCE_TOOL_CHOICE=required`
  - força `tool_choice` no upstream quando houver tools
- `PROXY_RETRY_TOOL_HALLUCINATION=1`
  - retry automático se o modelo responder texto indicando "simulação" / "sem acesso" apesar de haver tools
- `PROXY_INJECT_TOOL_DISCIPLINE=1` (default)
  - injeta system prompt curto reforçando uso de tools

## Modelos SERPRO LLM testados (tool calling)

LLMs disponíveis:
- `deepseek-r1-distill-qwen-14b`
- `gemma-3-12b-it`
- `gpt-oss-120b`
- `mistral-small-3.2-24b-instruct`

Resultados observados:
- `mistral-small-3.2-24b-instruct`: melhor comportamento geral em tool-calling
- `gpt-oss-120b`: também chama tools, mas às vezes insiste em mais chamadas em vez de responder
- `deepseek-r1-distill-qwen-14b`: erro no gateway com `tool_choice:auto`
- `gemma-3-12b-it`: erro no gateway com `tool_choice:auto`

## Comandos úteis (execução)

### Subir proxy (modo debug com melhorias de tools)

```bash
cd ~/dev/serpro/anthropic_serpro_llm_proxy

OPENAI_BASE_URL="https://api-serprollm.ni.estaleiro.serpro.gov.br/gateway" \
OPENAI_API_KEY="<TOKEN_REAL>" \
PROXY_PORT=8787 \
PROXY_DEBUG=1 \
PROXY_TRACE_TOOLS=1 \
PROXY_FORCE_TOOL_CHOICE=required \
PROXY_RETRY_TOOL_HALLUCINATION=1 \
python3 proxy.py
```

### Usar com Claude Code

```bash
ANTHROPIC_BASE_URL="http://127.0.0.1:8787" \
ANTHROPIC_AUTH_TOKEN="qualquer-coisa" \
claude --model mistral-small-3.2-24b-instruct
```

## Problema atual reportado pelo usuário

Ao subir o proxy na porta `8787`, ocorreu:

- `OSError: [Errno 48] Address already in use`

Provável causa:
- existe processo antigo escutando na `8787` (instância anterior do proxy ou outro serviço local)

Comandos para resolver:

```bash
lsof -nP -iTCP:8787 -sTCP:LISTEN
kill <PID>
```

Atalho:

```bash
kill $(lsof -t -iTCP:8787 -sTCP:LISTEN)
```

## Observações importantes

- O valor `OPENAI_API_KEY` precisa ser o token real (não usar string literal `"SEU_TOKEN"`).
- Se o modelo não emitir tool call, o `Claude Code` não consegue pedir permissão ao usuário para executar comandos. Nesse caso o problema é comportamental do modelo (e não só do proxy), daí as heurísticas acima.

## Próximos passos sugeridos

1. Rodar o proxy com `PROXY_TRACE_TOOLS=1` e reproduzir prompts problemáticos (`ls -la`, notícias).
2. Coletar logs `tools_in_request` e `tools_in_response` para verificar se o Claude enviou tools e se o modelo retornou `tool_calls`.
3. Se ainda falhar, ajustar heurísticas de retry/tool discipline ou estratégia por modelo.
