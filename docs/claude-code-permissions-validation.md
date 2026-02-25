# Validação Manual de Permissões/Elevação no Claude Code

Este roteiro valida o que o proxy **não controla diretamente**: prompts de permissão/elevação do cliente Claude Code quando uma tool falha por sandbox/permissão.

## Objetivo

Verificar manualmente que, após um erro de ferramenta (ex.: `Bash` com sandbox), o fluxo continua utilizável:

- Claude Code pede permissão ao usuário (quando aplicável)
- após negar/permitir, o modelo continua o raciocínio e emite novas tool calls
- o proxy preserva contexto de erro (`tool_result.is_error`) e não degrada o fluxo

## Pré-requisitos

- proxy rodando com:
  - `PROXY_RETRY_TOOL_HALLUCINATION=1`
  - (opcional) `PROXY_TRACE_TOOLS=1`
- Claude Code apontando para o proxy:
  - `ANTHROPIC_BASE_URL=http://127.0.0.1:8787`
  - `ANTHROPIC_AUTH_TOKEN=dummy`
- Modelo com bom tool-calling (`gpt-oss-120b` ou `mistral-small-3.2-24b-instruct`)

## Cenário 1: Bash com possível negação

1. Inicie `claude` sem bypass de permissões.
2. Peça uma ação que use `Bash` (ex.: listar diretório restrito ou comando que normalmente requer aprovação).
3. Quando o cliente pedir autorização:
   - negue a primeira vez (para forçar erro)
4. Observe:
   - o cliente registra falha da tool
   - o modelo não deve “encerrar” somente com desculpa genérica (idealmente tenta outra abordagem/tool)
5. Se o modelo não retentar tool:
   - confirme se `PROXY_RETRY_TOOL_HALLUCINATION=1` está ativo
   - verifique logs (`retry_tool_hallucination`)

## Cenário 2: Permitir na segunda tentativa (retentiva)

1. Repetir o cenário anterior.
2. Na próxima solicitação de permissão, autorize.
3. Confirmar:
   - nova `tool_use` é emitida
   - `tool_result` volta ao modelo
   - resposta final é produzida

## Cenário 3: WebFetch (se disponível no cliente)

1. Solicitar consulta simples na web.
2. Se o cliente pedir permissão/rede, testar negar/permitir.
3. Confirmar o mesmo padrão de continuidade do fluxo.

## O que verificar nos logs do proxy

- `request` com `has_tools=true`
- `response` e `stop_reason`
- `retry_tool_hallucination` após erro de permissão/sandbox (quando aplicável)

## Limite de responsabilidade (importante)

- O prompt de permissão ao usuário é responsabilidade do Claude Code (cliente).
- O proxy não “abre” nem “força” esse prompt.
- O proxy ajuda preservando o contexto de erro e forçando retentativa do modelo em cenários heurísticos.
