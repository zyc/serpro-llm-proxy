# Pendências de Verificação / Gaps

Documento para registrar o que ainda precisa ser verificado, testado, endurecido ou implementado.

## Já validado (baseline)

- OAuth2 Client Credentials (cache + refresh)
- `messages` sync
- `messages` stream (SSE)
- `tools` / `tool_use` / `tool_result` (roundtrip básico)
- `count_tokens` (heurístico)
- e2e real smoke com `gpt-oss-120b` e `mistral-small-3.2-24b-instruct`
- multimodal de imagem (tradução para `image_url`) validado em e2e fake
- erro explícito de PDF/documento não suportado (sem drop silencioso)
- retentativa heurística após `tool_result` com `permission denied`/sandbox (e2e fake)

## Funcionalidades do Claude Code ainda não totalmente verificadas

### Tools específicas do Claude Code

- `Edit`
  - aplicar diffs complexos
  - conflitos / retries de patch
- `Bash`
  - saídas longas
  - streams extensos / truncamento
  - comandos interativos
  - prompts reais de aprovação/elevação no cliente (manual)
- `WebFetch` / `WebSearch` (ou equivalentes no cliente)
  - tool payloads grandes
  - respostas longas/estruturadas
- `Read`/`Write` em arquivos grandes
- chamadas com múltiplas tools na mesma resposta

### MCPs

- discovery de servidores MCP
- listagem de resources/templates
- leitura de resources grandes
- erros de MCP e mapeamento de mensagens
- compatibilidade com `stream-json` (se usada pelo Claude CLI em cenários MCP)
  - Observação: o proxy transporta tool-calling; a execução/UX de MCP é do cliente Claude Code

### Multimodal

- imagens base64 grandes (stress/limites)
- imagens por URL (básico ok; cenários reais ainda pendentes)
- limitações por modelo (ex.: dimensão máxima 1024x1024)
- PDFs / structured PDF (atualmente não suportado no tradutor `chat/completions`; proxy responde 400)

### Fluxos conversacionais complexos

- sessões longas multi-turn com muitos `tool_result`
- chaining de ferramentas (várias rodadas)
- prompts muito grandes / contexto próximo ao limite
- comportamento com `max_tokens` baixo
- interrupções e retomadas (`continue`/`resume`) do Claude Code

## Gaps técnicos/arquiteturais a considerar

- streaming atualmente sintetizado a partir da resposta final (não é passthrough incremental do upstream)
- `count_tokens` ainda é estimado, não exato
- cobertura automatizada para Claude CLI real ainda não está implementada na suíte
- prompts de permissão/sandbox do Claude Code não são controláveis pelo proxy (limite de responsabilidade)
- testes de carga/concurrency ainda ausentes
- timeouts/retries de upstream ainda simples (sem backoff)

## Próximos incrementos sugeridos

1. Adicionar testes automatizados opcionais do Claude CLI (`-p`) com `Read` em dois modelos.
2. Adicionar testes de concorrência (múltiplas requests simultâneas + refresh de token).
3. Avaliar streaming incremental real do upstream (se o gateway suportar).
4. Definir estratégia para suporte a PDF/documento (se o upstream `chat/completions` suportar um formato compatível).
