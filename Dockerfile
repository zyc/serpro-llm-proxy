FROM python:3.12-slim

WORKDIR /app

# Instalar Poetry
RUN pip install --no-cache-dir poetry==1.8.4

# Copiar arquivos de dependências primeiro (cache layer)
COPY pyproject.toml poetry.lock ./

# Instalar dependências (sem dev, sem criar virtualenv, sem instalar o projeto)
RUN poetry config virtualenvs.create false \
    && poetry install --only main --no-root --no-interaction --no-ansi

# Copiar código fonte
COPY src/ ./src/

# Variáveis de ambiente padrão
ENV PROXY_HOST=0.0.0.0
ENV PROXY_PORT=8787
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src

EXPOSE 8787

CMD ["python", "-m", "serpro_llm_proxy"]
