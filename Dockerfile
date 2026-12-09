# Imagen de la app (API + chat + dashboard). Usa el modelo sklearn versionado: no reentrena al construir.
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.9 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1

# Dependencias primero (capa cacheada mientras no cambie uv.lock)
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

# Código y artefactos necesarios en ejecución
COPY src ./src
COPY models ./models
COPY reports ./reports
COPY data/contacts.example.json ./data/contacts.example.json
RUN uv sync --locked --no-dev

# Usuario sin privilegios; data/app (SQLite) y logs son los únicos directorios escribibles
RUN useradd --create-home app && mkdir -p data/app logs && chown -R app /app/data /app/logs
USER app

# Valores seguros por defecto: sin LLM ni envíos reales salvo que se configuren
ENV PATH="/app/.venv/bin:$PATH" \
    AI_PROVIDER=mock \
    EXECUTION_MODE=dry_run \
    PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"

# Render (y otros PaaS) indican el puerto en $PORT
CMD ["sh", "-c", "my-assistant serve --host 0.0.0.0 --port ${PORT}"]
