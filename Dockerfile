# syntax=docker/dockerfile:1

# ---- build: install pinned dependencies, build the sample search index ----
FROM python:3.13.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.12.4 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY legal_bot legal_bot
RUN uv sync --frozen --no-dev --no-editable
COPY data data
RUN .venv/bin/legal-bot ingest --report /tmp/ingest-report.json

# ---- runtime: the virtual environment, data and web page only ----
FROM python:3.13.12-slim AS runtime
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    APP_ENV=production \
    HOST=0.0.0.0 \
    PORT=3000
WORKDIR /app
RUN useradd --system --uid 10001 --no-create-home app
COPY --from=build --chown=app:app /app/.venv .venv
COPY --from=build --chown=app:app /app/data data
COPY --chown=app:app web web
# Runs as an unprivileged user; the index and data are read-only at runtime.
USER app
EXPOSE 3000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:3000/ready', timeout=4).status == 200 else 1)"]
CMD ["legal-bot", "serve"]
