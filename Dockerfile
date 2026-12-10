FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    OLLAMA_BASE_URL=http://host.docker.internal:11434

WORKDIR /app

RUN useradd --create-home --shell /usr/sbin/nologin appuser \
    && chown appuser:appuser /app

COPY pyproject.toml ./

RUN uv pip install --system --no-cache \
        --index-url https://download.pytorch.org/whl/cpu \
        torch \
    && uv pip install --system --no-cache \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r pyproject.toml

COPY --chown=appuser:appuser app.py store_index.py ./
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser templates ./templates
COPY --chown=appuser:appuser static ./static
COPY --chown=appuser:appuser data ./data

USER appuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import os, sys, urllib.request; port = os.getenv('PORT', '8080'); resp = urllib.request.urlopen(f'http://localhost:{port}/health', timeout=3); sys.exit(0 if resp.status == 200 else 1)"]

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-8080} --workers 1 --threads 4 --timeout 120 app:app"]
