# grounded-rag API image. See "Run with Docker" in the README.
# Base images are pinned by version and digest, so they cannot change underneath a build.

# ---- build: install the locked dependencies and download the embedding model ----
FROM python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.12@sha256:9a080616fc96583cc7014041433121eec66b0e00d255a25b4d9ba81397716fbb /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app

# Dependencies first (cached while uv.lock is unchanged). uv checks every package hash from the lockfile.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --extra anthropic --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --extra anthropic --no-editable

# Bake the model into the image so the API never needs to reach Hugging Face at runtime.
ENV FASTEMBED_CACHE_PATH=/opt/fastembed ORT_DISABLE_TELEMETRY=1
RUN /app/.venv/bin/python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')" \
    && chmod -R a+rX /opt/fastembed  # some cache files are created root-only; the app runs as uid 10001

# ---- runtime: only the virtualenv, the model and the scripts; no uv, no build tools, no root ----
FROM python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
RUN useradd --create-home --uid 10001 rag
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed HF_HUB_OFFLINE=1 ORT_DISABLE_TELEMETRY=1 \
    RAG_DATA_DIR=/data
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY --from=build /opt/fastembed /opt/fastembed
COPY scripts ./scripts
COPY evals ./evals
RUN mkdir /data && chown rag:rag /data
USER rag
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
CMD ["uvicorn", "grounded_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
