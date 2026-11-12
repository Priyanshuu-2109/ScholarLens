# syntax=docker/dockerfile:1.7
# Multi-stage build: dependencies are installed into a venv in the builder stage and copied
# into a slim runtime image. CPU-only torch (the LLM runs in Ollama outside the container).

# ---------------------------------------------------------------- builder
FROM python:3.11-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
# Pinned, exported from uv.lock (`uv export --no-dev`); torch resolves to the +cpu wheel.
COPY deploy/requirements.txt /tmp/requirements.txt
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/requirements.txt
COPY pyproject.toml README.md /src/
COPY src /src/src
RUN pip install --no-deps /src

# ---------------------------------------------------------------- runtime
FROM python:3.11-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app
COPY --from=builder /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    SCHOLARLENS_ROOT=/app \
    HF_HOME=/home/app/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false
WORKDIR /app
COPY --chown=app:app config.yaml corpus.yaml ./
COPY --chown=app:app scripts ./scripts
RUN mkdir -p /app/data && chown -R app:app /app
USER app
EXPOSE 8000 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD curl -fs http://localhost:8000/health || exit 1
CMD ["uvicorn", "scholarlens.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
