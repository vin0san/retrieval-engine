FROM python:3.12-slim

# 1. Pin uv (replace 0.13.15 with your exact `uv --version` if different)
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /uvx /bin/

RUN useradd -m -u 1000 appuser && mkdir -p /app && chown -R appuser:appuser /app
WORKDIR /app

ENV HF_HOME=/app/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

# Install main dependencies from uv.lock (no dev group; uses explicit pytorch-cpu index)
COPY --chown=appuser:appuser pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser scripts/ ./scripts/

# 2. Build artifacts as non-root so cache/index ownership matches runtime
USER appuser
RUN mkdir -p /app/.cache/huggingface data/processed && \
    python -m scripts.prepare_artifacts

# 3. Lock Hub access offline after artifacts are baked in
ENV HF_HUB_OFFLINE=1

EXPOSE 7860

# 4. Run uvicorn directly from the venv without uv run overhead
CMD ["uvicorn", "src.server.app:app", "--host", "0.0.0.0", "--port", "7860"]