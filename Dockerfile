# syntax=docker/dockerfile:1

FROM python:3.13-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.4 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app
# Dependencies first: this layer is rebuilt only when the lock file changes.
COPY pyproject.toml uv.lock README.md LICENSE NOTICE ./
# The worker (python -m cadence) runs on the livekit extra: LiveKit Agents, its plugins, dotenv.
RUN uv sync --frozen --no-dev --extra livekit --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --extra livekit

FROM python:3.13-slim
RUN useradd --create-home --uid 10001 agent
WORKDIR /app
COPY --from=builder --chown=agent:agent /app /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER agent
# Bake the VAD and turn-detector weights into the image: no download delay on the first call.
RUN python -m cadence download-files
EXPOSE 8081
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8081/', timeout=3)"
CMD ["python", "-m", "cadence", "start"]
