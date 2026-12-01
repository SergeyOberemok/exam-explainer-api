# syntax=docker/dockerfile:1
# FastAPI service only; MongoDB is external (DATABASE_URL).

# The evaluation page (Svelte + Tailwind) is built here; node is not in the final image.
# vite.config.js writes the build to ../src/claude_exam/api/static/evaluate.
FROM node:22-slim AS web
WORKDIR /web/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend ./
RUN npm run build


FROM ghcr.io/astral-sh/uv:python3.13-trixie-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1 \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# Dependencies first, for layer caching.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project --no-editable

# Then the project itself, installed non-editable into the venv.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY --from=web /web/src/claude_exam/api/static/evaluate ./src/claude_exam/api/static/evaluate
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-editable


FROM python:3.13-slim-trixie

RUN groupadd --system --gid 999 nonroot \
 && useradd --system --gid 999 --uid 999 --create-home nonroot

WORKDIR /app
COPY --from=builder --chown=nonroot:nonroot /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

USER nonroot

# The container port is fixed; choose the host port with `-p <port>:8000`
# (or API_PORT in docker-compose.yml).
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/openapi.json', timeout=4)"]

# One worker only: rate limits, the job lock and background jobs live in process memory.
CMD ["uvicorn", "claude_exam.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
