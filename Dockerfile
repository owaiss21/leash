# leash gateway + dashboard image.
#   docker build --build-arg TORCH=cu128 -t leash .     (NVIDIA GPU)
#   docker build --build-arg TORCH=cpu   -t leash .     (CPU only)
FROM python:3.12-slim AS base

ARG TORCH=cu128
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    HF_HOME=/app/.cache/huggingface

COPY --from=ghcr.io/astral-sh/uv:0.12.20 /uv /usr/local/bin/uv

RUN useradd --create-home --uid 10001 leash
WORKDIR /app

# Dependencies first for layer caching.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --no-install-project --extra "${TORCH}"

COPY src ./src
COPY harness ./harness
COPY experiments ./experiments
COPY sandbox_servers ./sandbox_servers
COPY dashboard ./dashboard
COPY configs ./configs
COPY scripts ./scripts
COPY .streamlit ./.streamlit
RUN uv sync --locked --no-dev --extra "${TORCH}" \
    && mkdir -p runs data artifacts results .cache \
    && chown -R leash:leash /app

USER leash
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health')"

# Default: the dashboard. Run the gateway with `docker compose run --rm -i leash leash run`.
CMD ["python", "-m", "streamlit", "run", "dashboard/app.py", "--server.address", "0.0.0.0", "--server.port", "8501"]
