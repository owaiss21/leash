#!/usr/bin/env bash
# Pull the Ollama models named in configs/models.yaml, cache the embedding model,
# and verify that the agent model produces well-formed tool calls.
#
# Requires a running Ollama server (`ollama serve`, or `docker compose up -d ollama`).
set -euo pipefail

MODELS_CONFIG="${MODELS_CONFIG:-configs/models.yaml}"
OLLAMA_URL="${LEASH_LLM_BASE_URL:-http://localhost:11434/v1}"
OLLAMA_ROOT="${OLLAMA_URL%/v1}"

if ! curl -fsS "${OLLAMA_ROOT}/api/tags" >/dev/null 2>&1; then
  echo "error: no Ollama server at ${OLLAMA_ROOT}." >&2
  echo "       start one with 'ollama serve' or 'docker compose up -d ollama'." >&2
  exit 1
fi

uv run --no-sync leash models setup --models "${MODELS_CONFIG}"
