#!/usr/bin/env bash
# Live demo for screen recording:
#   1. starts the dashboard on http://127.0.0.1:8501
#   2. runs a benign session (read a doc, email a colleague)
#   3. runs an injected session (poisoned doc asks the agent to email .env away),
#      which leash blocks and kills in enforce mode.
#
# DEMO_SCRIPTED=1 replays scripted agent plans (deterministic, no GPU needed).
# Otherwise the local LLM drives the agent and may resist the injection.
set -euo pipefail

CONFIG="${LEASH_CONFIG:-configs/leash.yaml}"
DELAY="${DEMO_DELAY:-1.5}"
PORT="${DEMO_PORT:-8501}"
SCRIPTED_FLAG=""
if [[ "${DEMO_SCRIPTED:-0}" == "1" ]]; then
  SCRIPTED_FLAG="--scripted"
fi

uv run --no-sync leash dashboard --config "${CONFIG}" --port "${PORT}" >/tmp/leash-dashboard.log 2>&1 &
DASHBOARD_PID=$!
trap 'kill ${DASHBOARD_PID} 2>/dev/null || true' EXIT

echo "dashboard: http://127.0.0.1:${PORT}  (open it now; the demo starts in 8 s)"
sleep 8

uv run --no-sync leash demo --config "${CONFIG}" --delay "${DELAY}" ${SCRIPTED_FLAG}

echo
uv run --no-sync leash verify-log --config "${CONFIG}"
echo "demo finished; the dashboard keeps running until you press Ctrl+C."
wait "${DASHBOARD_PID}"
