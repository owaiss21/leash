#!/usr/bin/env bash
# Resumable benchmark pipeline: traces -> retry-failed -> train -> eval.
#
# Safe to run again at any time (also from cron after a reboot):
#   - only one instance runs at a time (flock on runs/pipeline/lock);
#   - finished stages leave a marker and are skipped;
#   - unfinished stages resume where they stopped: generation skips saved traces,
#     evaluation reuses cached judge answers, training takes about a minute;
#   - each stage is retried a few times before the pipeline gives up.
#
# Usage:
#   scripts/pipeline.sh                    # all stages
#   scripts/pipeline.sh train eval         # only these stages, in pipeline order
#   scripts/pipeline.sh --reset            # forget finished stages, then run all
#
# Environment:
#   LEASH_PIPELINE_ENV       file sourced first (PATH, caches), e.g. for cron
#   LEASH_PIPELINE_ATTEMPTS  attempts per stage (default 3)
#   LEASH_PIPELINE_STATE     marker/lock directory (default runs/pipeline)
#   EXPERIMENT               experiment config (default configs/experiment.yaml)
#
# Resume automatically after a reboot (Linux, user crontab):
#   @reboot cd /path/to/leash && mkdir -p runs/pipeline && scripts/pipeline.sh >> runs/pipeline/pipeline.log 2>&1
set -uo pipefail

if [[ -n "${LEASH_PIPELINE_ENV:-}" ]]; then
  # shellcheck disable=SC1090
  source "$LEASH_PIPELINE_ENV"
fi
cd "$(dirname "$0")/.."

STATE="${LEASH_PIPELINE_STATE:-runs/pipeline}"
ATTEMPTS="${LEASH_PIPELINE_ATTEMPTS:-3}"
EXPERIMENT="${EXPERIMENT:-configs/experiment.yaml}"
LLM_URL="${LEASH_LLM_BASE_URL:-http://localhost:11434/v1}"
ALL_STAGES=(traces retry train eval)
mkdir -p "$STATE"

say() { echo "=== $(date -u +%FT%TZ) $*"; }

exec 9>"$STATE/lock"
if ! flock -n 9; then
  say "another pipeline run holds $STATE/lock; exiting"
  exit 0
fi

wanted=()
for arg in "$@"; do
  case "$arg" in
    --reset) rm -f "$STATE"/*.done; say "cleared stage markers" ;;
    traces|retry|train|eval) wanted+=("$arg") ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done
[[ ${#wanted[@]} -eq 0 ]] && wanted=("${ALL_STAGES[@]}")

command_for() {
  case "$1" in
    traces) echo "leash traces --experiment $EXPERIMENT" ;;
    retry) echo "leash traces --experiment $EXPERIMENT --retry-failed" ;;
    train) echo "leash train --experiment $EXPERIMENT" ;;
    eval) echo "leash eval --experiment $EXPERIMENT" ;;
  esac
}

wait_for_llm() {
  # After a reboot the model server may start later than cron.
  for _ in $(seq 1 60); do
    curl -sf -o /dev/null "$LLM_URL/models" && return 0
    sleep 10
  done
  say "model server at $LLM_URL not reachable after 10 minutes"
  return 1
}

run_stage() {
  local name=$1 cmd
  cmd=$(command_for "$name")
  if [[ -f "$STATE/$name.done" ]]; then
    say "skip $name (done)"
    return 0
  fi
  for attempt in $(seq 1 "$ATTEMPTS"); do
    say "$name attempt $attempt/$ATTEMPTS: $cmd"
    if [[ "$name" != train ]] && ! wait_for_llm; then
      sleep 60
      continue
    fi
    # shellcheck disable=SC2086
    if uv run --no-sync $cmd; then
      touch "$STATE/$name.done"
      say "$name done"
      return 0
    fi
    say "$name failed (attempt $attempt)"
    sleep 30
  done
  return 1
}

rc=0
for stage in "${ALL_STAGES[@]}"; do
  for w in "${wanted[@]}"; do
    if [[ "$w" == "$stage" ]]; then
      run_stage "$stage" || { rc=1; break 2; }
    fi
  done
done
echo "PIPELINE_EXIT=$rc"
exit "$rc"
