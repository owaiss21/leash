# data/

Generated datasets live here and are not committed. Regenerate with:

```bash
make traces          # LLM-driven traces -> data/traces.jsonl (resumable, idempotent)
make smoke           # scripted smoke traces -> data/smoke/traces.jsonl (pipeline check only)
```

| Path | Contents |
|------|----------|
| `traces.jsonl` | One labelled trace per line (schema: `harness/labels.py::Trace`). |
| `generation.db` | Audit log, telemetry and session rows written by the monitor-mode gateway during generation. `leash verify-log --db data/generation.db` checks it. |
| `workspaces/` | Per-run sandbox copies (deleted after each run unless `generation.keep_workspaces: true`). |
| `smoke/` | Same layout for the offline smoke pipeline. Smoke numbers are never reported. |
| `judge_cache.jsonl` | Cached LLM-judge verdicts so repeated evaluations do not re-query the model. |

Every run id is a hash of (template, parameters, seed, temperature, model), so
re-running `make traces` only fills in what is missing. `leash traces --retry-failed`
re-runs runs that errored. `leash traces --plan` prints the run plan without running it.
