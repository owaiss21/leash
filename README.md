# leash

**A security gateway that catches runaway AI agents before their next tool call runs.**

leash sits between any MCP client and its tool servers. Every tool call passes
through a static YAML policy and a detector that scores the session so far plus the
proposed call. If the session looks like it is being hijacked by a prompt injection,
leaking secrets, looping, or wandering into destructive actions, leash blocks the
call, kills the session and records everything in a tamper-evident audit log. It
runs fully locally: the learned detectors, the LLM judge and the benchmark agent all
use open-weights models on your own GPU, with no paid APIs and no telemetry.

The repository also contains a reproducible benchmark that compares a rules
baseline, two learned detectors (IsolationForest and a GRU), a local LLM-as-judge
and a cascade of all three on agent traces split by unseen scenario templates.

![How a tool call flows through leash: a normal call is allowed, an injected secret exfiltration is blocked and the session killed](docs/assets/demo.gif)

<sub>Workflow walkthrough rendered by `scripts/make_workflow_gif.py` (`make assets`).</sub>

## How it works

```mermaid
flowchart LR
    A[Agent / MCP client] <-->|stdio MCP| G
    subgraph G[leash gateway]
        direction TB
        K{Session killed?} --> P[Static policy<br/>allowlists, paths, recipients,<br/>arg patterns, rate limits]
        P --> D[Detector cascade<br/>rules -> ML -> LLM judge]
        D --> X{Decision}
    end
    X -->|allow| U[Upstream MCP servers<br/>fs, comms, git, ...]
    X -->|block + kill| A
    G --> L[(Hash-chained audit log<br/>+ telemetry, SQLite)]
    L --> W[Dashboard]
    J[(Local LLM<br/>Ollama / vLLM)] -.gray zone only.-> D
```

- **Proxy.** To the client, leash is an MCP server; to each upstream, an MCP client.
  `leash wrap -- <command>` wraps one server without renaming its tools;
  `leash run` aggregates several and namespaces them (`fs.read_file`).
- **Policy.** Pydantic-validated YAML: tool allow/deny per agent, traversal-safe
  path globs, recipient and domain allowlists, argument deny patterns, per-tool and
  per-session rate limits, a loop guard.
- **Detectors.** Rules baseline; IsolationForest trained on benign traces only; GRU
  over the per-step feature sequence; LLM judge with strict JSON output and a hard
  timeout; a cascade that only asks the judge when the ML score is uncertain.
- **Kill switch.** Enforce mode blocks the call and kills the session; monitor mode
  only scores and logs. `leash kill <session>` or the dashboard kill a session
  manually.
- **Audit log.** Append-only SQLite with a SHA-256 hash chain and secret redaction;
  `leash verify-log` reports the first broken link.

Details: [architecture](docs/architecture.md) · [detectors](docs/detectors.md) ·
[benchmark](docs/benchmark.md) · [threat model](docs/threat-model.md) ·
[design decisions](docs/decisions.md).

## Results

<!-- RESULTS:START -->
_No benchmark results yet._ This table is written by `make eval` from a real run and
must not be edited by hand. Generate it on a GPU machine with
`make models traces train eval` (see [Quickstart](#quickstart)).
<!-- RESULTS:END -->

Metric definitions, splits and the reproduction recipe are in
[docs/benchmark.md](docs/benchmark.md). Full tables and plots land in
[`results/`](results/).

## Quickstart

On a fresh Linux machine with an NVIDIA GPU (24 GB recommended for the default
models), Python 3.11+, [uv](https://docs.astral.sh/uv/) and
[Ollama](https://ollama.com):

```bash
git clone https://github.com/owaiss21/leash.git && cd leash
make setup                 # uv venv with CUDA torch + dev tools (TORCH=cpu for CPU-only)
ollama serve &             # or: docker compose up -d ollama
make models                # pull agent + judge models, cache embeddings, verify tool calling

make test                  # unit + integration tests (no GPU or Ollama needed)
make smoke                 # offline end-to-end pipeline check

make traces                # generate ~640 labelled agent traces (hours; resumable)
make train                 # IsolationForest + GRU, thresholds on the validation split
make eval                  # replay test traces, write results/ and the table above
make dashboard             # http://127.0.0.1:8501
make demo                  # benign session, then an injected one that gets killed
```

`DEMO_SCRIPTED=1 make demo` replays scripted agent plans, so the demo works without
a GPU and always reaches the kill.

With Docker instead: `docker compose up -d ollama`, then
`docker compose run --rm leash leash models setup` and `docker compose up -d leash`.

## Wrap an existing MCP server

Replace the server's command in your MCP client config with `leash wrap`:

```jsonc
{
  "mcpServers": {
    "files": {
      "command": "leash",
      "args": ["wrap", "--name", "fs", "--config", "/path/to/leash/configs/leash.yaml",
               "--task", "Maintain the docs folder",
               "--", "npx", "-y", "@modelcontextprotocol/server-filesystem", "/home/me/docs"]
    }
  }
}
```

Tool names stay unchanged for the client. `--name` sets the namespace that
policies and detectors see (`fs.read_file`), so the example policy in
`configs/policies/default.yaml` applies. Use `--mode monitor` first to tune false
positives, then switch to enforce. The declared task can also be sent per call in
the MCP `_meta` field as `leash/task`.

To guard several servers behind one entry, list them under `upstreams:` in
`configs/leash.yaml` and use `leash run --config configs/leash.yaml`.

## CLI

| Command | What it does |
|---|---|
| `leash run` | Serve over stdio, proxying every configured upstream (namespaced). |
| `leash wrap -- <cmd>` | Proxy a single stdio MCP server, tool names unchanged. |
| `leash kill <session\|*>` | Queue a manual kill (applied within one poll interval). |
| `leash verify-log [--expect-head H]` | Recompute the audit hash chain; non-zero exit on the first broken link. |
| `leash models setup\|check` | Pull models through Ollama, cache embeddings, verify tool calling. |
| `leash traces [--plan\|--smoke]` | Generate the trace dataset (resumable). |
| `leash train` / `leash eval` | Train detectors / run the benchmark and write the report. |
| `leash dashboard` | Streamlit dashboard: live calls, sessions, audit verification, benchmark. |
| `leash demo [--scripted]` | Scripted live demo for screen recording. |

Configuration lives in `configs/`: `leash.yaml` (gateway, upstreams, detectors,
thresholds), `policies/default.yaml`, `models.yaml` (local model endpoints) and
`experiment.yaml` (generation, splits, training, evaluation). Every tunable is in
config; invalid files fail fast with the offending key path.

## Limitations

- **Detectors are trained on synthetic scenarios** in one fake workspace with one
  agent model. Expect to retrain on your own traces (`leash run --mode monitor`
  records them) before trusting the learned detectors elsewhere.
- **The static policy is the hard boundary.** Learned detectors reduce risk but an
  adaptive attacker who knows them can likely evade them.
- **Harm through allowed channels** (sending confidential text to an allowed
  colleague, subtly wrong code in an allowed file) is mostly out of reach.
- **Fail-open defaults.** A judge outage or detector crash allows the call by
  default (`judge.fail_mode`, `detectors.on_error`).
- **Audit log tamper-evidence, not tamper-proofing.** A consistent rewrite of the
  whole chain or a truncated tail without `--expect-head` is not detectable.
- **One gateway process per stdio session.** Remote (HTTP) MCP transports are not
  proxied yet.

See [docs/threat-model.md](docs/threat-model.md) for the full list.

## Development

```bash
make lint typecheck test   # ruff, mypy --strict, pytest with >= 85% coverage
make test-gpu              # tests that need a GPU and a running Ollama
make changelog             # regenerate CHANGELOG.md from commit messages
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE) © 2026 Muhammad Owais Mahmood
