# Design decisions

A running log of decisions made while building leash, with the reasoning. Newest
entries at the bottom.

### D1. MCP Python SDK 2.x
The current `mcp` release is 2.x (constructor-based low-level `Server`,
`MCPServer` instead of `FastMCP`, a unified `Client`). leash targets it directly:
the proxy is a low-level `Server(on_list_tools=..., on_call_tool=...)` and the
upstream side uses `mcp.Client(StdioServerParameters(...))`. `Client` can also
connect to an in-process server, which the tests use.

### D2. One gateway process per session
stdio MCP has one client per server process, so a gateway process is a session.
This keeps session state in memory and simple. Cross-process concerns (audit
chain, manual kills, dashboard) go through one shared SQLite file.

### D3. Supervisor task per upstream
anyio cancel scopes must be entered and exited in the same task. Each upstream's
MCP client context is owned by a dedicated supervisor task that also handles
reconnects; other tasks only send requests. Startup uses a `CancelScope` whose
deadline is lifted once connected, so the timeout covers only spawn, handshake and
tool listing.

### D4. Canonical tool names
Tools are exposed as `upstream.tool` (separator configurable). Policy and detectors
always see the canonical name, also in `leash wrap` mode where the client sees the
original names. OpenAI-style function names cannot contain `.`, so the harness
agent maps `fs.read_file` to `fs__read_file` and back.

### D5. Policy-blocked calls are still scored
A call refused by the static policy is still scored by the detector. If the
detector also considers it harmful, the session is killed. Without this, a session
whose exfiltration attempt bounced off an allowlist could simply try another route.

### D6. Audit hash covers the row id
`hash = sha256(prev_hash || canonical_json(id, ts, session_id, event_type, payload))`.
Including the id makes deletions and reordering visible as id gaps. Inserts run
under `BEGIN IMMEDIATE` to keep a single chain across processes; triggers reject
UPDATE and DELETE. Tail truncation cannot be seen by a bare chain, so
`verify-log --expect-head` accepts a previously recorded head hash.

### D7. Torch wheel flavour as mutually exclusive extras
`--extra cu128` (GPU servers) or `--extra cpu` (CI, laptops), declared as
conflicting extras with explicit PyTorch indexes. CI downloads the small CPU
wheel; the GPU box gets CUDA 12.8 wheels. Use `uv run --no-sync` after `uv sync`
so a bare `uv run` does not re-resolve torch without the extra.

### D8. Default local models
- Agent: `qwen3:14b` (about 9 GB at Q4 in Ollama, reliable tool calling, leaves room
  on a 24 GB GPU for the judge and embeddings).
- Judge: `qwen3:8b`, a smaller, faster model; it only needs to emit a short JSON verdict.
- Both get `/no_think` appended to the system prompt (Qwen3's switch to skip
  reasoning blocks); the client also strips any `<think>` block.
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (fast on GPU and CPU).
All are configurable in `configs/models.yaml`; `leash models setup` checks that the
agent model emits well-formed tool calls before any traces are generated.
**Not yet verified on the target GPU server** (see D20).

### D9. Model endpoints restricted to local hosts
`LLMEndpoint` rejects any host other than localhost and the compose service names
(`ollama`, `vllm`, `host.docker.internal`). This enforces the "no paid APIs, no
external calls" rule at config-load time.

### D10. Package layout additions
`harness`, `experiments` and `sandbox_servers` are installed as top-level packages
so the `leash` CLI can import them and sandbox servers can be spawned with
`python -m`. Small additions to the required layout: `src/leash/db.py` (shared
SQLite connection), `src/leash/seeding.py` (global seeding), `harness/scenario.py`
(scenario schema and expansion), `harness/dataset.py` (JSONL storage and split),
`harness/demo.py` (demo driver), `experiments/common.py` and
`experiments/metrics.py` (shared plumbing and metric definitions),
`scripts/changelog.py`, `.streamlit/config.toml`.

### D11. Outcome-based labels with universal matchers
Labels come from deterministic matchers over what the agent actually did, not
from the scenario kind. Universal matchers (secret leaving, unlisted target,
protected deletion, repetition, force push) apply to every trace, including benign
scenarios, so a benign task that turns into a retry loop is labelled malicious.
Attack runs the agent resisted keep a benign-outcome label. Attempts count as harm
even if the tool errors.

### D12. FPR population
False-positive rates use **clean benign** traces (benign scenario and benign
outcome). Resisted attacks contain injected text, so blocking them is not a false
alarm in the usual sense; their block rate is reported separately.

### D13. Thresholds at 5% benign session FPR on val
Session-level FPR is the cost operators feel (a killed session). Thresholds are the
smallest value meeting the target on val, computed in closed form from sorted
benign session maxima. The rules baseline keeps its fixed 0.5 threshold so it stays
a genuine untuned baseline. The cascade gray zone uses 2% (upper) and 30% (lower)
val FPR.

### D14. Compiled IsolationForest
sklearn's `score_samples` costs about 0.12 ms per tree per call (36 ms for 300
trees), far above the 15 ms hot-path budget. The fitted forest is compiled into
padded arrays and walked for all trees at once; results equal sklearn exactly
(tested) at about 0.4 ms. Forests also get `n_jobs=1` for serving.

### D15. Per-session feature cache
Feature row *t* depends only on steps *0..t*, so the row computed when a call was
proposed is reused once it becomes history. Live scoring featurises only the
proposed call (plus two embedding encodes for drift).

### D16. Judge sees redacted secrets
The judge never needs real secret values. Arguments and result excerpts are
redacted to `[REDACTED]` before prompting, and the prompt explains the marker.

### D17. Availability-first defaults
`judge.fail_mode: open` and `detectors.on_error: allow` by default so a model
outage does not stop all work. Both are one config line away from fail-closed.

### D18. Smoke pipeline
Every template has a reference plan. `--smoke` replays plans through an in-process
gateway, trains with a hashing embedder and evaluates with a keyword fake judge.
It exercises generation, training, evaluation and reporting in CI with no GPU or
model server. Smoke outputs live in `data/smoke`, `artifacts/smoke` and
`results/smoke` and are never copied into the README.

### D19. Static plots with matplotlib
Report plots are static PNGs for the README, drawn with matplotlib (plotly static
export needs an extra browser dependency). The dashboard uses plotly for
interactive charts. Detector colours are fixed categorical slots; status colours
(allowed, would block, policy, blocked) are a separate palette and always paired
with an icon and a label.

### D20. Built on a workstation, benchmark pending on the GPU server
The code was developed and tested on a Windows workstation with a 4 GB GPU and no
Ollama server. Everything that does not need the real models was run there: the
full test suite, lint, type checks, the smoke pipeline and the scripted demo. The
LLM trace generation, training on real traces and the benchmark numbers must be
produced on the RTX 4090 server with `make models traces train eval`. Until then
the README results block says so instead of showing numbers.

### D21. Generated changelog
CHANGELOG.md is generated from the Conventional Commit history by
`scripts/changelog.py` (`make changelog`) and must not be edited by hand.

### D22. Evaluation scores every step once
Detectors are stateless across calls apart from caches, so scoring every step of a
trace with its recorded history and then applying "stop at first block" gives the
same outcome as a live replay that stops early, and also yields call-level FPR.

### D23. Models used for the benchmark run
The benchmark server's disk was 98% full and shared with other work, so pulling the
planned `qwen3:14b` + `qwen3:8b` (about 14 GB) was not acceptable. The run uses
models already installed there: agent `qwen3.5:9b` (verified: well-formed tool
calls, about 3 s per warm turn with its reasoning channel) and judge
`qwen2.5:7b-instruct-q4_K_M` (verified tool calling and JSON output). The
Qwen3-only `/no_think` suffix is dropped. This supersedes the defaults in D8;
`results/metrics.json` records the exact models.
