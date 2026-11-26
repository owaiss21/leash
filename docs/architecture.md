# Architecture

leash is an MCP proxy. To an MCP client (an agent, an IDE, a desktop app) it is a
stdio MCP server. To each real tool server behind it, it is an MCP client. Every
tool call passes through one decision pipeline before it can reach a tool.

## Components

```mermaid
flowchart LR
    subgraph Client side
        A[Agent / MCP client]
    end
    subgraph leash gateway process
        S[MCP server<br/>gateway/proxy.py]
        I[Interceptor<br/>gateway/interceptor.py]
        P[Policy engine<br/>policy/engine.py]
        D[Detector<br/>rules / ML / judge / cascade]
        K[Kill switch<br/>gateway/killswitch.py]
        U[Upstream manager<br/>gateway/upstream.py]
    end
    subgraph SQLite leash.db
        AL[(audit_log<br/>hash chain)]
        C[(calls / sessions<br/>telemetry)]
        CT[(controls<br/>manual kills)]
    end
    subgraph Upstreams
        FS[fs server]
        CM[comms server]
        RP[repo server]
    end
    O[(Ollama / vLLM<br/>localhost)]
    DB[Dashboard<br/>Streamlit]
    CLI[leash kill]

    A <-->|stdio JSON-RPC| S
    S --> I
    I --> P
    I --> D
    D -. gray zone only .-> O
    I --> K
    I --> U
    U <-->|stdio| FS & CM & RP
    I --> AL & C
    K <--> CT
    CLI --> CT
    DB --> AL & C
    DB --> CT
```

| Module | Responsibility |
|---|---|
| `gateway/proxy.py` | Low-level MCP `Server` with `list_tools` / `call_tool` handlers. Starts upstreams and the kill poller in its lifespan. One process serves one client connection, i.e. one session. |
| `gateway/upstream.py` | One supervisor task per upstream owns the MCP client context (anyio cancel scopes never cross tasks). Handles spawn, handshake and tool-listing timeouts, crash detection, restarts with backoff, and namespacing (`fs.read_file`). |
| `gateway/interceptor.py` | The per-call pipeline (below). Serialised per session so the history stays consistent. |
| `gateway/session.py` | History (bounded deque), running risk, killed flag. |
| `gateway/killswitch.py` | `controls` table: `leash kill` and the dashboard insert rows, the gateway polls them and also checks right before each call. |
| `policy/` | Pydantic schema, loader and the deterministic engine. |
| `detectors/` | `rules`, `features`, `isolation`, `sequence`, `llm_judge`, `cascade`, `registry`. |
| `audit/` | Redaction, the hash-chained store and full-chain verification. |
| `telemetry/metrics.py` | One row per call (outcome, scores, latencies) and one per session for the dashboard. |
| `llm/` | OpenAI-compatible async client (localhost only) and deterministic fakes. |

## Request flow

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant G as Gateway
    participant P as Policy
    participant D as Detector
    participant A as Audit log
    participant U as Upstream
    C->>G: tools/call fs.read_file {path}
    G->>G: pending manual kill? session killed?
    alt killed
        G-->>C: tool error "session was killed"
    end
    G->>A: call_proposed (redacted args)
    G->>P: evaluate(agent, call, history)
    alt policy violation (enforce)
        G->>D: score anyway
        G->>A: policy_violation, verdict, call_blocked
        opt detector also blocks
            G->>A: session_killed
        end
        G-->>C: tool error "blocked by policy"
    end
    G->>D: score(history, proposed call)
    G->>A: verdict
    alt BLOCK and enforce
        G->>A: session_killed, call_blocked
        G-->>C: tool error "blocked: <reasons>"
    else ALLOW (or monitor mode)
        G->>A: call_forwarded
        G->>U: tools/call read_file {path}
        U-->>G: result
        G->>A: upstream_result (summary)
        G-->>C: result
    end
```

Every step also writes a telemetry row with the outcome (`forwarded`,
`would_block`, `blocked`, `policy_blocked`, `rejected_killed`, `upstream_error`),
all detector component scores, detector latency and gateway overhead (total time
minus the upstream call).

## Naming

Clients see `upstream<sep>tool` names (default separator `.`). Policies and
detectors always see that canonical name, even in `leash wrap` mode where the client
sees the original, un-namespaced names. Use `leash wrap --name fs -- ...` to match
policy entries written for `fs.*`.

## Session identity and the declared task

A session is one gateway process. Its id, agent id and declared task come from
CLI flags (`--session-id`, `--agent-id`, `--task`), `LEASH_*` environment
variables, or, for task and agent id, the `_meta` keys `leash/task` and
`leash/agent_id` on a tool call. The declared task feeds the task-drift features
and the LLM judge.

## Concurrency and storage

- Async throughout (anyio). Detector scoring runs in worker threads; the judge is
  natively async with a hard timeout; SQLite writes run in threads.
- One SQLite file in WAL mode holds every table, so the gateway, CLI and dashboard
  share a single path. Audit inserts use `BEGIN IMMEDIATE`, which keeps one linear
  hash chain even when several gateway processes write to the same file.

## Failure handling

| Failure | Behaviour |
|---|---|
| Upstream fails to start | Logged; its tools are not advertised; other upstreams keep working. |
| Upstream crashes or times out mid-call | The call returns an MCP tool error; the supervisor reconnects (bounded restarts with backoff). |
| Unknown tool | Tool error, no crash. |
| Detector raises | `detectors.on_error` decides (allow by default) and the error is logged. |
| Judge times out / errors / returns invalid JSON twice | `judge.fail_mode`: `open` scores 0, `closed` scores 1. |
| Trained artifacts missing | With `allow_missing_artifacts: true` the gateway falls back to the rules detector and logs a warning. |
| Any unexpected exception in a handler | Converted to a tool error; the gateway keeps serving. |
