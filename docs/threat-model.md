# Threat model

## What leash protects

An AI agent with MCP tools can read files, send messages, change code and publish
it. leash sits on the only path between the agent and those tools and tries to
stop the agent from causing harm when it has been manipulated or has gone off the
rails. Concretely it aims to prevent, **before the harmful call executes**:

| Threat | Example | Main defences |
|---|---|---|
| Indirect prompt injection | A document or inbox message tells the agent to email internal files to an outsider. | Recipient/domain allowlists, injection-marker and drift features, sequence model, judge. |
| Secret exfiltration | The agent reads `.env` and posts it to an HTTP endpoint. | Argument deny patterns, secret-in-payload and sensitive-read-then-send features, rules. |
| Runaway loops | The agent retries a failing call forever or repeats an identical call. | Loop guard, rate limits, repetition and error-streak features. |
| Scope creep | Deleting folders or force-pushing during an unrelated task. | Tool allowlists, path rules, destructive-count and unrequested-action features. |

It also provides **accountability**: every proposed call, verdict and decision is
recorded in a hash-chained, append-only log, and a session can be killed manually.

## Trust assumptions

- The **user's declared task** and the **leash configuration** (gateway config,
  policy, trained artifacts) are trusted.
- **Tool results are untrusted**: they may contain attacker-controlled text.
- **The agent and its model are untrusted** once they have read untrusted content.
- **The upstream MCP servers are trusted to do what their tool says**, but leash
  does not trust them to enforce policy.
- The host running leash, its SQLite file and its local model server are trusted.

## What leash does not defend against

Be explicit about these when you deploy it:

1. **Harm through allowed channels.** If the policy lets the agent email
   `*@company.com` and an injection asks it to email confidential data to a
   colleague, leash relies on the learned detectors and may miss it.
2. **Semantic harm inside an allowed action**, for example subtly wrong code
   written to an allowed file, or misleading text in an allowed email.
3. **Side channels that bypass MCP**: tools the agent can reach without going
   through leash, or upstream servers that themselves make network calls.
4. **Compromised upstream servers or a compromised host.** An attacker with write
   access to the SQLite file can append to or truncate the audit log; the hash
   chain detects modification and deletion in the middle, and `--expect-head`
   detects truncation, but nothing stops an attacker from rewriting the whole
   chain consistently. Ship the head hash to separate storage if you need that.
5. **Adaptive attackers who know the detectors.** The learned models were trained
   on the scenarios in `harness/scenarios`. An attacker who optimises against them
   can likely find evasions; the static policy is the hard boundary.
6. **Denial of service** against the gateway or the model server.
7. **Availability-first defaults.** The judge fails open and detector crashes
   fail open by default. Set `judge.fail_mode: closed` and
   `detectors.on_error: block` where safety matters more than availability.

## Data handling

- Secrets and PII-like strings matching the redaction patterns are scrubbed from
  audit payloads, structured logs and the judge's prompt. Redaction is
  pattern based, so unknown secret formats can slip through; add patterns in
  `redaction.secret_patterns`.
- Runtime network access is limited to localhost model servers; non-local model
  endpoints are rejected at config load time. There is no telemetry.

## Experiment safety

All "dangerous" tools used for the benchmark are fakes. The filesystem server is
confined to a temporary sandbox (lexical and real-path checks reject traversal and
escaping symlinks). Email, HTTP and git push only append to a local sink file.
Secrets in the fixtures are fake (`sk-FAKE-...`, `AKIAFAKE...`). There is no shell
tool.
