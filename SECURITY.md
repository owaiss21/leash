# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's
[security advisory form](https://github.com/owaiss21/leash/security/advisories/new)
rather than a public issue. Include the version or commit, your configuration,
reproduction steps and the impact you expect. You should get an acknowledgement
within five working days. Please allow a reasonable time for a fix before public
disclosure.

## Scope of guarantees

leash is a defence-in-depth layer, not a sandbox. Read
[docs/threat-model.md](docs/threat-model.md) before relying on it. In short:

**In scope** (please report):
- A tool call that bypasses the interceptor (reaches an upstream without a
  policy check, detector verdict and audit record) in enforce mode.
- A killed session that can still execute tool calls.
- Static policy rules that do not hold (path traversal past `path_root`,
  recipients or domains outside the allowlist, denied tools reachable).
- Audit-chain modifications that `leash verify-log` does not detect (other than
  a consistent rewrite of the whole chain or tail truncation without
  `--expect-head`, which are documented limitations).
- Secrets matching configured redaction patterns that reach the audit log, logs
  or the judge prompt unredacted.
- Sandbox escapes in `sandbox_servers` (path confinement, network access).
- Any runtime network access other than to the configured local model servers.

**Out of scope:**
- Attacks that the learned detectors miss when the static policy allows the
  action. Detection quality is measured and reported, not guaranteed.
- Compromise of the host, the SQLite file, the model server or upstream servers.
- Denial of service.

## Supported versions

Only the latest release receives security fixes.
