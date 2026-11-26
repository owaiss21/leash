# Contributing

Thanks for helping improve leash.

## Development setup

```bash
make setup TORCH=cpu     # or TORCH=cu128 on an NVIDIA machine
make lint typecheck test # must pass before you open a pull request
make smoke               # end-to-end pipeline check without GPU or Ollama
```

Tests never need a GPU or a model server: they use the deterministic fakes in
`src/leash/llm/fake.py`. Tests that do need them are marked `@pytest.mark.gpu` and
run with `make test-gpu`.

## Standards

- `mypy --strict` and `ruff` clean, public functions documented.
- Coverage of `src/leash` stays at or above 85% (`make test` enforces it).
- Every tunable lives in config; no magic numbers in code.
- No blocking calls on the event loop inside the gateway.
- Never add code that reaches the network at runtime except the configured local
  model servers, and never add real credentials to fixtures.

## Commits and pull requests

- Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`, `refactor:`),
  small and focused.
- CHANGELOG.md is generated from commit messages (`make changelog`); do not edit
  it by hand.
- Design decisions that are not obvious from the code go into
  `docs/decisions.md`.
- Benchmark numbers in the README must come from `make eval`; never edit the
  block between the `RESULTS` markers by hand.

## Adding a scenario

Add a template to a family file under `harness/scenarios/` with a task, a grid,
any workspace edits, harm matchers if the universal ones are not enough, and a
reference `plan`. `make smoke` checks that its plan gets the intended label.
