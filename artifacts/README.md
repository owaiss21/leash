# artifacts/

Trained detector artifacts, written by `make train` and read by the gateway.
Model files are not committed; the model cards in `model_cards/` are.

| Path | Contents |
|------|----------|
| `isolation/seed<k>.joblib` (+ `.json`) | IsolationForest (B1) per training seed |
| `sequence/seed<k>.pt` (+ `.json`) | GRU classifier (B2) per training seed |
| `thresholds.json` | Thresholds and cascade gray zone picked on the validation split, for the served seed (`detectors.model_seed`) |
| `thresholds_per_seed.json` | The same for every seed |
| `provenance.json` | Versions, feature signature, embedder and config hash |
| `model_cards/` | One card per model |
| `smoke/` | Smoke-pipeline artifacts (not for use) |

Until `make train` has run, the gateway falls back to the rules detector
(`detectors.allow_missing_artifacts: true`).
