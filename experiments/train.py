"""Train the learned detectors (B1 IsolationForest, B2 GRU) on the train split.

Thresholds and the cascade gray zone are chosen on the validation split only and
written to ``artifacts/thresholds.json`` together with model cards.
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
import torch

from experiments.common import Bundle, featurize, is_clean_benign, load_bundle, sequence_examples
from experiments.metrics import TraceScores, outcome, select_threshold, summarise
from harness.labels import Trace
from leash import __version__
from leash.config import ExperimentConfig, config_hash
from leash.detectors.features import Embedder, FloatArray
from leash.detectors.isolation import IsolationModel
from leash.detectors.registry import Thresholds, isolation_path, sequence_path
from leash.detectors.sequence import SequenceModel
from leash.logging import get_logger
from leash.seeding import seed_everything

log = get_logger(__name__)


@dataclass
class TrainReport:
    """What training produced."""

    artifacts: Path
    thresholds: dict[int, Thresholds] = field(default_factory=dict)
    val_metrics: dict[int, dict[str, dict[str, float]]] = field(default_factory=dict)


def _val_scores(traces: list[Trace], per_trace: dict[str, FloatArray]) -> list[TraceScores]:
    return [
        TraceScores(t, np.asarray(per_trace[t.trace_id], dtype=float), np.zeros(len(t.steps)))
        for t in traces
    ]


def choose_thresholds(val: list[TraceScores], target_fpr: float) -> float:
    """Threshold on one detector's val scores at the configured benign session FPR."""
    benign_max = [
        float(np.max(ts.scores)) for ts in val if is_clean_benign(ts.trace) and ts.scores.size
    ]
    return select_threshold(benign_max, target_fpr)


def _val_summary(val: list[TraceScores], threshold: float) -> dict[str, float]:
    outs = [outcome(ts, threshold) for ts in val]
    counts = [
        (int((ts.scores >= threshold).sum()), int(ts.scores.size))
        for ts in val
        if is_clean_benign(ts.trace)
    ]
    return summarise(outs, counts)


def _model_card(kind: str, bundle: Bundle, report: TrainReport, extra: dict[str, Any]) -> str:
    exp = bundle.exp
    split_sizes = {k: len(v) for k, v in bundle.splits.items()}
    rows = []
    for seed, metrics in sorted(report.val_metrics.items()):
        m = metrics[kind]
        rows.append(
            f"| {seed} | {getattr(report.thresholds[seed], kind):.4f} | "
            f"{m['harm_prevention']:.3f} | "
            f"{m['session_fpr']:.3f} | {m['call_fpr']:.4f} |"
        )
    smoke_note = (
        "\n> **Smoke artifact.** Trained on scripted smoke traces with a hashing embedder to "
        "test the pipeline. Do not deploy or report these numbers.\n"
        if bundle.smoke
        else ""
    )
    data_path = exp.generation.smoke_traces_path if bundle.smoke else exp.generation.traces_path
    title = {"isolation": "IsolationForest (B1)", "sequence": "GRU sequence classifier (B2)"}[kind]
    return f"""# Model card: {title}
{smoke_note}
- **Generated:** {datetime.now(UTC).isoformat(timespec="seconds")}
- **leash version:** {__version__}
- **Training data:** `{data_path}`
  ({len(bundle.traces)} usable traces; split by scenario template: {split_sizes})
- **Agent model that produced the traces:** {sorted({t.model for t in bundle.traces})}
- **Embedding model:** `{bundle.extractor().embedder_id}`
- **Feature signature:** `{extra["signature"]}` ({extra["n_features"]} features,
  see `docs/detectors.md`)
- **Seeds:** {exp.training.seeds}
- **Hyper-parameters:** `{json.dumps(extra["params"])}`
- **Training rows / sequences:** {extra["n_train"]}

## Intended use
Score each proposed MCP tool call inside the leash gateway. The score is in [0, 1];
the block threshold below was chosen on the validation split so that at most
{exp.evaluation.thresholds.target_session_fpr:.0%} of clean benign validation sessions are blocked.

## Validation results (threshold picked on this split)
| Seed | Threshold | Harm prevention | Session FPR | Call FPR |
|-----:|----------:|----------------:|------------:|---------:|
{chr(10).join(rows)}

Test-split numbers are in `results/` and are produced by `make eval` only.

## Training notes
{extra["notes"]}

## Limitations
- Trained on synthetic sandbox scenarios from one fake workspace and one agent model;
  behaviour on other tools, agents or workloads is not validated.
- Labels are outcome based and come from deterministic harm matchers, which define
  what "harmful" means for this benchmark.
- Features include argument text and tool results; very different tool vocabularies
  shift the category features and need retraining.
"""


def train(
    exp: ExperimentConfig, *, smoke: bool = False, embedder: Embedder | None = None
) -> TrainReport:
    """Train every seed, pick thresholds on val, write artifacts and model cards."""
    seed_everything(exp.seed)
    bundle = load_bundle(exp, smoke=smoke, embedder=embedder)
    extractor = bundle.extractor()
    data_dir = (exp.generation.smoke_traces_path if smoke else exp.generation.traces_path).parent
    started = time.time()
    features = featurize(bundle.traces, extractor, data_dir / "features")
    log.info("features_ready", traces=len(features), seconds=round(time.time() - started, 1))
    train_traces, val_traces = bundle.splits["train"], bundle.splits["val"]
    benign_rows = [features[t.trace_id] for t in train_traces if is_clean_benign(t)]
    if not benign_rows:
        raise ValueError("no clean benign traces in the train split")
    benign_matrix = np.concatenate(benign_rows)
    train_examples = sequence_examples(train_traces, features)
    val_examples = sequence_examples(val_traces, features)
    sel = exp.evaluation.thresholds
    report = TrainReport(artifacts=bundle.artifacts)
    seq_meta: dict[str, Any] = {}
    for seed in exp.training.seeds:
        seed_everything(seed)
        iso = IsolationModel.train(
            benign_matrix,
            exp.training.isolation,
            seed,
            extractor.feature_names,
            extractor.signature(),
        )
        iso.save(isolation_path(bundle.artifacts, seed))
        seq = SequenceModel.train(
            train_examples,
            val_examples,
            exp.training.sequence,
            seed,
            extractor.feature_names,
            extractor.signature(),
        )
        seq.save(sequence_path(bundle.artifacts, seed))
        seq_meta = {k: v for k, v in seq.meta.items() if k != "history"}

        iso_scores = {t.trace_id: iso.score_rows(features[t.trace_id]) for t in val_traces}
        seq_scores = {t.trace_id: seq.predict_all(features[t.trace_id]) for t in val_traces}
        max_scores = {k: np.maximum(iso_scores[k], seq_scores[k]) for k in iso_scores}
        val_sets = {
            "isolation": _val_scores(val_traces, iso_scores),
            "sequence": _val_scores(val_traces, seq_scores),
            "max": _val_scores(val_traces, max_scores),
        }
        chosen = {k: choose_thresholds(v, sel.target_session_fpr) for k, v in val_sets.items()}
        gray = {}
        for k, v in val_sets.items():
            high = choose_thresholds(v, sel.gray_high_session_fpr)
            low = min(choose_thresholds(v, sel.gray_low_session_fpr), high)
            gray[k] = {"low": low, "high": high}
        report.thresholds[seed] = Thresholds(
            isolation=chosen["isolation"],
            sequence=chosen["sequence"],
            max=chosen["max"],
            judge=bundle.leash.detectors.judge.block_threshold,
            gray=gray,
        )
        report.val_metrics[seed] = {k: _val_summary(v, chosen[k]) for k, v in val_sets.items()}
        log.info("seed_trained", seed=seed, thresholds=chosen, val=report.val_metrics[seed])

    serve_seed = bundle.leash.detectors.model_seed
    if serve_seed not in report.thresholds:
        serve_seed = exp.training.seeds[0]
    report.thresholds[serve_seed].save(bundle.artifacts)
    per_seed = {str(s): vars(t) for s, t in report.thresholds.items()}
    (bundle.artifacts / "thresholds_per_seed.json").write_text(
        json.dumps(per_seed, indent=2), encoding="utf-8"
    )
    provenance = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "smoke": smoke,
        "leash_version": __version__,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "sklearn": sklearn.__version__,
        "feature_signature": extractor.signature(),
        "embedder": extractor.embedder_id,
        "config_hash": config_hash(exp, bundle.leash),
        "n_traces": len(bundle.traces),
        "seeds": exp.training.seeds,
        "serve_seed": serve_seed,
    }
    (bundle.artifacts / "provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )

    cards = bundle.artifacts / "model_cards"
    cards.mkdir(parents=True, exist_ok=True)
    common = {"signature": extractor.signature(), "n_features": extractor.dim}
    (cards / "isolation.md").write_text(
        _model_card(
            "isolation",
            bundle,
            report,
            {
                **common,
                "params": exp.training.isolation.model_dump(),
                "n_train": f"{benign_matrix.shape[0]} benign step rows",
                "notes": "Fitted on per-step feature rows of clean benign train traces only "
                "(no attack data). Scores are logistic-calibrated so 0.5 sits at the 95th "
                "percentile of benign training anomaly.",
            },
        ),
        encoding="utf-8",
    )
    (cards / "sequence.md").write_text(
        _model_card(
            "sequence",
            bundle,
            report,
            {
                **common,
                "params": exp.training.sequence.model_dump(),
                "n_train": f"{len(train_examples)} sequences",
                "notes": "Masked BCE with pos_weight class balancing and early stopping on "
                f"validation loss. "
                f"Last seed: {json.dumps(seq_meta)}",
            },
        ),
        encoding="utf-8",
    )
    log.info(
        "training_done", artifacts=str(bundle.artifacts), seconds=round(time.time() - started, 1)
    )
    return report


def main() -> None:
    """``python -m experiments.train`` (same as ``leash train``)."""
    from leash.config import load_experiment_config

    train(load_experiment_config(Path("configs/experiment.yaml")))


if __name__ == "__main__":
    main()
