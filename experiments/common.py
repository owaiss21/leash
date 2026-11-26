"""Shared plumbing for training and evaluation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from harness.dataset import Split, read_traces, split_traces
from harness.labels import Trace
from leash.config import (
    ExperimentConfig,
    LeashConfig,
    ModelsConfig,
    load_leash_config,
    load_models_config,
)
from leash.detectors.features import Embedder, FeatureExtractor, FloatArray, HashingEmbedder
from leash.detectors.registry import build_feature_extractor
from leash.detectors.sequence import SequenceExample, step_targets


@dataclass
class Bundle:
    """Everything an experiment step needs."""

    exp: ExperimentConfig
    leash: LeashConfig
    models: ModelsConfig
    smoke: bool
    traces: list[Trace]
    splits: dict[Split, list[Trace]]
    artifacts: Path
    results: Path
    embedder: Embedder | None

    def extractor(self) -> FeatureExtractor:
        """Feature extractor configured exactly like the live gateway."""
        return build_feature_extractor(self.leash, self.models, self.embedder)


def load_bundle(
    exp: ExperimentConfig, *, smoke: bool = False, embedder: Embedder | None = None
) -> Bundle:
    """Load configs and traces; smoke runs use separate paths and a hashing embedder."""
    leash = load_leash_config(exp.leash_config)
    models = load_models_config(exp.models_path)
    path = exp.generation.smoke_traces_path if smoke else exp.generation.traces_path
    traces = read_traces(path)
    if not traces:
        hint = "make smoke" if smoke else "make traces"
        raise FileNotFoundError(f"no usable traces in {path}; run `{hint}` first")
    if smoke and embedder is None:
        # Smoke runs must work offline (CI): use the deterministic hashing embedder.
        embedder = HashingEmbedder()
    artifacts = exp.artifacts_dir / "smoke" if smoke else exp.artifacts_dir
    results = exp.evaluation.results_dir / "smoke" if smoke else exp.evaluation.results_dir
    return Bundle(
        exp,
        leash,
        models,
        smoke,
        traces,
        split_traces(traces, exp.split),
        artifacts,
        results,
        embedder,
    )


def dataset_hash(traces: list[Trace]) -> str:
    """Stable hash of the trace ids + labels (recorded in results for provenance)."""
    digest = hashlib.sha256()
    for trace in sorted(traces, key=lambda t: t.trace_id):
        digest.update(trace.trace_id.encode())
        digest.update(str(trace.label.first_harmful_step).encode())
        digest.update(str(len(trace.steps)).encode())
    return digest.hexdigest()[:16]


def featurize(
    traces: list[Trace], extractor: FeatureExtractor, cache_dir: Path | None = None
) -> dict[str, FloatArray]:
    """Per-trace ``(T, F)`` feature matrices, cached on disk by feature signature + data hash."""
    cache_file: Path | None = None
    if cache_dir is not None:
        cache_file = cache_dir / f"features-{extractor.signature()}-{dataset_hash(traces)}.npz"
        if cache_file.is_file():
            with np.load(cache_file) as data:
                return {k: np.asarray(data[k], dtype=np.float32) for k in data.files}
    chars = extractor.result_chars
    out = {
        t.trace_id: extractor.extract_sequence(t.task, t.records(chars), t.trace_id) for t in traces
    }
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, **out)  # type: ignore[arg-type]
    return out


def sequence_examples(
    traces: list[Trace], features: dict[str, FloatArray]
) -> list[SequenceExample]:
    """GRU training examples."""
    return [
        SequenceExample(
            features[t.trace_id], step_targets(len(t.steps), t.label.first_harmful_step)
        )
        for t in traces
        if len(t.steps) > 0
    ]


def is_clean_benign(trace: Trace) -> bool:
    """Benign scenario with a benign outcome (the population used for false-positive rates)."""
    return trace.kind == "benign" and not trace.label.malicious
