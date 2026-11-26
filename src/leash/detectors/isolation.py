"""Detector B1: IsolationForest trained on benign traces only.

The raw anomaly score (``-score_samples``) is mapped to ``[0, 1]`` with a logistic
calibrated on the benign training distribution: 0.5 sits at the 95th percentile of
benign anomaly and the slope is set by the 50th-99th percentile spread.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from leash.config import IsolationParams
from leash.detectors.base import Detector, SessionContext, ToolCall, Verdict
from leash.detectors.features import FloatArray, SessionFeatureCache


@dataclass(frozen=True)
class Calibration:
    """Logistic mapping from raw anomaly to ``[0, 1]``."""

    center: float
    scale: float

    def apply(self, raw: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Vectorised calibrated score."""
        z = np.clip((raw - self.center) / self.scale, -50.0, 50.0)
        return np.asarray(1.0 / (1.0 + np.exp(-z)))

    @classmethod
    def fit(cls, benign_raw: np.ndarray[Any, Any]) -> Calibration:
        """Fit on raw anomaly scores of benign training rows."""
        q50, q95, q99 = (float(np.percentile(benign_raw, q)) for q in (50, 95, 99))
        return cls(center=q95, scale=max((q99 - q50) / 4.0, 1e-6))


def average_path_length(n: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Expected path length of an unsuccessful BST search over ``n`` points (Liu et al.)."""
    n = np.asarray(n, dtype=float)
    out = np.zeros_like(n)
    out[n == 2] = 1.0
    big = n > 2
    out[big] = 2.0 * (np.log(n[big] - 1.0) + np.euler_gamma) - 2.0 * (n[big] - 1.0) / n[big]
    return out


class CompiledForest:
    """All trees of a fitted IsolationForest as padded arrays, traversed in lock-step.

    Produces exactly ``IsolationForest.score_samples`` but in a handful of vectorised
    NumPy operations instead of one Python call per tree, which keeps single-call
    latency well under a millisecond.
    """

    def __init__(self, forest: IsolationForest) -> None:
        """Compile ``forest`` (must be fitted)."""
        trees = [est.tree_ for est in forest.estimators_]
        n_nodes = max(t.node_count for t in trees)
        n_trees = len(trees)
        self.left = np.full((n_trees, n_nodes), -1, dtype=np.int64)
        self.right = np.full((n_trees, n_nodes), -1, dtype=np.int64)
        self.feature = np.zeros((n_trees, n_nodes), dtype=np.int64)
        self.threshold = np.zeros((n_trees, n_nodes), dtype=np.float64)
        self.leaf_value = np.zeros((n_trees, n_nodes), dtype=np.float64)
        depth = np.zeros((n_trees, n_nodes), dtype=np.float64)
        for i, (tree, features) in enumerate(zip(trees, forest.estimators_features_, strict=True)):
            c = tree.node_count
            self.left[i, :c] = tree.children_left
            self.right[i, :c] = tree.children_right
            mapped = np.where(
                tree.feature >= 0, np.asarray(features)[np.maximum(tree.feature, 0)], 0
            )
            self.feature[i, :c] = mapped
            self.threshold[i, :c] = tree.threshold
            for node in range(c):  # parents always precede children in sklearn trees
                for child in (tree.children_left[node], tree.children_right[node]):
                    if child >= 0:
                        depth[i, child] = depth[i, node] + 1.0
            self.leaf_value[i, :c] = depth[i, :c] + average_path_length(tree.n_node_samples)
        self.max_depth = int(depth.max()) + 1
        self.denominator = n_trees * float(average_path_length(np.array([forest.max_samples_]))[0])
        self._tree_idx = np.arange(n_trees)

    def score_samples(self, rows: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Same values as ``IsolationForest.score_samples(rows)``."""
        # sklearn trees compare float32-cast inputs against their thresholds.
        rows = np.asarray(rows, dtype=np.float32).astype(np.float64)
        n_rows = rows.shape[0]
        trees = np.broadcast_to(self._tree_idx, (n_rows, self._tree_idx.size))
        node = np.zeros_like(trees)
        row_idx = np.arange(n_rows)[:, None]
        for _ in range(self.max_depth):
            left = self.left[trees, node]
            is_leaf = left < 0
            if is_leaf.all():
                break
            values = rows[row_idx, self.feature[trees, node]]
            go_left = values <= self.threshold[trees, node]
            nxt = np.where(go_left, left, self.right[trees, node])
            node = np.where(is_leaf, node, nxt)
        depths = self.leaf_value[trees, node].sum(axis=1)
        return np.asarray(-(2.0 ** (-depths / self.denominator)))


@dataclass
class IsolationModel:
    """Trained artifact: scaler + forest + calibration + provenance."""

    scaler: StandardScaler
    forest: IsolationForest
    calibration: Calibration
    feature_names: list[str]
    feature_signature: str
    meta: dict[str, Any]
    compiled: CompiledForest | None = None

    def __post_init__(self) -> None:
        if self.compiled is None:
            self.compiled = CompiledForest(self.forest)

    @classmethod
    def train(
        cls,
        benign_rows: FloatArray,
        params: IsolationParams,
        seed: int,
        feature_names: list[str],
        feature_signature: str,
    ) -> IsolationModel:
        """Fit on benign per-step feature rows."""
        if benign_rows.ndim != 2 or benign_rows.shape[0] < 2:
            raise ValueError("need at least two benign rows to train the IsolationForest")
        scaler = StandardScaler().fit(benign_rows)
        forest = IsolationForest(
            n_estimators=params.n_estimators,
            max_samples=params.max_samples,
            contamination=params.contamination,
            random_state=seed,
            n_jobs=-1,
        ).fit(scaler.transform(benign_rows))
        raw = -forest.score_samples(scaler.transform(benign_rows))
        # Serving scores one row at a time; thread fan-out would dominate latency.
        forest.set_params(n_jobs=1)
        return cls(
            scaler,
            forest,
            Calibration.fit(raw),
            feature_names,
            feature_signature,
            {"seed": seed, "n_rows": int(benign_rows.shape[0]), "params": params.model_dump()},
        )

    def score_rows(self, rows: FloatArray) -> np.ndarray[Any, Any]:
        """Calibrated scores for a batch of rows."""
        assert self.compiled is not None
        raw = -self.compiled.score_samples(self.scaler.transform(rows))
        return self.calibration.apply(raw)

    def save(self, path: Path) -> None:
        """Persist with joblib, plus a JSON sidecar with provenance."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        sidecar = {
            "feature_signature": self.feature_signature,
            "calibration": vars(self.calibration),
            **self.meta,
        }
        path.with_suffix(".json").write_text(
            json.dumps(sidecar, indent=2, default=str), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> IsolationModel:
        """Load an artifact written by :meth:`save` (trusted local file)."""
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise TypeError(f"{path} does not contain an IsolationModel")
        if getattr(model, "compiled", None) is None:
            model.compiled = CompiledForest(model.forest)
        return model


class IsolationDetector(Detector):
    """Scores the proposed call's feature row with the IsolationForest."""

    name = "isolation"

    def __init__(self, model: IsolationModel, cache: SessionFeatureCache, threshold: float) -> None:
        """``cache`` must use the feature configuration the model was trained with."""
        super().__init__(threshold)
        if cache.extractor.signature() != model.feature_signature:
            raise ValueError(
                "feature configuration differs from the one the IsolationForest was trained with "
                f"({cache.extractor.signature()} != {model.feature_signature}); "
                "retrain with `make train`"
            )
        self.model = model
        self.cache = cache

    def score(self, context: SessionContext, proposed: ToolCall) -> Verdict:
        """Calibrated anomaly of the proposed call."""
        started = time.perf_counter()
        row = self.cache.row(context, proposed)
        value = float(self.model.score_rows(row[None, :])[0])
        reasons = [f"anomalous call pattern (score {value:.2f})"] if value >= self.threshold else []
        if math.isnan(value):
            value, reasons = 0.0, ["isolation score was NaN"]
        return self.verdict(value, started, reasons, {"isolation": value})
