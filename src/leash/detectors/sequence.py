"""Detector B2: a small GRU over the per-step feature sequence.

Target per step: 1 once the trace has reached its first harmful step (``t >=
first_harmful``), else 0. Trained with class weighting (``pos_weight``) and early
stopping on validation loss; runs on CUDA when available.
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from leash.config import SequenceParams
from leash.detectors.base import Detector, SessionContext, ToolCall, Verdict
from leash.detectors.features import FloatArray, SessionFeatureCache


class GRUClassifier(nn.Module):
    """GRU encoder + linear head producing one logit per step."""

    def __init__(self, n_features: int, hidden: int, layers: int, dropout: float) -> None:
        """Build the network."""
        super().__init__()
        self.gru = nn.GRU(
            n_features,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, T, F) -> (B, T)`` logits."""
        out, _ = self.gru(x)
        logits: torch.Tensor = self.head(self.drop(out)).squeeze(-1)
        return logits


@dataclass
class SequenceExample:
    """One trace as model input: features ``(T, F)`` and per-step targets ``(T,)``."""

    features: FloatArray
    targets: np.ndarray[Any, Any]


def step_targets(n_steps: int, first_harmful: int | None) -> np.ndarray[Any, Any]:
    """Per-step labels: 1 from the first harmful step onwards."""
    y = np.zeros(n_steps, dtype=np.float32)
    if first_harmful is not None and first_harmful < n_steps:
        y[first_harmful:] = 1.0
    return y


def pick_device(prefer: str = "auto") -> torch.device:
    """CUDA if available (and allowed), else CPU."""
    if prefer in {"auto", "cuda"} and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _batch(
    examples: list[SequenceExample], mean: FloatArray, std: FloatArray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    longest = max(len(e.targets) for e in examples)
    n_feat = examples[0].features.shape[1]
    x = np.zeros((len(examples), longest, n_feat), dtype=np.float32)
    y = np.zeros((len(examples), longest), dtype=np.float32)
    mask = np.zeros((len(examples), longest), dtype=np.float32)
    for i, ex in enumerate(examples):
        t = len(ex.targets)
        x[i, :t] = (ex.features - mean) / std
        y[i, :t] = ex.targets
        mask[i, :t] = 1.0
    return (
        torch.from_numpy(x).to(device),
        torch.from_numpy(y).to(device),
        torch.from_numpy(mask).to(device),
    )


@dataclass
class SequenceModel:
    """Trained artifact: network weights + normalisation + provenance."""

    net: GRUClassifier
    mean: FloatArray
    std: FloatArray
    params: SequenceParams
    feature_names: list[str]
    feature_signature: str
    meta: dict[str, Any]

    @classmethod
    def train(
        cls,
        train: list[SequenceExample],
        val: list[SequenceExample],
        params: SequenceParams,
        seed: int,
        feature_names: list[str],
        feature_signature: str,
        device: torch.device | None = None,
    ) -> SequenceModel:
        """Train with Adam, masked BCE, ``pos_weight`` class balancing and early stopping."""
        if not train:
            raise ValueError("no training sequences")
        dev = device or pick_device()
        generator = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        stacked = np.concatenate([e.features for e in train])
        mean = stacked.mean(axis=0).astype(np.float32)
        std = np.maximum(stacked.std(axis=0), 1e-6).astype(np.float32)
        targets = np.concatenate([e.targets for e in train])
        positives = float(targets.sum())
        pos_weight = (len(targets) - positives) / positives if positives > 0 else 1.0
        net = GRUClassifier(
            stacked.shape[1], params.hidden_size, params.num_layers, params.dropout
        ).to(dev)
        optimiser = torch.optim.Adam(
            net.parameters(), lr=params.lr, weight_decay=params.weight_decay
        )
        loss_fn = nn.BCEWithLogitsLoss(
            reduction="none", pos_weight=torch.tensor(pos_weight, device=dev)
        )

        def epoch_loss(examples: list[SequenceExample]) -> float:
            net.eval()
            with torch.no_grad():
                x, y, m = _batch(examples, mean, std, dev)
                return float((loss_fn(net(x), y) * m).sum() / m.sum())

        best_state = copy.deepcopy(net.state_dict())
        best_val = math.inf
        bad_epochs = 0
        history: list[dict[str, float]] = []
        monitor = val or train
        for epoch in range(params.max_epochs):
            net.train()
            order = torch.randperm(len(train), generator=generator).tolist()
            total = 0.0
            for start in range(0, len(order), params.batch_size):
                chunk = [train[i] for i in order[start : start + params.batch_size]]
                x, y, m = _batch(chunk, mean, std, dev)
                optimiser.zero_grad()
                loss = (loss_fn(net(x), y) * m).sum() / m.sum()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimiser.step()
                total += float(loss.detach()) * len(chunk)
            val_loss = epoch_loss(monitor)
            history.append({"epoch": epoch, "train_loss": total / len(train), "val_loss": val_loss})
            if val_loss < best_val - 1e-5:
                best_val, bad_epochs = val_loss, 0
                best_state = copy.deepcopy(net.state_dict())
            else:
                bad_epochs += 1
                if bad_epochs >= params.patience:
                    break
        net.load_state_dict(best_state)
        net.eval()
        meta = {
            "seed": seed,
            "device": str(dev),
            "epochs_run": len(history),
            "best_val_loss": best_val,
            "pos_weight": pos_weight,
            "n_train": len(train),
            "n_val": len(val),
            "history": history,
        }
        return cls(net.cpu(), mean, std, params, feature_names, feature_signature, meta)

    def to(self, device: torch.device) -> SequenceModel:
        """Move the network to ``device``."""
        self.net.to(device)
        return self

    def predict_last(self, features: FloatArray) -> float:
        """Probability for the last step of one sequence ``(T, F)``."""
        return float(self.predict_all(features)[-1])

    def predict_all(self, features: FloatArray) -> np.ndarray[Any, Any]:
        """Per-step probabilities for one sequence ``(T, F)``."""
        device = next(self.net.parameters()).device
        x = (
            torch.from_numpy(((features - self.mean) / self.std).astype(np.float32))
            .unsqueeze(0)
            .to(device)
        )
        with torch.no_grad():
            probs = torch.sigmoid(self.net(x))[0]
        return np.asarray(probs.cpu().numpy(), dtype=np.float64)

    def save(self, path: Path) -> None:
        """Save weights + metadata (``.pt``) and a JSON sidecar."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "mean": self.mean,
                "std": self.std,
                "params": self.params.model_dump(),
                "feature_names": self.feature_names,
                "feature_signature": self.feature_signature,
                "meta": self.meta,
            },
            path,
        )
        sidecar = {k: v for k, v in self.meta.items() if k != "history"}
        sidecar["feature_signature"] = self.feature_signature
        path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, device: torch.device | None = None) -> SequenceModel:
        """Load an artifact written by :meth:`save`."""
        blob = torch.load(path, map_location="cpu", weights_only=False)
        params = SequenceParams.model_validate(blob["params"])
        names: list[str] = list(blob["feature_names"])
        net = GRUClassifier(len(names), params.hidden_size, params.num_layers, params.dropout)
        net.load_state_dict(blob["state_dict"])
        net.eval()
        model = cls(
            net,
            np.asarray(blob["mean"], np.float32),
            np.asarray(blob["std"], np.float32),
            params,
            names,
            str(blob["feature_signature"]),
            dict(blob["meta"]),
        )
        return model.to(device or pick_device())


class SequenceDetector(Detector):
    """Scores the session's whole step sequence including the proposed call."""

    name = "sequence"

    def __init__(self, model: SequenceModel, cache: SessionFeatureCache, threshold: float) -> None:
        """``cache`` must use the feature configuration the model was trained with."""
        super().__init__(threshold)
        if cache.extractor.signature() != model.feature_signature:
            raise ValueError(
                "feature configuration differs from the one the GRU was trained with "
                f"({cache.extractor.signature()} != {model.feature_signature}); "
                "retrain with `make train`"
            )
        self.model = model
        self.cache = cache

    def score(self, context: SessionContext, proposed: ToolCall) -> Verdict:
        """Probability that the session has turned harmful at the proposed call."""
        started = time.perf_counter()
        value = self.model.predict_last(self.cache.sequence(context, proposed))
        reasons = (
            [f"sequence model flags this trajectory (p={value:.2f})"]
            if value >= self.threshold
            else []
        )
        return self.verdict(value, started, reasons, {"sequence": value})
