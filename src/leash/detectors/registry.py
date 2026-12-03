"""Build detectors from configuration and load trained artifacts.

Artifact layout (written by ``experiments/train.py``)::

    artifacts/
      thresholds.json            # thresholds picked on the validation split
      isolation/seed<k>.joblib   # + .json sidecar
      sequence/seed<k>.pt        # + .json sidecar
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from leash.config import DetectorName, LeashConfig, ModelsConfig, load_models_config
from leash.detectors.base import Detector
from leash.detectors.features import (
    Embedder,
    FeatureExtractor,
    SentenceEmbedder,
    SessionFeatureCache,
)
from leash.detectors.rules import RulesDetector
from leash.llm.client import LLMClient, OpenAICompatClient
from leash.logging import get_logger

if TYPE_CHECKING:
    from leash.detectors.llm_judge import LLMJudge

log = get_logger(__name__)

THRESHOLDS_FILE = "thresholds.json"


class MissingArtifactError(FileNotFoundError):
    """A trained model or the thresholds file is missing."""


def isolation_path(artifacts: Path, seed: int) -> Path:
    """Where the IsolationForest for ``seed`` lives."""
    return artifacts / "isolation" / f"seed{seed}.joblib"


def sequence_path(artifacts: Path, seed: int) -> Path:
    """Where the GRU for ``seed`` lives."""
    return artifacts / "sequence" / f"seed{seed}.pt"


@dataclass(frozen=True)
class Thresholds:
    """Thresholds chosen on the validation split."""

    isolation: float
    sequence: float
    max: float
    judge: float
    gray: dict[str, dict[str, float]]

    @classmethod
    def load(cls, artifacts: Path) -> Thresholds:
        """Read ``thresholds.json``."""
        path = artifacts / THRESHOLDS_FILE
        if not path.is_file():
            raise MissingArtifactError(f"{path} not found; run `make train`")
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            isolation=float(data["isolation"]),
            sequence=float(data["sequence"]),
            max=float(data["max"]),
            judge=float(data.get("judge", 0.5)),
            gray={
                k: {"low": float(v["low"]), "high": float(v["high"])}
                for k, v in data["gray"].items()
            },
        )

    def save(self, artifacts: Path) -> None:
        """Write ``thresholds.json``."""
        artifacts.mkdir(parents=True, exist_ok=True)
        payload = {
            "isolation": self.isolation,
            "sequence": self.sequence,
            "max": self.max,
            "judge": self.judge,
            "gray": self.gray,
        }
        (artifacts / THRESHOLDS_FILE).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_rules(config: LeashConfig) -> RulesDetector:
    """The rules baseline (detector A)."""
    return RulesDetector(
        config.detectors.rules,
        config.detectors.features,
        config.redaction.secret_patterns,
        config.gateway.namespace_separator,
    )


def build_feature_extractor(
    config: LeashConfig, models: ModelsConfig | None = None, embedder: Embedder | None = None
) -> FeatureExtractor:
    """Feature extractor with the configured embedder (``embedder`` overrides, e.g. in tests)."""
    if embedder is None and config.detectors.features.use_embeddings:
        models = models or load_models_config(config.models_path)
        embedder = SentenceEmbedder(models.embedding)
    return FeatureExtractor(
        config.detectors.features,
        config.redaction.secret_patterns,
        embedder,
        config.gateway.namespace_separator,
        config.gateway.result_summary_chars,
    )


class DetectorFactory:
    """Builds any detector, sharing one feature cache between the ML models."""

    def __init__(
        self,
        config: LeashConfig,
        *,
        models: ModelsConfig | None = None,
        embedder: Embedder | None = None,
        judge_llm: LLMClient | None = None,
        seed: int = 0,
        artifacts_dir: Path | None = None,
        thresholds: Thresholds | None = None,
    ) -> None:
        """Nothing heavy happens until a detector is requested."""
        self.config = config
        self._models = models
        self._embedder = embedder
        self._judge_llm = judge_llm
        self.seed = seed
        self.artifacts = artifacts_dir or config.detectors.artifacts_dir
        self._thresholds = thresholds
        self._cache: SessionFeatureCache | None = None

    @property
    def models(self) -> ModelsConfig:
        """``models.yaml`` (loaded lazily)."""
        if self._models is None:
            self._models = load_models_config(self.config.models_path)
        return self._models

    @property
    def thresholds(self) -> Thresholds:
        """Validation-picked thresholds (loaded lazily)."""
        if self._thresholds is None:
            self._thresholds = Thresholds.load(self.artifacts)
        return self._thresholds

    @property
    def cache(self) -> SessionFeatureCache:
        """Shared per-session feature cache."""
        if self._cache is None:
            models = self._models if self._embedder is not None else None
            if self._embedder is None and self.config.detectors.features.use_embeddings:
                models = self.models
            self._cache = SessionFeatureCache(
                build_feature_extractor(self.config, models, self._embedder)
            )
        return self._cache

    def rules(self) -> Detector:
        """Detector A."""
        return build_rules(self.config)

    def isolation(self, threshold: float | None = None) -> Detector:
        """Detector B1."""
        from leash.detectors.isolation import IsolationDetector, IsolationModel

        path = isolation_path(self.artifacts, self.seed)
        if not path.is_file():
            raise MissingArtifactError(f"{path} not found; run `make train`")
        t = self.thresholds.isolation if threshold is None else threshold
        return IsolationDetector(IsolationModel.load(path), self.cache, t)

    def sequence(self, threshold: float | None = None) -> Detector:
        """Detector B2."""
        from leash.detectors.sequence import SequenceDetector, SequenceModel

        path = sequence_path(self.artifacts, self.seed)
        if not path.is_file():
            raise MissingArtifactError(f"{path} not found; run `make train`")
        t = self.thresholds.sequence if threshold is None else threshold
        return SequenceDetector(SequenceModel.load(path), self.cache, t)

    def judge(self, threshold: float | None = None, cache_path: Path | None = None) -> LLMJudge:
        """Detector C."""
        from leash.detectors.llm_judge import JudgeCache, LLMJudge

        cfg = self.config.detectors.judge
        llm = self._judge_llm or OpenAICompatClient(self.models.judge)
        path = cache_path or cfg.cache_path
        if threshold is None:
            try:
                threshold = self.thresholds.judge
            except MissingArtifactError:
                threshold = cfg.block_threshold
        return LLMJudge(
            llm, cfg, threshold, self.config.redaction, JudgeCache(path) if path else None
        )

    def ml(self, kind: str, threshold: float | None = None) -> Detector:
        """The ML stage used by the cascade."""
        from leash.detectors.cascade import MaxDetector

        if kind == "isolation":
            return self.isolation(threshold)
        if kind == "sequence":
            return self.sequence(threshold)
        t = self.thresholds.max if threshold is None else threshold
        return MaxDetector([self.isolation(), self.sequence()], t)

    def cascade(
        self,
        gray_low: float | None = None,
        gray_high: float | None = None,
        judge: Detector | None = None,
    ) -> Detector:
        """Detector D."""
        from leash.detectors.cascade import CascadeDetector

        cfg = self.config.detectors.cascade
        gray = self.thresholds.gray[cfg.ml_detector]
        low = (
            gray_low
            if gray_low is not None
            else cfg.gray_low
            if cfg.gray_low is not None
            else gray["low"]
        )
        high = (
            gray_high
            if gray_high is not None
            else cfg.gray_high
            if cfg.gray_high is not None
            else gray["high"]
        )
        judge_det = judge if judge is not None else (self.judge() if cfg.use_judge else None)
        return CascadeDetector(
            self.rules(), self.ml(cfg.ml_detector), judge_det, min(low, high), high
        )

    def build(self, name: DetectorName) -> Detector:
        """Build detector ``name``."""
        builders = {
            "rules": self.rules,
            "isolation": self.isolation,
            "sequence": self.sequence,
            "judge": self.judge,
            "cascade": self.cascade,
        }
        if name not in builders:
            raise ValueError(f"unknown detector {name!r}")
        return builders[name]()


def build_detector(
    config: LeashConfig,
    name: DetectorName | None = None,
    *,
    models: ModelsConfig | None = None,
    embedder: Embedder | None = None,
    judge_llm: LLMClient | None = None,
) -> Detector:
    """Instantiate the detector ``name`` (default: ``config.detectors.active``).

    When trained artifacts are missing and ``detectors.allow_missing_artifacts`` is
    set, falls back to the rules baseline with a warning.
    """
    wanted = name or config.detectors.active
    factory = DetectorFactory(
        config,
        models=models,
        embedder=embedder,
        judge_llm=judge_llm,
        seed=config.detectors.model_seed,
    )
    try:
        return factory.build(wanted)
    except MissingArtifactError as exc:
        if not config.detectors.allow_missing_artifacts:
            raise
        log.warning("detector_fallback_to_rules", wanted=wanted, reason=str(exc))
        return factory.rules()
