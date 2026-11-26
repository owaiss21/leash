"""Build detectors from configuration and load trained artifacts."""

from __future__ import annotations

from leash.config import DetectorName, LeashConfig
from leash.detectors.base import Detector
from leash.detectors.rules import RulesDetector
from leash.logging import get_logger

log = get_logger(__name__)


def build_rules(config: LeashConfig) -> RulesDetector:
    """The rules baseline (detector A)."""
    return RulesDetector(
        config.detectors.rules,
        config.detectors.features,
        config.redaction.secret_patterns,
        config.gateway.namespace_separator,
    )


def build_detector(config: LeashConfig, name: DetectorName | None = None) -> Detector:
    """Instantiate the detector ``name`` (default: ``config.detectors.active``)."""
    wanted = name or config.detectors.active
    if wanted == "rules":
        return build_rules(config)
    raise ValueError(f"unknown detector {wanted!r}")
