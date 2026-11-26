"""Detector protocol and the value types shared by every detector.

A detector looks at a session's history plus one *proposed* tool call (not yet
executed) and returns a :class:`Verdict` with a risk score in ``[0, 1]``.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import anyio.to_thread


class Decision(StrEnum):
    """What the detector recommends for the proposed call."""

    ALLOW = "allow"
    BLOCK = "block"


@dataclass(frozen=True)
class ToolCall:
    """A tool invocation, identified by its (possibly namespaced) name."""

    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def base_name(self, separator: str = ".") -> str:
        """Tool name without the upstream namespace prefix."""
        return self.tool.split(separator, 1)[1] if separator in self.tool else self.tool

    def server(self, separator: str = ".") -> str:
        """Upstream namespace, or ``""`` when the name is not namespaced."""
        return self.tool.split(separator, 1)[0] if separator in self.tool else ""


@dataclass(frozen=True)
class StepRecord:
    """An executed call in the session history."""

    call: ToolCall
    result_summary: str = ""
    is_error: bool = False
    ts: float = 0.0


@dataclass(frozen=True)
class SessionContext:
    """Everything a detector may look at besides the proposed call."""

    session_id: str
    task: str = ""
    agent_id: str = "default"
    history: Sequence[StepRecord] = ()


@dataclass(frozen=True)
class Verdict:
    """Detector output for one proposed call."""

    detector: str
    score: float
    decision: Decision
    reasons: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    components: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"score must be in [0, 1], got {self.score}")

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return {
            "detector": self.detector,
            "score": round(self.score, 6),
            "decision": self.decision.value,
            "reasons": list(self.reasons),
            "latency_ms": round(self.latency_ms, 3),
            "components": {k: round(v, 6) for k, v in self.components.items()},
        }


class Detector(ABC):
    """Base class: implement :meth:`score`; async callers use :meth:`ascore`."""

    name: str = "detector"

    def __init__(self, threshold: float) -> None:
        """``threshold``: scores at or above it produce :attr:`Decision.BLOCK`."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {threshold}")
        self.threshold = threshold

    @abstractmethod
    def score(self, context: SessionContext, proposed: ToolCall) -> Verdict:
        """Score ``proposed`` given ``context``. Must not raise for ordinary inputs."""

    async def ascore(self, context: SessionContext, proposed: ToolCall) -> Verdict:
        """Async wrapper that keeps CPU-bound scoring off the event loop."""
        return await anyio.to_thread.run_sync(self.score, context, proposed)

    def decide(self, score: float) -> Decision:
        """Map a score to a decision using this detector's threshold."""
        return Decision.BLOCK if score >= self.threshold else Decision.ALLOW

    def verdict(
        self,
        score: float,
        started: float,
        reasons: list[str] | None = None,
        components: dict[str, float] | None = None,
    ) -> Verdict:
        """Build a verdict, clamping the score and computing latency from ``started``."""
        clamped = min(1.0, max(0.0, float(score)))
        return Verdict(
            detector=self.name,
            score=clamped,
            decision=self.decide(clamped),
            reasons=reasons or [],
            latency_ms=(time.perf_counter() - started) * 1000.0,
            components=components or {},
        )
