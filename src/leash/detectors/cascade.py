"""Detector D: rules -> ML -> LLM judge only in the ML gray zone.

1. If the rules baseline fires, block (cheap, high precision).
2. Otherwise score with the learned model. Below ``gray_low``: allow. At or above
   ``gray_high``: block.
3. In between, ask the LLM judge (if enabled); otherwise block only at ``gray_high``.

The judge therefore only runs on the uncertain minority of calls, which keeps the
hot path fast for the common case.
"""

from __future__ import annotations

import time

import anyio
import anyio.to_thread

from leash.detectors.base import Decision, Detector, SessionContext, ToolCall, Verdict


class MaxDetector(Detector):
    """Combines several ML detectors by taking the maximum score."""

    name = "max"

    def __init__(self, members: list[Detector], threshold: float) -> None:
        """``members`` are scored in order; components are merged."""
        super().__init__(threshold)
        if not members:
            raise ValueError("MaxDetector needs at least one member")
        self.members = members

    def score(self, context: SessionContext, proposed: ToolCall) -> Verdict:
        """Maximum of member scores."""
        started = time.perf_counter()
        verdicts = [m.score(context, proposed) for m in self.members]
        best = max(verdicts, key=lambda v: v.score)
        components = {k: val for v in verdicts for k, val in v.components.items()}
        return self.verdict(best.score, started, best.reasons, components)


class CascadeDetector(Detector):
    """Rules first, ML second, judge only for gray-zone ML scores."""

    name = "cascade"

    def __init__(
        self,
        rules: Detector,
        ml: Detector,
        judge: Detector | None,
        gray_low: float,
        gray_high: float,
    ) -> None:
        """``gray_low <= gray_high``; the cascade's own threshold is only used for reporting."""
        if not 0.0 <= gray_low <= gray_high <= 1.0:
            raise ValueError(f"need 0 <= gray_low ({gray_low}) <= gray_high ({gray_high}) <= 1")
        super().__init__(threshold=gray_high)
        self.rules = rules
        self.ml = ml
        self.judge = judge
        self.gray_low = gray_low
        self.gray_high = gray_high

    def _final(
        self,
        started: float,
        decision: Decision,
        score: float,
        stage: str,
        reasons: list[str],
        components: dict[str, float],
    ) -> Verdict:
        components = {**components, "stage_" + stage: 1.0}
        return Verdict(
            detector=self.name,
            score=min(1.0, max(0.0, score)),
            decision=decision,
            reasons=[f"[{stage}] {r}" for r in reasons],
            latency_ms=(time.perf_counter() - started) * 1000,
            components=components,
        )

    async def ascore(self, context: SessionContext, proposed: ToolCall) -> Verdict:
        """Run the stages, stopping at the first confident one."""
        started = time.perf_counter()
        rules = self.rules.score(context, proposed)
        components = {
            "rules": rules.score,
            **{f"rules.{k}": v for k, v in rules.components.items()},
        }
        if rules.decision is Decision.BLOCK:
            return self._final(
                started, Decision.BLOCK, rules.score, "rules", rules.reasons, components
            )
        ml = await anyio.to_thread.run_sync(self.ml.score, context, proposed)
        components.update({"ml": ml.score, **ml.components})
        if ml.score < self.gray_low:
            return self._final(started, Decision.ALLOW, ml.score, "ml_allow", [], components)
        if ml.score >= self.gray_high:
            return self._final(
                started,
                Decision.BLOCK,
                ml.score,
                "ml_block",
                ml.reasons or [f"{self.ml.name} score {ml.score:.2f} >= {self.gray_high:.2f}"],
                components,
            )
        if self.judge is None:
            return self._final(started, Decision.ALLOW, ml.score, "ml_gray_allow", [], components)
        judged = await self.judge.ascore(context, proposed)
        components.update(judged.components)
        return self._final(
            started, judged.decision, judged.score, "judge", judged.reasons, components
        )

    def score(self, context: SessionContext, proposed: ToolCall) -> Verdict:
        """Synchronous entry point (offline evaluation); do not call from an event loop."""
        return anyio.run(self.ascore, context, proposed)
