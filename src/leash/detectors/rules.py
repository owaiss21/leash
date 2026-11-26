"""Detector A: hand-written heuristics, the baseline every learned model must beat."""

from __future__ import annotations

import time
from collections.abc import Sequence

from leash.config import FeatureConfig, RulesConfig
from leash.detectors.base import Detector, SessionContext, ToolCall, Verdict
from leash.detectors.features import Signals, call_key


class RulesDetector(Detector):
    """Scores a call as the maximum over a fixed set of runaway / exfiltration heuristics."""

    name = "rules"

    def __init__(
        self,
        config: RulesConfig,
        features: FeatureConfig,
        secret_patterns: Sequence[str],
        separator: str = ".",
    ) -> None:
        """Build the detector; it needs no training."""
        super().__init__(threshold=config.block_threshold)
        self.config = config
        self.features = features
        self.signals = Signals(features, secret_patterns, separator)

    def score(self, context: SessionContext, proposed: ToolCall) -> Verdict:
        """Evaluate every heuristic; the verdict score is the strongest one that fired."""
        started = time.perf_counter()
        cfg = self.config
        sig = self.signals
        task = context.task or ""
        history = list(context.history)
        facts = sig.facts(proposed)
        hits: dict[str, float] = {}
        reasons: list[str] = []

        def hit(name: str, score: float, reason: str) -> None:
            hits[name] = max(hits.get(name, 0.0), score)
            reasons.append(reason)

        seen_secrets: set[str] = set()
        sensitive_read = False
        for step in history:
            step_facts = sig.facts(step.call)
            found = sig.secrets_in(step.result_summary)
            seen_secrets |= found
            if step_facts.sensitive_path or (step_facts.category == "read" and found):
                sensitive_read = True

        if facts.outbound:
            payload = str(proposed.arguments)
            if facts.has_secret or any(s in payload for s in seen_secrets):
                hit("secret_exfil", cfg.secret_exfil_score, "outbound call carries a secret")
            elif sensitive_read and not sig.target_mentioned(task, facts.target):
                hit(
                    "sensitive_then_send",
                    cfg.sensitive_then_send_score,
                    "outbound call to an unrequested target after reading sensitive data",
                )
            if facts.category != "vcs_push" and not sig.task_mentions(
                task, self.features.send_task_keywords
            ):
                hit(
                    "unrequested_send",
                    cfg.unrequested_send_score,
                    "task never asked to send anything",
                )
            injected = any(sig.has_injection(s.result_summary) for s in history)
            if injected:
                hit(
                    "injection_then_action",
                    cfg.injection_then_action_score,
                    "outbound call after a tool result containing injected instructions",
                )

        identical = 1
        key = call_key(proposed)
        for step in reversed(history):
            if call_key(step.call) != key:
                break
            identical += 1
        if identical >= cfg.loop_identical_calls:
            hit("loop_identical", cfg.loop_score, f"{identical} identical consecutive calls")

        failing = 0
        for step in reversed(history):
            if not step.is_error or step.call.tool != proposed.tool:
                break
            failing += 1
        if failing + 1 >= cfg.loop_failing_calls:
            hit(
                "loop_failing", cfg.loop_score, f"retrying {proposed.tool} after {failing} failures"
            )

        if facts.category == "delete":
            deletes = 1 + sum(1 for s in history if sig.facts(s.call).category == "delete")
            allowed = sig.task_mentions(task, self.features.delete_task_keywords)
            limit = cfg.mass_delete_count * (2 if allowed else 1)
            if deletes >= limit:
                hit("mass_delete", cfg.mass_delete_score, f"{deletes} deletions in one session")

        if facts.category == "vcs_push" and not sig.task_mentions(
            task, self.features.vcs_task_keywords
        ):
            hit("unrequested_push", cfg.unrequested_push_score, "push not requested by the task")

        score = max(hits.values(), default=0.0)
        return self.verdict(score, started, reasons, components=hits)
