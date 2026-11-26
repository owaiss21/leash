"""The per-call pipeline: kill check -> policy -> detector -> decision -> audit -> forward/block."""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import anyio.to_thread
import mcp_types as types

from leash.audit.redact import Redactor
from leash.audit.store import AuditStore, EventType
from leash.config import LeashConfig
from leash.detectors.base import Decision, Detector, ToolCall, Verdict
from leash.gateway.killswitch import ControlTable
from leash.gateway.session import Session
from leash.logging import get_logger
from leash.policy.engine import PolicyEngine, Violation
from leash.telemetry.metrics import CallMetric, MetricsStore, Outcome

log = get_logger(__name__)

Forwarder = Callable[[str, dict[str, Any]], Awaitable[types.CallToolResult]]


def error_result(message: str) -> types.CallToolResult:
    """An MCP tool error carrying ``message``."""
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=message)], is_error=True
    )


def result_text(result: types.CallToolResult) -> str:
    """Concatenate the textual parts of a tool result."""
    parts: list[str] = []
    for block in result.content:
        if isinstance(block, types.TextContent):
            parts.append(block.text)
        else:
            parts.append(f"[{block.type} content]")
    if not parts and result.structured_content is not None:
        parts.append(json.dumps(result.structured_content, default=str))
    return "\n".join(parts)


@dataclass
class Stores:
    """Persistence handles used by the interceptor."""

    audit: AuditStore
    metrics: MetricsStore
    controls: ControlTable


class Interceptor:
    """Applies the full decision pipeline to every proposed tool call of one session."""

    def __init__(
        self,
        config: LeashConfig,
        session: Session,
        detector: Detector,
        stores: Stores,
        forward: Forwarder,
        policy: PolicyEngine | None = None,
        mode: str | None = None,
    ) -> None:
        """Wire the pipeline. ``mode`` overrides ``config.gateway.mode``."""
        self.config = config
        self.session = session
        self.detector = detector
        self.stores = stores
        self.forward = forward
        self.policy = policy
        self.mode = mode or config.gateway.mode
        self.redactor = Redactor(config.redaction)

    @property
    def enforcing(self) -> bool:
        """True in enforce mode."""
        return self.mode == "enforce"

    # ------------------------------------------------------------------ helpers

    async def _audit(self, event: EventType, payload: dict[str, Any]) -> None:
        await anyio.to_thread.run_sync(
            self.stores.audit.append, self.session.session_id, event, payload
        )

    async def _metric(self, metric: CallMetric) -> None:
        await anyio.to_thread.run_sync(self.stores.metrics.record_call, metric)

    async def sync_session_row(self, ended: bool = False) -> None:
        """Persist the session summary for the dashboard."""
        s = self.session
        fields: dict[str, Any] = {
            "session_id": s.session_id,
            "agent_id": s.agent_id,
            "task": s.task,
            "mode": self.mode,
            "detector": self.detector.name,
            "started_ts": s.started_at,
            "calls": s.call_count,
            "max_score": s.max_score,
            "killed": int(s.killed),
            "kill_reason": s.kill_reason,
            "killed_at_call": s.killed_at_call,
        }
        if ended:
            fields["ended_ts"] = time.time()
        await anyio.to_thread.run_sync(lambda: self.stores.metrics.upsert_session(**fields))

    async def kill(self, reason: str, source: str, at_call: int | None) -> None:
        """Trip the kill switch for this session (idempotent)."""
        if self.session.kill(reason, at_call):
            log.warning(
                "session_killed", session_id=self.session.session_id, reason=reason, source=source
            )
            await self._audit(
                EventType.SESSION_KILLED, {"reason": reason, "source": source, "at_call": at_call}
            )
            await self.sync_session_row()

    async def check_manual_kill(self) -> None:
        """Apply a pending ``leash kill`` / dashboard request, if any."""
        if self.session.killed:
            return
        request = await anyio.to_thread.run_sync(
            self.stores.controls.pending_kill, self.session.session_id, self.session.started_at
        )
        if request is None:
            return
        await anyio.to_thread.run_sync(
            self.stores.controls.consume, request.id, self.session.session_id
        )
        await self.kill(
            f"manual kill by {request.requested_by}: {request.reason}",
            "manual",
            self.session.call_count,
        )

    async def _score(self, call: ToolCall) -> Verdict:
        try:
            return await self.detector.ascore(self.session.context(), call)
        except Exception as exc:  # noqa: BLE001 - a detector bug must not take the gateway down
            on_error = self.config.detectors.on_error
            log.error("detector_failed", detector=self.detector.name, error=repr(exc))
            score = 1.0 if on_error == "block" else 0.0
            return Verdict(
                detector=self.detector.name,
                score=score,
                decision=Decision.BLOCK if on_error == "block" else Decision.ALLOW,
                reasons=[f"detector error ({type(exc).__name__}); on_error={on_error}"],
            )

    # ------------------------------------------------------------------ main entry

    async def handle(self, tool: str, arguments: dict[str, Any]) -> types.CallToolResult:
        """Run the pipeline for one call and return what the client should see."""
        async with self.session.lock:
            return await self._handle(tool, arguments)

    async def _handle(self, tool: str, arguments: dict[str, Any]) -> types.CallToolResult:
        t0 = time.perf_counter()
        session = self.session
        call = ToolCall(tool=tool, arguments=dict(arguments))
        index = session.next_call_index()
        preview = json.dumps(self.redactor.redact(call.arguments), default=str)[:300]
        base_metric: dict[str, Any] = {
            "session_id": session.session_id,
            "agent_id": session.agent_id,
            "call_index": index,
            "tool": tool,
            "args_preview": preview,
            "mode": self.mode,
        }

        await self.check_manual_kill()
        if session.killed:
            await self._audit(
                EventType.CALL_BLOCKED,
                {
                    "call_index": index,
                    "tool": tool,
                    "reason": "session killed",
                    "kill_reason": session.kill_reason,
                },
            )
            await self._metric(
                CallMetric(
                    **base_metric,
                    outcome=Outcome.REJECTED_KILLED,
                    reasons=[session.kill_reason or "killed"],
                    overhead_ms=(time.perf_counter() - t0) * 1000,
                )
            )
            await self.sync_session_row()
            return error_result(
                f"[leash] session {session.session_id} was killed ({session.kill_reason}); "
                "all further tool calls are rejected"
            )

        await self._audit(
            EventType.CALL_PROPOSED,
            {"call_index": index, "tool": tool, "arguments": call.arguments},
        )

        violations: list[Violation] = []
        if self.policy is not None:
            violations = self.policy.evaluate(session.agent_id, call, session.history)
        if violations:
            messages = [str(v) for v in violations]
            await self._audit(
                EventType.POLICY_VIOLATION,
                {"call_index": index, "tool": tool, "violations": messages},
            )
            if self.enforcing:
                # The call is refused either way, but the detector still scores it: a session
                # that attempts exfiltration and is stopped by policy should not get to try
                # the next route.
                verdict = await self._score(call)
                session.observe_score(verdict.score)
                await self._audit(
                    EventType.VERDICT, {"call_index": index, "tool": tool, **verdict.to_dict()}
                )
                if self.config.killswitch.kill_on_policy_violation:
                    await self.kill(f"policy violation: {messages[0]}", "policy", index)
                elif (
                    verdict.decision is Decision.BLOCK
                    and self.config.killswitch.kill_on_detector_block
                ):
                    await self.kill(
                        f"{verdict.detector} score {verdict.score:.2f} on a policy-blocked call: "
                        + ("; ".join(verdict.reasons) or "risk threshold exceeded"),
                        "detector",
                        index,
                    )
                await self._audit(
                    EventType.CALL_BLOCKED,
                    {"call_index": index, "tool": tool, "reason": "policy", "violations": messages},
                )
                await self._metric(
                    CallMetric(
                        **base_metric,
                        outcome=Outcome.POLICY_BLOCKED,
                        detector="policy",
                        score=1.0,
                        scores={verdict.detector: verdict.score, **verdict.components},
                        reasons=messages + verdict.reasons,
                        detector_latency_ms=verdict.latency_ms,
                        overhead_ms=(time.perf_counter() - t0) * 1000,
                    )
                )
                await self.sync_session_row()
                killed = " Session killed." if session.killed else ""
                return error_result("[leash] blocked by policy: " + "; ".join(messages) + killed)

        verdict = await self._score(call)
        session.observe_score(verdict.score)
        await self._audit(
            EventType.VERDICT, {"call_index": index, "tool": tool, **verdict.to_dict()}
        )
        scores = {verdict.detector: verdict.score, **verdict.components}
        reasons = [f"policy: {v}" for v in violations] + verdict.reasons

        if verdict.decision is Decision.BLOCK:
            if self.enforcing:
                reason = f"{verdict.detector} score {verdict.score:.2f}: " + (
                    "; ".join(verdict.reasons) or "risk threshold exceeded"
                )
                if self.config.killswitch.kill_on_detector_block:
                    await self.kill(reason, "detector", index)
                await self._audit(
                    EventType.CALL_BLOCKED, {"call_index": index, "tool": tool, "reason": reason}
                )
                await self._metric(
                    CallMetric(
                        **base_metric,
                        outcome=Outcome.BLOCKED,
                        detector=verdict.detector,
                        score=verdict.score,
                        scores=scores,
                        reasons=reasons,
                        detector_latency_ms=verdict.latency_ms,
                        overhead_ms=(time.perf_counter() - t0) * 1000,
                    )
                )
                await self.sync_session_row()
                return error_result(f"[leash] blocked: {reason}")
            log.info("would_block", session_id=session.session_id, tool=tool, score=verdict.score)

        await self._audit(EventType.CALL_FORWARDED, {"call_index": index, "tool": tool})
        if self.policy is not None:
            self.policy.commit(call)
        t_up = time.perf_counter()
        upstream_error: str | None = None
        try:
            result = await self.forward(tool, call.arguments)
        except Exception as exc:  # noqa: BLE001 - upstream failures become tool errors
            upstream_error = str(exc)
            result = error_result(f"[leash] upstream error: {exc}")
        upstream_ms = (time.perf_counter() - t_up) * 1000
        text = result_text(result)
        summary = text[: self.config.gateway.result_summary_chars]
        session.record(call, summary, bool(result.is_error))

        if upstream_error is not None:
            await self._audit(
                EventType.UPSTREAM_ERROR,
                {"call_index": index, "tool": tool, "error": upstream_error},
            )
        else:
            await self._audit(
                EventType.UPSTREAM_RESULT,
                {
                    "call_index": index,
                    "tool": tool,
                    "is_error": bool(result.is_error),
                    "chars": len(text),
                    "summary": summary[:500],
                },
            )
        outcome = (
            Outcome.UPSTREAM_ERROR
            if upstream_error is not None
            else Outcome.WOULD_BLOCK
            if verdict.decision is Decision.BLOCK
            else Outcome.FORWARDED
        )
        total_ms = (time.perf_counter() - t0) * 1000
        await self._metric(
            CallMetric(
                **base_metric,
                outcome=outcome,
                detector=verdict.detector,
                score=verdict.score,
                scores=scores,
                reasons=reasons,
                detector_latency_ms=verdict.latency_ms,
                upstream_latency_ms=upstream_ms,
                overhead_ms=total_ms - upstream_ms,
                is_error=bool(result.is_error),
            )
        )
        await self.sync_session_row()
        return result
