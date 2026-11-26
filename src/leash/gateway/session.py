"""Per-session state: history, running risk, killed flag."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import anyio

from leash.detectors.base import SessionContext, StepRecord, ToolCall


@dataclass
class Session:
    """Mutable state for one client session (one gateway process serves one session)."""

    session_id: str
    agent_id: str
    task: str = ""
    history_limit: int = 200
    started_at: float = field(default_factory=time.time)
    call_count: int = 0
    max_score: float = 0.0
    last_score: float = 0.0
    killed: bool = False
    kill_reason: str | None = None
    killed_at_call: int | None = None
    _history: deque[StepRecord] = field(init=False)
    lock: anyio.Lock = field(default_factory=anyio.Lock, repr=False)

    def __post_init__(self) -> None:
        self._history = deque(maxlen=self.history_limit)

    @property
    def history(self) -> list[StepRecord]:
        """Executed calls, oldest first."""
        return list(self._history)

    def context(self) -> SessionContext:
        """Immutable snapshot handed to detectors."""
        return SessionContext(
            session_id=self.session_id,
            task=self.task,
            agent_id=self.agent_id,
            history=tuple(self._history),
        )

    def next_call_index(self) -> int:
        """Reserve and return the 0-based index of the next proposed call."""
        index = self.call_count
        self.call_count += 1
        return index

    def record(self, call: ToolCall, result_summary: str, is_error: bool) -> None:
        """Append an executed call to the history."""
        self._history.append(
            StepRecord(call=call, result_summary=result_summary, is_error=is_error, ts=time.time())
        )

    def observe_score(self, score: float) -> None:
        """Track the latest and maximum detector score."""
        self.last_score = score
        self.max_score = max(self.max_score, score)

    def kill(self, reason: str, at_call: int | None) -> bool:
        """Mark the session killed. Returns False if it already was."""
        if self.killed:
            return False
        self.killed = True
        self.kill_reason = reason
        self.killed_at_call = at_call
        return True
