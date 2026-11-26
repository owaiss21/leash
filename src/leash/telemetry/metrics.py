"""Per-call telemetry and session summaries persisted to SQLite for the dashboard."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from leash.db import connect

_SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                  REAL NOT NULL,
    session_id          TEXT NOT NULL,
    agent_id            TEXT NOT NULL,
    call_index          INTEGER NOT NULL,
    tool                TEXT NOT NULL,
    args_preview        TEXT NOT NULL,
    mode                TEXT NOT NULL,
    outcome             TEXT NOT NULL,
    detector            TEXT,
    score               REAL,
    scores_json         TEXT NOT NULL DEFAULT '{}',
    reasons_json        TEXT NOT NULL DEFAULT '[]',
    detector_latency_ms REAL,
    upstream_latency_ms REAL,
    overhead_ms         REAL,
    is_error            INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_calls_session ON calls(session_id);
CREATE TABLE IF NOT EXISTS sessions (
    session_id     TEXT PRIMARY KEY,
    agent_id       TEXT NOT NULL,
    task           TEXT NOT NULL,
    mode           TEXT NOT NULL,
    detector       TEXT NOT NULL,
    started_ts     REAL NOT NULL,
    ended_ts       REAL,
    calls          INTEGER NOT NULL DEFAULT 0,
    max_score      REAL NOT NULL DEFAULT 0,
    killed         INTEGER NOT NULL DEFAULT 0,
    kill_reason    TEXT,
    killed_at_call INTEGER
);
"""


class Outcome:
    """Possible outcomes of a proposed call (string constants stored in SQLite)."""

    FORWARDED = "forwarded"
    WOULD_BLOCK = "would_block"
    BLOCKED = "blocked"
    POLICY_BLOCKED = "policy_blocked"
    REJECTED_KILLED = "rejected_killed"
    UPSTREAM_ERROR = "upstream_error"


@dataclass(frozen=True)
class CallMetric:
    """One row of the ``calls`` table."""

    session_id: str
    agent_id: str
    call_index: int
    tool: str
    args_preview: str
    mode: str
    outcome: str
    detector: str | None = None
    score: float | None = None
    scores: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    detector_latency_ms: float | None = None
    upstream_latency_ms: float | None = None
    overhead_ms: float | None = None
    is_error: bool = False
    ts: float = field(default_factory=time.time)


class MetricsStore:
    """Writes call metrics and session summaries; computes latency percentiles."""

    def __init__(self, db_path: Path, busy_timeout_ms: int = 5000) -> None:
        """Open (and create if needed) the telemetry tables."""
        self._lock = threading.Lock()
        self._conn = connect(db_path, busy_timeout_ms)
        self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        """Close the connection."""
        with self._lock:
            self._conn.close()

    def record_call(self, metric: CallMetric) -> None:
        """Insert one call row."""
        with self._lock:
            self._conn.execute(
                "INSERT INTO calls (ts, session_id, agent_id, call_index, tool, args_preview, mode,"
                " outcome, detector, score, scores_json, reasons_json, detector_latency_ms,"
                " upstream_latency_ms, overhead_ms, is_error)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    metric.ts,
                    metric.session_id,
                    metric.agent_id,
                    metric.call_index,
                    metric.tool,
                    metric.args_preview,
                    metric.mode,
                    metric.outcome,
                    metric.detector,
                    metric.score,
                    json.dumps(metric.scores),
                    json.dumps(metric.reasons),
                    metric.detector_latency_ms,
                    metric.upstream_latency_ms,
                    metric.overhead_ms,
                    int(metric.is_error),
                ),
            )

    def upsert_session(self, **fields: Any) -> None:
        """Insert or update a session summary row; ``session_id`` is required."""
        if "session_id" not in fields:
            raise ValueError("session_id is required")
        columns = list(fields)
        placeholders = ", ".join("?" for _ in columns)
        updates = ", ".join(f"{c}=excluded.{c}" for c in columns if c != "session_id")
        sql = (
            f"INSERT INTO sessions ({', '.join(columns)}) VALUES ({placeholders})"  # noqa: S608
            f" ON CONFLICT(session_id) DO UPDATE SET {updates}"
        )
        with self._lock:
            self._conn.execute(sql, [fields[c] for c in columns])

    def latency_percentiles(self, session_id: str | None = None) -> dict[str, float]:
        """p50/p95/p99 of gateway overhead (everything except the upstream call)."""
        where, params = ("WHERE session_id = ?", (session_id,)) if session_id else ("", ())
        with self._lock:
            query = f"SELECT overhead_ms FROM calls {where}"  # noqa: S608 - fixed clause
            rows = self._conn.execute(query, params).fetchall()
        values = np.array([r[0] for r in rows if r[0] is not None], dtype=float)
        if values.size == 0:
            return {"count": 0.0}
        return {
            "count": float(values.size),
            "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)),
            "p99": float(np.percentile(values, 99)),
        }
