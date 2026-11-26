"""Kill switch: automatic trips and manual kills via a polled SQLite control table.

``leash kill <session>`` and the dashboard insert a row into ``controls``. Every
gateway process polls the table and checks it again right before each call, so
a manual kill takes effect at the next call at the latest.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

from leash.db import connect

ALL_SESSIONS = "*"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS controls (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            REAL NOT NULL,
    session_id    TEXT NOT NULL,
    action        TEXT NOT NULL CHECK (action IN ('kill')),
    reason        TEXT NOT NULL,
    requested_by  TEXT NOT NULL,
    consumed_ts   REAL
);
CREATE INDEX IF NOT EXISTS idx_controls_session ON controls(session_id);
"""


@dataclass(frozen=True)
class KillRequest:
    """A pending manual kill."""

    id: int
    session_id: str
    reason: str
    requested_by: str
    ts: float


class ControlTable:
    """Read/write access to the ``controls`` table."""

    def __init__(self, db_path: Path, busy_timeout_ms: int = 5000) -> None:
        """Open (and create if needed) the control table."""
        self._lock = threading.Lock()
        self._conn = connect(db_path, busy_timeout_ms)
        self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        """Close the connection."""
        with self._lock:
            self._conn.close()

    def request_kill(self, session_id: str, reason: str, requested_by: str = "cli") -> int:
        """Queue a kill for ``session_id`` (or ``*`` for every session). Returns the row id."""
        if not session_id:
            raise ValueError("session_id must not be empty")
        with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO controls (ts, session_id, action, reason, requested_by)"
                " VALUES (?, ?, 'kill', ?, ?)",
                (time.time(), session_id, reason, requested_by),
            )
        return int(cursor.lastrowid or 0)

    def pending_kill(self, session_id: str, since_ts: float) -> KillRequest | None:
        """Oldest unconsumed kill for this session (or a broadcast issued after ``since_ts``)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM controls WHERE action='kill' AND consumed_ts IS NULL AND"
                " (session_id = ? OR (session_id = ? AND ts >= ?)) ORDER BY id LIMIT 1",
                (session_id, ALL_SESSIONS, since_ts),
            ).fetchone()
        if row is None:
            return None
        return KillRequest(
            id=int(row["id"]),
            session_id=str(row["session_id"]),
            reason=str(row["reason"]),
            requested_by=str(row["requested_by"]),
            ts=float(row["ts"]),
        )

    def consume(self, request_id: int, session_id: str) -> None:
        """Mark a session-specific request handled (broadcasts stay visible to other sessions)."""
        with self._lock:
            self._conn.execute(
                "UPDATE controls SET consumed_ts = ? WHERE id = ? AND session_id = ?",
                (time.time(), request_id, session_id),
            )
