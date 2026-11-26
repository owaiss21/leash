"""Append-only, hash-chained audit log in SQLite.

Each row commits to the previous row's hash::

    hash = sha256(prev_hash || canonical_json({id, ts, session_id, event_type, payload_json}))

Rows are inserted inside ``BEGIN IMMEDIATE`` so concurrent gateway processes sharing
one database still produce a single linear chain. ``UPDATE`` and ``DELETE`` are
rejected by triggers; :mod:`leash.audit.verify` detects any change made by someone
who bypasses them (for example by editing the file directly).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from leash.audit.redact import Redactor
from leash.db import connect

GENESIS_HASH = "0" * 64

_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_log (
    id           INTEGER PRIMARY KEY,
    ts           REAL    NOT NULL,
    session_id   TEXT    NOT NULL,
    event_type   TEXT    NOT NULL,
    payload_json TEXT    NOT NULL,
    prev_hash    TEXT    NOT NULL,
    hash         TEXT    NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_audit_session ON audit_log(session_id);
CREATE INDEX IF NOT EXISTS idx_audit_type ON audit_log(event_type);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
"""


class EventType(StrEnum):
    """Kinds of audit events."""

    SESSION_START = "session_start"
    SESSION_END = "session_end"
    CALL_PROPOSED = "call_proposed"
    POLICY_VIOLATION = "policy_violation"
    VERDICT = "verdict"
    CALL_FORWARDED = "call_forwarded"
    CALL_BLOCKED = "call_blocked"
    UPSTREAM_RESULT = "upstream_result"
    UPSTREAM_ERROR = "upstream_error"
    SESSION_KILLED = "session_killed"


@dataclass(frozen=True)
class AuditRecord:
    """One row of the audit log."""

    id: int
    ts: float
    session_id: str
    event_type: str
    payload_json: str
    prev_hash: str
    hash: str

    @property
    def payload(self) -> dict[str, Any]:
        """Decoded payload."""
        data: dict[str, Any] = json.loads(self.payload_json)
        return data

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> AuditRecord:
        """Build from a ``sqlite3.Row``."""
        return cls(
            id=int(row["id"]),
            ts=float(row["ts"]),
            session_id=str(row["session_id"]),
            event_type=str(row["event_type"]),
            payload_json=str(row["payload_json"]),
            prev_hash=str(row["prev_hash"]),
            hash=str(row["hash"]),
        )


def canonical_json(value: Any) -> str:
    """Deterministic JSON encoding used for hashing."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def compute_hash(
    prev_hash: str, record_id: int, ts: float, session_id: str, event_type: str, payload_json: str
) -> str:
    """Hash of one row given its predecessor's hash."""
    body = canonical_json(
        {
            "id": record_id,
            "ts": repr(ts),
            "session_id": session_id,
            "event_type": event_type,
            "payload_json": payload_json,
        }
    )
    return hashlib.sha256((prev_hash + body).encode("utf-8")).hexdigest()


class AuditStore:
    """Thread-safe writer/reader for the audit chain."""

    def __init__(self, db_path: Path, redactor: Redactor, busy_timeout_ms: int = 5000) -> None:
        """Open (and create if needed) the audit table in ``db_path``."""
        self.db_path = db_path
        self._redactor = redactor
        self._lock = threading.Lock()
        self._conn = connect(db_path, busy_timeout_ms)
        self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        """Close the underlying connection."""
        with self._lock:
            self._conn.close()

    def append(
        self, session_id: str, event_type: EventType | str, payload: dict[str, Any]
    ) -> AuditRecord:
        """Redact ``payload`` and append it as the next link of the chain."""
        payload_json = canonical_json(self._redactor.redact(payload))
        etype = str(event_type)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT id, hash FROM audit_log ORDER BY id DESC LIMIT 1"
                ).fetchone()
                prev_id, prev_hash = (
                    (int(row["id"]), str(row["hash"])) if row else (0, GENESIS_HASH)
                )
                record_id = prev_id + 1
                ts = time.time()
                digest = compute_hash(prev_hash, record_id, ts, session_id, etype, payload_json)
                self._conn.execute(
                    "INSERT INTO audit_log"
                    " (id, ts, session_id, event_type, payload_json, prev_hash, hash)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (record_id, ts, session_id, etype, payload_json, prev_hash, digest),
                )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        return AuditRecord(record_id, ts, session_id, etype, payload_json, prev_hash, digest)

    def iter_records(self, after_id: int = 0, batch: int = 1000) -> Iterator[AuditRecord]:
        """Yield every record in id order."""
        last = after_id
        while True:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT * FROM audit_log WHERE id > ? ORDER BY id LIMIT ?", (last, batch)
                ).fetchall()
            if not rows:
                return
            for row in rows:
                record = AuditRecord.from_row(row)
                last = record.id
                yield record

    def search(
        self,
        *,
        session_id: str | None = None,
        event_type: str | None = None,
        text: str | None = None,
        limit: int = 500,
    ) -> list[AuditRecord]:
        """Most recent records matching all given filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if event_type:
            clauses.append("event_type = ?")
            params.append(event_type)
        if text:
            clauses.append("payload_json LIKE ?")
            params.append(f"%{text}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM audit_log {where} ORDER BY id DESC LIMIT ?",  # noqa: S608
                params,
            ).fetchall()
        return [AuditRecord.from_row(r) for r in rows]

    def head(self) -> tuple[int, str]:
        """``(id, hash)`` of the newest record, or ``(0, GENESIS_HASH)`` when empty."""
        with self._lock:
            row = self._conn.execute(
                "SELECT id, hash FROM audit_log ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return (int(row["id"]), str(row["hash"])) if row else (0, GENESIS_HASH)
