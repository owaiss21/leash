"""SQLite connection helper shared by the audit log, telemetry and kill-switch tables.

One database file holds every table so a single path is enough for the gateway,
the CLI and the dashboard. WAL mode allows the dashboard to read while gateway
processes write; ``busy_timeout`` serialises concurrent writers.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path


def connect(
    db_path: Path, busy_timeout_ms: int = 5000, *, read_only: bool = False
) -> sqlite3.Connection:
    """Open ``db_path`` with WAL journaling and sane concurrency settings.

    Connections are opened in autocommit mode (``isolation_level=None``); callers use
    explicit ``BEGIN IMMEDIATE`` transactions where atomic read-modify-write matters.
    """
    if read_only:
        uri = f"{db_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, isolation_level=None, check_same_thread=False)
    else:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)}")
    if not read_only:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
    return conn
