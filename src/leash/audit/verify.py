"""Full-chain integrity verification for the audit log."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from leash.audit.store import GENESIS_HASH, AuditRecord, compute_hash
from leash.db import connect


@dataclass(frozen=True)
class VerifyResult:
    """Outcome of :func:`verify_chain`."""

    ok: bool
    checked: int
    head_id: int
    head_hash: str
    first_bad_id: int | None = None
    reason: str | None = None

    def summary(self) -> str:
        """One-line human readable result."""
        if self.ok:
            return (
                f"OK: {self.checked} records verified, head #{self.head_id} {self.head_hash[:16]}"
            )
        return (
            f"BROKEN at record #{self.first_bad_id}: {self.reason}"
            f" ({self.checked} checked before it)"
        )


def verify_records(records: Iterable[AuditRecord], expect_head: str | None = None) -> VerifyResult:
    """Verify an in-order iterable of records."""
    prev_hash = GENESIS_HASH
    expected_id = 1
    checked = 0
    last_id = 0
    for record in records:
        if record.id != expected_id:
            return VerifyResult(
                False,
                checked,
                last_id,
                prev_hash,
                record.id,
                f"id gap: expected #{expected_id}, found #{record.id} (rows deleted or reordered)",
            )
        if record.prev_hash != prev_hash:
            return VerifyResult(
                False,
                checked,
                last_id,
                prev_hash,
                record.id,
                "prev_hash does not match the previous record's hash",
            )
        recomputed = compute_hash(
            prev_hash,
            record.id,
            record.ts,
            record.session_id,
            record.event_type,
            record.payload_json,
        )
        if recomputed != record.hash:
            return VerifyResult(
                False,
                checked,
                last_id,
                prev_hash,
                record.id,
                "content hash mismatch (row modified)",
            )
        prev_hash = record.hash
        last_id = record.id
        expected_id += 1
        checked += 1
    if expect_head is not None and expect_head != prev_hash:
        return VerifyResult(
            False,
            checked,
            last_id,
            prev_hash,
            last_id + 1,
            f"head hash {prev_hash[:16]} != expected {expect_head[:16]} (log truncated?)",
        )
    return VerifyResult(True, checked, last_id, prev_hash)


def verify_chain(db_path: Path, expect_head: str | None = None) -> VerifyResult:
    """Recompute the whole chain in ``db_path`` and report the first broken link.

    ``expect_head`` (a previously recorded head hash) additionally detects tail
    truncation, which a hash chain alone cannot see.
    """
    if not db_path.is_file():
        raise FileNotFoundError(f"audit database not found: {db_path}")
    conn = connect(db_path, read_only=True)
    try:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='audit_log'"
        ).fetchone()
        if not has_table:
            return verify_records([], expect_head)
        cursor = conn.execute("SELECT * FROM audit_log ORDER BY id")
        return verify_records((AuditRecord.from_row(r) for r in cursor), expect_head)
    finally:
        conn.close()
