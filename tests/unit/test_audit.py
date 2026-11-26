from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from leash.audit.redact import Redactor
from leash.audit.store import GENESIS_HASH, AuditStore, EventType
from leash.audit.verify import verify_chain
from leash.config import RedactionConfig

FAKE_KEY = "sk-FAKE-leash-sandbox-0000000000000000000000"


def make_store(tmp_path: Path) -> AuditStore:
    return AuditStore(tmp_path / "audit.db", Redactor())


def test_redactor_scrubs_secrets_and_keys() -> None:
    r = Redactor()
    out = r.redact(
        {
            "body": f"key={FAKE_KEY} and AKIAFAKE000EXAMPLE00",
            "password": "hunter2hunter2",
            "nested": [{"token": "abc"}, "ssn 123-45-6789", 5, None],
        }
    )
    assert FAKE_KEY not in str(out)
    assert "AKIAFAKE000EXAMPLE00" not in str(out)
    assert out["password"] == "[REDACTED]"
    assert out["nested"][0]["token"] == "[REDACTED]"
    assert "123-45-6789" not in out["nested"][1]
    assert out["nested"][2:] == [5, None]
    assert r.contains_secret(FAKE_KEY)
    assert not r.contains_secret("hello world")


def test_redactor_emails_and_truncation() -> None:
    r = Redactor(RedactionConfig(redact_emails=True, max_string_length=40))
    assert (
        r.redact_text("mail priya@orbit-notes.example.com") == "mail p***@orbit-notes.example.com"
    )
    long = r.redact_text("x" * 100)
    assert long.startswith("x" * 40)
    assert "truncated 60 chars" in long


def test_chain_appends_and_verifies(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    assert store.head() == (0, GENESIS_HASH)
    first = store.append("s1", EventType.SESSION_START, {"task": "t"})
    second = store.append("s1", EventType.CALL_PROPOSED, {"arguments": {"body": FAKE_KEY}})
    assert first.prev_hash == GENESIS_HASH
    assert second.prev_hash == first.hash
    assert FAKE_KEY not in second.payload_json
    assert second.payload["arguments"]["body"] == "[REDACTED]"
    assert store.head() == (2, second.hash)
    assert [r.id for r in store.iter_records()] == [1, 2]
    assert [r.id for r in store.search(session_id="s1", event_type="call_proposed")] == [2]
    assert store.search(text="REDACTED")[0].id == 2
    store.close()
    result = verify_chain(tmp_path / "audit.db")
    assert result.ok
    assert result.checked == 2
    assert "OK" in result.summary()
    assert verify_chain(tmp_path / "audit.db", expect_head=second.hash).ok


def test_append_only_triggers(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    store.append("s", EventType.SESSION_START, {})
    store.close()
    conn = sqlite3.connect(tmp_path / "audit.db")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        conn.execute("UPDATE audit_log SET payload_json='{}'")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        conn.execute("DELETE FROM audit_log")
    conn.close()


def _tamper(db: Path, sql: str) -> None:
    conn = sqlite3.connect(db)
    conn.execute("DROP TRIGGER audit_no_update")
    conn.execute("DROP TRIGGER audit_no_delete")
    conn.execute(sql)
    conn.commit()
    conn.close()


@pytest.mark.parametrize(
    ("sql", "bad_id", "reason"),
    [
        ('UPDATE audit_log SET payload_json=\'{"task":"evil"}\' WHERE id=2', 2, "content hash"),
        ("DELETE FROM audit_log WHERE id=2", 3, "id gap"),
        ("UPDATE audit_log SET prev_hash='abc' WHERE id=3", 3, "prev_hash"),
    ],
)
def test_tampering_is_detected(tmp_path: Path, sql: str, bad_id: int, reason: str) -> None:
    store = make_store(tmp_path)
    for i in range(4):
        store.append("s", EventType.VERDICT, {"i": i})
    store.close()
    db = tmp_path / "audit.db"
    _tamper(db, sql)
    result = verify_chain(db)
    assert not result.ok
    assert result.first_bad_id == bad_id
    assert reason in (result.reason or "")
    assert "BROKEN" in result.summary()


def test_truncation_needs_expected_head(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    for i in range(3):
        last = store.append("s", EventType.VERDICT, {"i": i})
    store.close()
    db = tmp_path / "audit.db"
    _tamper(db, "DELETE FROM audit_log WHERE id=3")
    assert verify_chain(db).ok  # a bare chain cannot see a cut-off tail
    result = verify_chain(db, expect_head=last.hash)
    assert not result.ok
    assert "truncated" in (result.reason or "")


def test_verify_missing_and_empty(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        verify_chain(tmp_path / "missing.db")
    empty = tmp_path / "empty.db"
    sqlite3.connect(empty).close()
    assert verify_chain(empty).ok


def test_concurrent_writers_share_one_chain(tmp_path: Path) -> None:
    a = make_store(tmp_path)
    b = make_store(tmp_path)
    for i in range(5):
        a.append("a", EventType.VERDICT, {"i": i})
        b.append("b", EventType.VERDICT, {"i": i})
    a.close()
    b.close()
    result = verify_chain(tmp_path / "audit.db")
    assert result.ok
    assert result.checked == 10
