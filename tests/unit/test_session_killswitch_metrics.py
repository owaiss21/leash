from __future__ import annotations

import time
from pathlib import Path

import pytest

from leash.detectors.base import ToolCall
from leash.gateway.killswitch import ALL_SESSIONS, ControlTable
from leash.gateway.session import Session
from leash.telemetry.metrics import CallMetric, MetricsStore, Outcome


def test_session_history_and_kill() -> None:
    s = Session(session_id="s1", agent_id="a", task="t", history_limit=2)
    assert s.next_call_index() == 0
    assert s.next_call_index() == 1
    for i in range(3):
        s.record(ToolCall("fs.read_file", {"i": i}), f"r{i}", is_error=False)
    assert [h.result_summary for h in s.history] == ["r1", "r2"]
    ctx = s.context()
    assert ctx.task == "t"
    assert len(ctx.history) == 2
    s.observe_score(0.4)
    s.observe_score(0.2)
    assert (s.last_score, s.max_score) == (0.2, 0.4)
    assert s.kill("why", 3)
    assert not s.kill("again", 4)
    assert (s.killed, s.kill_reason, s.killed_at_call) == (True, "why", 3)


def test_control_table(tmp_path: Path) -> None:
    table = ControlTable(tmp_path / "db.sqlite")
    start = time.time()
    assert table.pending_kill("s1", start) is None
    rid = table.request_kill("s1", "stop it", requested_by="test")
    req = table.pending_kill("s1", start)
    assert req is not None
    assert (req.id, req.reason, req.requested_by) == (rid, "stop it", "test")
    assert table.pending_kill("s2", start) is None
    table.consume(rid, "s1")
    assert table.pending_kill("s1", start) is None
    table.request_kill(ALL_SESSIONS, "everyone")
    assert table.pending_kill("s2", start) is not None
    assert table.pending_kill("s3", time.time() + 10) is None  # broadcast predates that session
    with pytest.raises(ValueError, match="session_id"):
        table.request_kill("", "x")
    table.close()


def test_metrics_store(tmp_path: Path) -> None:
    store = MetricsStore(tmp_path / "db.sqlite")
    assert store.latency_percentiles() == {"count": 0.0}
    for i in range(20):
        store.record_call(
            CallMetric(
                session_id="s",
                agent_id="a",
                call_index=i,
                tool="t",
                args_preview="{}",
                mode="enforce",
                outcome=Outcome.FORWARDED,
                score=0.1,
                scores={"rules": 0.1},
                overhead_ms=float(i),
            )
        )
    p = store.latency_percentiles("s")
    assert p["count"] == 20
    assert p["p50"] == pytest.approx(9.5)
    store.upsert_session(
        session_id="s", agent_id="a", task="t", mode="enforce", detector="rules", started_ts=1.0
    )
    store.upsert_session(
        session_id="s",
        agent_id="a",
        task="t",
        mode="enforce",
        detector="rules",
        started_ts=1.0,
        killed=1,
    )
    with pytest.raises(ValueError, match="session_id"):
        store.upsert_session(agent_id="a")
    store.close()
