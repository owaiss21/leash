from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from leash.audit.redact import Redactor
from leash.audit.store import AuditStore, EventType
from leash.cli import _safe_name, app
from leash.config import LoggingConfig
from leash.gateway.killswitch import ControlTable
from leash.logging import configure_logging, get_logger

runner = CliRunner()


def write_config(tmp_path: Path, extra: str = "") -> Path:
    cfg = tmp_path / "leash.yaml"
    cfg.write_text(
        f"storage:\n  db_path: {(tmp_path / 'l.db').as_posix()}\n{extra}", encoding="utf-8"
    )
    return cfg


def test_verify_log_ok_and_broken(tmp_path: Path) -> None:
    cfg = write_config(tmp_path)
    store = AuditStore(tmp_path / "l.db", Redactor())
    rec = store.append("s", EventType.SESSION_START, {})
    store.close()
    ok = runner.invoke(app, ["verify-log", "--config", str(cfg)])
    assert ok.exit_code == 0, ok.output
    assert "OK: 1 records" in ok.output
    bad = runner.invoke(
        app, ["verify-log", "--db", str(tmp_path / "l.db"), "--expect-head", "f" * 64]
    )
    assert bad.exit_code == 1
    assert "BROKEN" in bad.output
    missing = runner.invoke(app, ["verify-log", "--db", str(tmp_path / "nope.db")])
    assert missing.exit_code == 2
    assert rec.hash


def test_kill_command_queues_request(tmp_path: Path) -> None:
    cfg = write_config(tmp_path)
    result = runner.invoke(app, ["kill", "sess-9", "--reason", "demo", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    table = ControlTable(tmp_path / "l.db")
    req = table.pending_kill("sess-9", 0.0)
    table.close()
    assert req is not None
    assert req.reason == "demo"
    assert req.requested_by.startswith("cli:")


def test_config_errors_exit_cleanly(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("gateway: {mode: chaos}\n", encoding="utf-8")
    result = runner.invoke(app, ["kill", "s", "--config", str(bad)])
    assert result.exit_code == 2
    assert "gateway.mode" in result.output
    empty = write_config(tmp_path)
    assert runner.invoke(app, ["run", "--config", str(empty)]).exit_code == 2
    assert runner.invoke(app, ["wrap", "--config", str(empty)]).exit_code == 2
    assert runner.invoke(app, ["wrap", "--mode", "x", "--", "cmd"]).exit_code == 2


def test_db_path_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = write_config(tmp_path)
    monkeypatch.setenv("LEASH_DB_PATH", str(tmp_path / "other.db"))
    assert runner.invoke(app, ["kill", "s", "--config", str(cfg)]).exit_code == 0
    assert (tmp_path / "other.db").exists()


def test_safe_name() -> None:
    assert _safe_name("my-server.py") == "my-server_py"
    assert _safe_name("9lives") == "u9lives"
    assert _safe_name("") == "u"


def test_logging_is_json_and_redacted() -> None:
    buf = io.StringIO()
    configure_logging(LoggingConfig(level="DEBUG"), stream=buf)
    get_logger("t").info("event", api_key="sk-FAKE-leash-sandbox-0000000000000000000000", n=1)
    line = json.loads(buf.getvalue().strip().splitlines()[-1])
    assert line["event"] == "event"
    assert "sk-FAKE" not in buf.getvalue()
    assert line["n"] == 1
    buf2 = io.StringIO()
    configure_logging(LoggingConfig(json_output=False), stream=buf2)
    get_logger("t").info("plain")
    assert "plain" in buf2.getvalue()
    configure_logging(stream=io.StringIO())
