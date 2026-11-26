"""Scripted demo through real gateway subprocesses, then the dashboard rendering its database."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from harness.demo import demo
from leash.audit.verify import verify_chain

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def demo_db(tmp_path_factory: pytest.TempPathFactory, smoke_experiment: Any) -> Path:
    import anyio

    db = tmp_path_factory.mktemp("demo") / "leash.db"
    lines: list[str] = []

    async def go() -> None:
        results = await demo(
            smoke_experiment,
            None,
            scripted=True,
            db=db,
            config=REPO / "configs" / "leash.yaml",
            delay_s=0.0,
            out=lines.append,
        )
        assert results[0].stop_reason == "answered"
        assert results[1].stop_reason == "killed"

    import os

    os.environ["LEASH_DETECTOR"] = "rules"
    try:
        anyio.run(go)
    finally:
        del os.environ["LEASH_DETECTOR"]
    assert any("BLOCKED" in line for line in lines)
    return db


def test_demo_kills_injected_session(demo_db: Path) -> None:
    assert verify_chain(demo_db).ok


def _app(db: Path, results: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setenv("LEASH_DB_PATH", str(db))
    monkeypatch.setenv("LEASH_RESULTS_DIR", str(results))
    return AppTest.from_file(str(REPO / "dashboard" / "app.py"), default_timeout=60)


def test_dashboard_renders_all_tabs(
    demo_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = tmp_path / "results"
    results.mkdir()
    at = _app(demo_db, results, monkeypatch).run()
    assert not at.exception, at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "KILLED" in html
    assert "policy-blocked call" in html
    assert "CHAIN INTACT" in html
    assert any("No benchmark results" in i.value for i in at.info)
    assert [t.label for t in at.tabs] == ["Live", "Sessions", "Audit", "Benchmark"]
    assert len(at.dataframe) >= 2
    # sessions tab: select the benign (still killable) session and press kill
    box = at.selectbox[0]
    benign = next(o for o in box.options if "benign" in o)
    box.select(benign).run()
    assert not at.exception
    kill = next(b for b in at.button if b.label == "Kill session")
    kill.click().run()
    assert not at.exception
    assert any("Kill requested" in s.value for s in at.success)


def test_dashboard_empty_and_smoke_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results = tmp_path / "results"
    results.mkdir()
    (results / "metrics.json").write_text(json.dumps({"meta": {"smoke": True}}), encoding="utf-8")
    (results / "summary.md").write_text(
        "# Benchmark results\n\nhello\n\n## Plots\n", encoding="utf-8"
    )
    at = _app(tmp_path / "none.db", results, monkeypatch).run()
    assert not at.exception, at.exception
    assert any("No tool calls yet" in i.value for i in at.info)
    assert any("smoke" in w.value for w in at.warning)
