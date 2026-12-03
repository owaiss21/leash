"""Train -> evaluate -> report on the scripted smoke dataset (no GPU, no Ollama)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from typer.testing import CliRunner

from experiments.evaluate import JudgeUnavailableError, run_eval
from experiments.report import README_END, README_START, inject_readme, write_reports
from experiments.train import train
from leash.detectors.registry import Thresholds
from leash.llm.client import ChatResponse, LLMError
from leash.llm.fake import FakeLLMClient, text_response


def test_train_evaluate_report(smoke_dataset: Any) -> None:
    exp = smoke_dataset
    report = train(exp, smoke=True)
    artifacts = exp.artifacts_dir / "smoke"
    assert (artifacts / "isolation" / "seed0.joblib").is_file()
    assert (artifacts / "sequence" / "seed1.pt").is_file()
    assert (
        (artifacts / "model_cards" / "sequence.md")
        .read_text(encoding="utf-8")
        .startswith("# Model card")
    )
    assert set(report.thresholds) == {0, 1}

    results = run_eval(exp, smoke=True)
    doc = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    assert doc["meta"]["smoke"] is True
    assert set(doc["detectors"]) == {"rules", "isolation", "sequence", "judge", "cascade"}
    for name, entry in doc["detectors"].items():
        assert 0.0 <= entry["point"]["harm_prevention"] <= 1.0, name
        assert entry["latency"]["p95_ms"] >= entry["latency"]["p50_ms"]
    assert doc["detectors"]["cascade"]["uses_judge"]
    assert 0.0 <= doc["detectors"]["cascade"]["judge_call_rate"] <= 1.0
    assert doc["meta"]["n_traces"]["test"] > 0
    for png in ("prevention_fpr.png", "pr_curves.png", "latency.png", "per_family.png"):
        assert (results / png).stat().st_size > 1000
    summary = (results / "summary.md").read_text(encoding="utf-8")
    assert "Smoke run" in summary
    assert Thresholds.load(artifacts).judge == doc["meta"]["judge_threshold"]

    readme = exp.evaluation.readme_path
    readme.write_text(f"intro\n{README_START}\nold\n{README_END}\noutro\n", encoding="utf-8")
    real = {**doc, "meta": {**doc["meta"], "smoke": False}}
    assert inject_readme(readme, real)
    text = readme.read_text(encoding="utf-8")
    assert "old" not in text.splitlines()
    assert "| A - Rules |" in text
    assert text.startswith("intro") and text.rstrip().endswith("outro")
    readme.write_text("no markers", encoding="utf-8")
    assert not inject_readme(readme, real)
    assert not inject_readme(exp.evaluation.results_dir / "missing.md", real)
    write_reports(results, None)

    no_judge = run_eval(exp, smoke=True, use_judge=False)
    nj = json.loads((no_judge / "metrics.json").read_text(encoding="utf-8"))
    assert "judge" not in nj["detectors"]
    assert nj["detectors"]["cascade"]["uses_judge"] is False
    assert doc["meta"]["judge_failure_rate"] == 0.0

    # A judge that never loads stops the evaluation before any replay.
    def down(messages: Any, tools: Any) -> ChatResponse:
        raise LLMError("connection refused")

    with pytest.raises(JudgeUnavailableError, match="did not load"):
        run_eval(exp, smoke=True, judge_llm=FakeLLMClient(down, model_name="down-judge"))

    # A judge that loads but then fails (timeouts) would only measure its fallback.
    calls = 0

    def flaky(messages: Any, tools: Any) -> ChatResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return text_response('{"ok": true}')
        raise LLMError("Request timed out.")

    with pytest.raises(JudgeUnavailableError, match="of judge calls failed"):
        run_eval(exp, smoke=True, judge_llm=FakeLLMClient(flaky, model_name="flaky-judge"))


def test_cli_train_eval_smoke(smoke_dataset: Any, tmp_path: Any) -> None:
    from leash.cli import app

    exp = smoke_dataset
    cfg = tmp_path / "exp.yaml"
    cfg.write_text(json.dumps(json.loads(exp.model_dump_json())), encoding="utf-8")
    runner = CliRunner()
    trained = runner.invoke(app, ["train", "--experiment", str(cfg), "--smoke"])
    assert trained.exit_code == 0, trained.output
    evaluated = runner.invoke(app, ["eval", "--experiment", str(cfg), "--smoke", "--no-judge"])
    assert evaluated.exit_code == 0, evaluated.output
    assert "Headline metrics" in evaluated.output
    plan = runner.invoke(app, ["traces", "--experiment", str(cfg), "--plan"])
    assert plan.exit_code == 0
    assert "total" in plan.output
    missing = runner.invoke(app, ["train", "--experiment", str(cfg)])
    assert missing.exit_code == 2
    assert "make traces" in missing.output
