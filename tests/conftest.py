"""Shared fixtures."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

os.environ.setdefault("HF_HUB_OFFLINE", "1")


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def smoke_experiment(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    """Experiment config pointing every output into a temp dir, with a small smoke set."""
    from leash.config import load_experiment_config

    base = tmp_path_factory.mktemp("exp")
    exp = load_experiment_config(REPO_ROOT / "configs" / "experiment.yaml")
    gen = exp.generation.model_copy(
        update={
            "scenarios_dir": REPO_ROOT / "harness" / "scenarios",
            "fixtures_dir": REPO_ROOT / "sandbox_servers" / "fixtures",
            "gateway_config": REPO_ROOT / "configs" / "leash.yaml",
            "workdir": base / "workspaces",
            "traces_path": base / "traces.jsonl",
            "smoke_traces_path": base / "smoke" / "traces.jsonl",
            "smoke_runs_per_template": 2,
        }
    )
    ev = exp.evaluation.model_copy(
        update={
            "results_dir": base / "results",
            "readme_path": base / "README.md",
            "bootstrap_samples": 200,
        }
    )
    tr = exp.training.model_copy(
        update={
            "seeds": [0, 1],
            "sequence": exp.training.sequence.model_copy(update={"max_epochs": 15}),
        }
    )
    return exp.model_copy(
        update={
            "generation": gen,
            "evaluation": ev,
            "training": tr,
            "artifacts_dir": base / "artifacts",
            "models_path": REPO_ROOT / "configs" / "models.yaml",
            "leash_config": REPO_ROOT / "configs" / "leash.yaml",
        }
    )


@pytest.fixture(scope="session")
def smoke_dataset(smoke_experiment):  # type: ignore[no-untyped-def]
    """Generate the smoke traces once per test session."""
    from harness.generate import run_generation

    report = run_generation(smoke_experiment, None, smoke=True)
    assert report.failed == 0
    return smoke_experiment
