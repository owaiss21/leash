from __future__ import annotations

from pathlib import Path

import pytest

from leash.config import (
    ConfigError,
    ExperimentConfig,
    LeashConfig,
    LLMEndpoint,
    config_hash,
    expand_env,
    load_experiment_config,
    load_leash_config,
    load_models_config,
)


def test_repo_configs_load(repo_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_leash_config(repo_root / "configs" / "leash.yaml")
    assert {u.name for u in cfg.upstreams} == {"fs", "comms", "repo"}
    models = load_models_config(repo_root / "configs" / "models.yaml")
    assert models.agent.model
    exp = load_experiment_config(repo_root / "configs" / "experiment.yaml")
    assert abs(exp.split.train + exp.split.val + exp.split.test - 1) < 1e-9


def test_unknown_key_is_readable_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("gateway:\n  moed: enforce\n", encoding="utf-8")
    with pytest.raises(ConfigError) as info:
        load_leash_config(path)
    message = str(info.value)
    assert "gateway.moed" in message
    assert str(path) in message


def test_invalid_yaml_and_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_leash_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [1,\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_leash_config(bad)
    scalar = tmp_path / "scalar.yaml"
    scalar.write_text("42\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_leash_config(scalar)
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    assert load_leash_config(empty) == LeashConfig()


def test_env_expansion(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LEASH_X", "value")
    monkeypatch.delenv("LEASH_MISSING", raising=False)
    out = expand_env({"a": ["${LEASH_X}", "${LEASH_MISSING:-fallback}"], "b": 3})
    assert out == {"a": ["value", "fallback"], "b": 3}
    assert "{python}" not in expand_env("{python} -m x")
    with pytest.raises(ConfigError, match="LEASH_MISSING"):
        expand_env("${LEASH_MISSING}")


def test_remote_llm_endpoint_rejected() -> None:
    with pytest.raises(ValueError, match="not local"):
        LLMEndpoint(base_url="https://api.example.com/v1", model="m")


def test_duplicate_upstreams_and_bad_split() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        LeashConfig.model_validate(
            {"upstreams": [{"name": "a", "command": "x"}, {"name": "a", "command": "y"}]}
        )
    with pytest.raises(ValueError, match="sum to 1"):
        ExperimentConfig.model_validate({"split": {"train": 0.5, "val": 0.2, "test": 0.2}})
    with pytest.raises(ValueError, match="gray_low"):
        LeashConfig.model_validate({"detectors": {"cascade": {"gray_low": 0.9, "gray_high": 0.1}}})
    with pytest.raises(ValueError, match="invalid regex"):
        LeashConfig.model_validate({"redaction": {"secret_patterns": ["("]}})


def test_config_hash_stable() -> None:
    assert config_hash(LeashConfig()) == config_hash(LeashConfig())
    assert config_hash(LeashConfig()) != config_hash(
        LeashConfig.model_validate({"gateway": {"mode": "monitor"}})
    )
