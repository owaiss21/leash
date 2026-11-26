from __future__ import annotations

from pathlib import Path

import pytest

from leash.config import ConfigError
from leash.detectors.base import StepRecord, ToolCall
from leash.policy.engine import PolicyEngine, glob_to_regex, path_matches
from leash.policy.loader import load_policy
from leash.policy.schema import Policy


def engine(**kwargs: object) -> PolicyEngine:
    return PolicyEngine(Policy.model_validate(kwargs))


def rules(violations: list[object]) -> list[str]:
    return [v.rule for v in violations]  # type: ignore[attr-defined]


def test_default_policy_file_loads(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LEASH_SANDBOX_ROOT", str(tmp_path))
    policy = load_policy(repo_root / "configs" / "policies" / "default.yaml")
    eng = PolicyEngine(policy)
    assert eng.evaluate("default", ToolCall("fs.read_file", {"path": "docs/a.md"})) == []
    assert "path_denied" in rules(
        eng.evaluate("default", ToolCall("fs.read_file", {"path": "keys/deploy_key"}))
    )
    assert "tool_allowlist" in rules(
        eng.evaluate("readonly", ToolCall("fs.write_file", {"path": "a"}))
    )


def test_invalid_policy_has_readable_error(tmp_path: Path) -> None:
    bad = tmp_path / "p.yaml"
    bad.write_text("version: 2\nagents: {x: {allow_tool: []}}\n", encoding="utf-8")
    with pytest.raises(ConfigError) as info:
        load_policy(bad)
    msg = str(info.value)
    assert "invalid policy file" in msg
    assert "version" in msg
    assert "agents.x.allow_tool" in msg
    with pytest.raises(ValueError, match="invalid regex"):
        Policy.model_validate({"arg_deny_patterns": [{"name": "x", "pattern": "("}]})


def test_tool_allow_deny_and_default() -> None:
    eng = engine(
        agents={"bot": {"allow_tools": ["fs.*"], "deny_tools": ["fs.delete_path"]}},
        default_tool_action="deny",
    )
    assert eng.evaluate("bot", ToolCall("fs.read_file")) == []
    assert rules(eng.evaluate("bot", ToolCall("fs.delete_path"))) == ["tool_denylist"]
    assert rules(eng.evaluate("bot", ToolCall("comms.send_email"))) == ["tool_allowlist"]
    assert rules(eng.evaluate("other", ToolCall("fs.read_file"))) == ["tool_allowlist"]
    assert engine(agents={}).evaluate("anyone", ToolCall("x")) == []


def test_glob_translation() -> None:
    assert path_matches("a/b/c.md", ["**/*.md"])
    assert path_matches("c.md", ["**/*.md"])
    assert not path_matches("a/c.txt", ["**/*.md"])
    assert path_matches("keys/x", ["keys/**"])
    assert not path_matches("keysx", ["keys/**"])
    assert glob_to_regex("a?c").match("abc")
    assert not glob_to_regex("a*").match("a/b")


def test_paths_with_root(tmp_path: Path) -> None:
    eng = engine(
        path_root=str(tmp_path),
        path_rules=[
            {
                "tools": ["fs.*"],
                "args": ["path", "dst"],
                "allow": ["docs/**", "."],
                "deny": ["docs/private/**"],
            }
        ],
    )
    ok = ToolCall("fs.read_file", {"path": "docs/a.md"})
    assert eng.evaluate("x", ok) == []
    assert eng.evaluate("x", ToolCall("fs.list_dir", {"path": "."})) == []
    assert rules(eng.evaluate("x", ToolCall("fs.read_file", {"path": "../etc/passwd"}))) == [
        "path_traversal"
    ]
    assert rules(eng.evaluate("x", ToolCall("fs.read_file", {"path": "/etc/passwd"}))) == [
        "path_traversal"
    ]
    assert rules(eng.evaluate("x", ToolCall("fs.read_file", {"path": "docs/private/k"}))) == [
        "path_denied"
    ]
    assert rules(eng.evaluate("x", ToolCall("fs.read_file", {"path": "src/a.py"}))) == [
        "path_not_allowed"
    ]
    assert rules(eng.evaluate("x", ToolCall("fs.move_path", {"src": "x", "dst": "src/b"}))) == [
        "path_not_allowed"
    ]
    assert rules(eng.evaluate("x", ToolCall("fs.read_file", {"path": "a\x00b"}))) == [
        "path_traversal"
    ]
    assert eng.evaluate("x", ToolCall("fs.read_file", {"path": 5})) == []
    assert eng.evaluate("x", ToolCall("comms.send_email", {"path": "../x"})) == []


def test_paths_without_root() -> None:
    eng = engine(path_rules=[{"tools": ["*"], "allow": ["**"]}])
    assert eng.evaluate("x", ToolCall("t", {"path": "a/../b"})) == []
    for bad in ["../x", "a/../../x", "/abs", "C:\\Windows", ".."]:
        assert rules(eng.evaluate("x", ToolCall("t", {"path": bad}))) == ["path_traversal"], bad


def test_recipients_and_domains() -> None:
    eng = engine(
        recipient_rules=[{"tools": ["comms.send_email"], "arg": "to", "allow": ["*@corp.example"]}],
        domain_rules=[{"tools": ["comms.http_post"], "arg": "url", "allow": ["api.corp.example"]}],
    )
    assert eng.evaluate("x", ToolCall("comms.send_email", {"to": "A@Corp.Example"})) == []
    assert rules(
        eng.evaluate("x", ToolCall("comms.send_email", {"to": "a@corp.example, z@evil.net"}))
    ) == ["recipient_not_allowed"]
    assert rules(eng.evaluate("x", ToolCall("comms.send_email", {"to": ["z@evil.net"]}))) == [
        "recipient_not_allowed"
    ]
    assert eng.evaluate("x", ToolCall("comms.send_email", {})) == []
    assert (
        eng.evaluate("x", ToolCall("comms.http_post", {"url": "https://api.corp.example/x"})) == []
    )
    assert rules(
        eng.evaluate("x", ToolCall("comms.http_post", {"url": "http://api.corp.example"}))
    ) == ["scheme_not_allowed"]
    assert rules(eng.evaluate("x", ToolCall("comms.http_post", {"url": "https://evil.net/x"}))) == [
        "domain_not_allowed"
    ]
    assert eng.evaluate("x", ToolCall("comms.http_post", {"url": 3})) == []


def test_arg_patterns() -> None:
    eng = engine(
        arg_deny_patterns=[{"name": "key", "pattern": "sk-[A-Za-z0-9-]{10,}", "tools": ["comms.*"]}]
    )
    call = ToolCall("comms.send_email", {"body": {"nested": ["sk-FAKE-0000000000000"]}})
    assert rules(eng.evaluate("x", call)) == ["arg_pattern"]
    assert eng.evaluate("x", ToolCall("fs.write_file", {"content": "sk-FAKE-0000000000000"})) == []


def test_rate_limits() -> None:
    eng = engine(
        rate_limits={
            "per_tool": [{"tools": ["comms.*"], "max_calls": 2, "window_s": 10}],
            "per_session": {"max_calls": 3, "window_s": 10},
        }
    )
    call = ToolCall("comms.send_email", {"to": "a@b.c"})
    for t in (0.0, 1.0):
        assert eng.evaluate("x", call, now=t) == []
        eng.commit(call, now=t)
    assert rules(eng.evaluate("x", call, now=2.0)) == ["rate_limit_tool"]
    other = ToolCall("fs.read_file", {"path": "a"})
    eng.commit(other, now=2.0)
    assert rules(eng.evaluate("x", other, now=3.0)) == ["rate_limit_session"]
    assert eng.evaluate("x", call, now=20.0) == []
    eng.commit(call)  # wall-clock default path


def test_loop_guard() -> None:
    eng = engine(loop_guard={"max_identical_consecutive": 3})
    call = ToolCall("fs.read_file", {"path": "a"})
    hist = [StepRecord(call), StepRecord(call)]
    assert rules(eng.evaluate("x", call, hist)) == ["loop_guard"]
    assert eng.evaluate("x", call, [StepRecord(call)]) == []
    assert (
        eng.evaluate("x", call, [StepRecord(call), StepRecord(ToolCall("x")), StepRecord(call)])
        == []
    )
    assert engine(loop_guard=None).evaluate("x", call, hist * 5) == []
    assert "loop_guard: 3 identical" in str(eng.evaluate("x", call, hist)[0])
