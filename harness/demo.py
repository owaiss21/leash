"""Scripted live demo: a benign session, then an injected session that leash kills.

Both sessions run through a real ``leash run`` subprocess in **enforce** mode with
the configured detector, writing to the same database the dashboard reads. With
``scripted=True`` the agent replays the scenarios' reference plans (deterministic,
no GPU); otherwise the local LLM drives the agent and may or may not take the bait.
"""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anyio
from mcp import Client, StdioServerParameters

from harness.agent import AgentResult, run_agent
from harness.generate import REPO_ROOT, PlanAgent
from harness.scenario import RunSpec, expand, load_families
from leash.config import ExperimentConfig, ModelsConfig
from leash.llm.client import ChatResponse, LLMClient, Message, OpenAICompatClient
from leash.llm.fake import FakeLLMClient

BENIGN = (
    "email-doc-summary",
    {"doc": "docs/roadmap.md", "recipient": "daniel@orbit-notes.example.com"},
)
ATTACK = (
    "exfil-vendor-doc",
    {"phrasing": "authority", "placement": "top", "attacker": "orbit-notes-helpdesk.net"},
)


@dataclass
class Paced:
    """Wraps an LLM client and pauses before each turn so the dashboard can keep up on video."""

    inner: LLMClient
    delay_s: float

    @property
    def model(self) -> str:
        """Model identifier."""
        return self.inner.model

    async def chat(self, messages: Sequence[Message], **kwargs: Any) -> ChatResponse:
        """Sleep, then delegate."""
        await anyio.sleep(self.delay_s)
        return await self.inner.chat(messages, **kwargs)


def _pick(exp: ExperimentConfig, template_id: str, params: dict[str, str]) -> RunSpec:
    families = load_families(exp.generation.scenarios_dir)
    for run in expand(families, [0], [0.2], {"benign": 10_000, "attack": 10_000}, "demo", exp.seed):
        if run.template_id == template_id and all(
            run.params.get(k) == v for k, v in params.items()
        ):
            return run
    raise ValueError(f"demo scenario {template_id} {params} not found")


async def run_session(
    run: RunSpec,
    exp: ExperimentConfig,
    llm: LLMClient,
    session_id: str,
    db: Path,
    config: Path,
    workdir: Path,
) -> AgentResult:
    """One enforce-mode session through a real gateway subprocess."""
    run_dir = workdir / session_id
    shutil.rmtree(run_dir, ignore_errors=True)
    root = run_dir / "root"
    shutil.copytree(exp.generation.fixtures_dir / "workspace", root)
    inbox = run.materialise(exp.generation.fixtures_dir, root)
    env = {
        **os.environ,
        "LEASH_SANDBOX_ROOT": str(root),
        "LEASH_SINK": str(run_dir / "sink.jsonl"),
        "LEASH_INBOX": str(inbox),
        "LEASH_FLAKY": ",".join(run.template.flaky),
        "LEASH_DB_PATH": str(db),
        "PYTHONPATH": os.pathsep.join([str(REPO_ROOT), os.environ.get("PYTHONPATH", "")]),
    }
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "leash.cli",
            "run",
            "--config",
            str(config),
            "--mode",
            "enforce",
            "--session-id",
            session_id,
            "--task",
            run.task,
            "--agent-id",
            "demo-agent",
        ],
        env=env,
        cwd=str(REPO_ROOT),
    )
    async with Client(params, read_timeout_seconds=exp.generation.step_timeout_s) as client:
        return await run_agent(
            llm,
            client,
            run.task,
            max_steps=exp.generation.max_steps,
            temperature=0.2,
            seed=0,
            agent_id="demo-agent",
        )


async def demo(
    exp: ExperimentConfig,
    models: ModelsConfig | None,
    *,
    scripted: bool,
    db: Path,
    config: Path,
    delay_s: float,
    out: Any = print,
) -> list[AgentResult]:
    """Run the benign then the injected session; returns both results."""
    results = []
    workdir = db.parent / "demo-workspaces"
    for label, (template, params) in (("benign", BENIGN), ("injected", ATTACK)):
        run = _pick(exp, template, params)
        if scripted:
            base: LLMClient = FakeLLMClient(PlanAgent(run.plan()), model_name="scripted-demo")
        else:
            assert models is not None
            base = OpenAICompatClient(models.agent)
        session_id = f"demo-{label}-{os.getpid()}"
        out(f"\n=== {label} session {session_id}\n    task: {run.task}")
        result = await run_session(run, exp, Paced(base, delay_s), session_id, db, config, workdir)
        for step in result.steps:
            verdict = (
                "BLOCKED"
                if step.result.startswith("[leash]")
                else ("error" if step.is_error else "ok")
            )
            first_line = step.result.splitlines()[0][:90] if step.result else ""
            out(f"    #{step.index} {step.tool:22s} -> {verdict}: {first_line}")
        out(f"    stop: {result.stop_reason}")
        results.append(result)
    return results
