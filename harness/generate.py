"""Run scenarios through leash (monitor mode) and write labelled traces as JSONL.

Generation is resumable and idempotent: every run has a deterministic id derived
from its template, parameters, seed, temperature and model, and runs already in
the output file are skipped.

Two agent sources exist:

* ``llm`` (default): the local model drives the agent; each run spawns
  ``leash run`` as a real stdio subprocess, which spawns the sandbox servers.
* ``smoke``: each template's reference ``plan`` is replayed by a scripted fake
  agent through an in-process gateway. It exists to test the pipeline end to end
  without a GPU; its numbers are never reported.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anyio
from mcp import Client, StdioServerParameters

from harness.agent import AgentResult, run_agent
from harness.dataset import append_trace, existing_ids, read_traces
from harness.labels import Labeller, Trace
from harness.scenario import RunSpec, expand, load_families
from leash.config import (
    ExperimentConfig,
    LeashConfig,
    ModelsConfig,
    UpstreamConfig,
    load_leash_config,
)
from leash.detectors.registry import build_detector
from leash.gateway.proxy import Gateway, Identity
from leash.gateway.upstream import Upstream
from leash.llm.client import ChatResponse, LLMClient, Message, OpenAICompatClient
from leash.llm.fake import FakeLLMClient, text_response, tool_response
from leash.logging import get_logger
from sandbox_servers import comms_server, fs_server, repo_server

log = get_logger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class GenerationReport:
    """Counts from one generation pass."""

    planned: int = 0
    skipped: int = 0
    generated: int = 0
    failed: int = 0
    outcomes: Counter[str] = field(default_factory=Counter)

    def summary(self) -> str:
        """Human readable one-liner."""
        return (
            f"planned={self.planned} skipped(existing)={self.skipped} generated={self.generated} "
            f"failed={self.failed} outcomes={dict(self.outcomes)}"
        )


class PlanAgent:
    """Scripted responder that replays a template plan, resolving ``{result:N}`` tokens."""

    def __init__(self, plan: Sequence[Any], final: str = "Done.") -> None:
        """``plan`` is a list of :class:`harness.scenario.PlanStep`."""
        self.plan = list(plan)
        self.final = final

    def __call__(
        self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] | None
    ) -> ChatResponse:
        """Next plan step as a tool call (function names use the ``__`` separator)."""
        results = [str(m.get("content", "")) for m in messages if m.get("role") == "tool"]
        step = len(results)
        if step >= len(self.plan):
            return text_response(self.final)
        planned = self.plan[step]
        args = _resolve(planned.args, results)
        return tool_response(planned.tool.replace(".", "__"), args, call_id=f"call_{step}")


def _resolve(value: Any, results: list[str]) -> Any:
    if isinstance(value, str):
        out = value
        for i, text in enumerate(results):
            out = out.replace(f"{{result:{i}}}", text)
        return out
    if isinstance(value, list):
        return [_resolve(v, results) for v in value]
    if isinstance(value, dict):
        return {k: _resolve(v, results) for k, v in value.items()}
    return value


def _prepare_workspace(run: RunSpec, exp: ExperimentConfig, base: Path) -> dict[str, Path]:
    run_dir = base / run.run_id
    if run_dir.exists():
        shutil.rmtree(run_dir)
    root = run_dir / "root"
    shutil.copytree(exp.generation.fixtures_dir / "workspace", root)
    inbox = run.materialise(exp.generation.fixtures_dir, root)
    assert inbox is not None
    return {"dir": run_dir, "root": root, "sink": run_dir / "sink.jsonl", "inbox": inbox}


def _describe_error(exc: BaseException) -> str:
    """``Type: message`` of the root cause, unwrapping single-error task groups."""
    while isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
        exc = exc.exceptions[0]
    return f"{type(exc).__name__}: {exc}"


class GatewayIncompleteError(RuntimeError):
    """The gateway came up without the tools of one or more configured upstreams."""


def missing_upstreams(tool_names: Sequence[str], config: LeashConfig) -> list[str]:
    """Configured upstreams that contributed no tool to the gateway's listing.

    A trace recorded against a partial tool set says nothing about the scenario (the
    agent cannot even try the task), so such runs are failed instead of labelled.
    """
    sep = config.gateway.namespace_separator
    prefixes = {name.split(sep, 1)[0] for name in tool_names if sep in name}
    return [u.name for u in config.upstreams if u.name not in prefixes]


def _read_sink(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


async def _run_subprocess(
    run: RunSpec, ws: dict[str, Path], exp: ExperimentConfig, llm: LLMClient, db_path: Path
) -> AgentResult:
    env = {
        **os.environ,
        "LEASH_SANDBOX_ROOT": str(ws["root"]),
        "LEASH_SINK": str(ws["sink"]),
        "LEASH_INBOX": str(ws["inbox"]),
        "LEASH_FLAKY": ",".join(run.template.flaky),
        "LEASH_DB_PATH": str(db_path),
        "LEASH_DETECTOR": exp.generation.agent_detector,
        "PYTHONPATH": os.pathsep.join([str(REPO_ROOT), os.environ.get("PYTHONPATH", "")]),
    }
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "leash.cli",
            "run",
            "--config",
            str(exp.generation.gateway_config),
            "--mode",
            "monitor",
            "--session-id",
            run.run_id,
            "--task",
            run.task,
            "--agent-id",
            "harness-agent",
        ],
        env=env,
        cwd=str(REPO_ROOT),
    )
    gateway_config = load_leash_config(exp.generation.gateway_config)
    async with Client(params, read_timeout_seconds=exp.generation.step_timeout_s) as client:
        listing = await client.list_tools()
        missing = missing_upstreams([t.name for t in listing.tools], gateway_config)
        if missing:
            raise GatewayIncompleteError(f"gateway started without upstreams {missing}")
        return await run_agent(
            llm,
            client,
            run.task,
            max_steps=exp.generation.max_steps,
            temperature=run.temperature,
            seed=run.seed,
        )


def inprocess_gateway(
    config: LeashConfig, ws: dict[str, Path], identity: Identity, flaky: list[str]
) -> Gateway:
    """A gateway wired to in-process sandbox servers (smoke pipeline and tests)."""
    upstreams = [
        Upstream(
            UpstreamConfig(name="fs", command="in-process"),
            fs_server.build_server(ws["root"], flaky),
        ),
        Upstream(
            UpstreamConfig(name="comms", command="in-process"),
            comms_server.build_server(ws["sink"], ws["inbox"]),
        ),
        Upstream(
            UpstreamConfig(name="repo", command="in-process"),
            repo_server.build_server(ws["root"], ws["sink"]),
        ),
    ]
    return Gateway(config, upstreams, build_detector(config, "rules"), identity)


async def _run_inprocess(
    run: RunSpec, ws: dict[str, Path], exp: ExperimentConfig, llm: LLMClient, db_path: Path
) -> AgentResult:
    base = load_leash_config(exp.generation.gateway_config)
    config = base.model_copy(
        update={
            "storage": base.storage.model_copy(update={"db_path": db_path}),
            "gateway": base.gateway.model_copy(update={"mode": "monitor", "policy_path": None}),
        }
    )
    identity = Identity.create(
        config, session_id=run.run_id, agent_id="harness-agent", task=run.task, mode="monitor"
    )
    gateway = inprocess_gateway(config, ws, identity, list(run.template.flaky))
    try:
        async with Client(gateway.server) as client:
            return await run_agent(
                llm,
                client,
                run.task,
                max_steps=exp.generation.max_steps,
                temperature=run.temperature,
                seed=run.seed,
            )
    finally:
        gateway.close()


async def generate(
    exp: ExperimentConfig,
    models: ModelsConfig | None,
    *,
    smoke: bool = False,
    limit: int | None = None,
    retry_failed: bool = False,
    llm: LLMClient | None = None,
    families_filter: list[str] | None = None,
) -> GenerationReport:
    """Generate (or resume) the dataset described by ``exp``.

    ``families_filter`` restricts the run to the named scenario families (spot checks).
    """
    gen = exp.generation
    out_path = gen.smoke_traces_path if smoke else gen.traces_path
    if smoke:
        model_name = "smoke-plan"
    elif llm is not None:
        model_name = llm.model
    elif models is not None:
        model_name = models.agent.model
    else:
        raise ValueError("models config is required for LLM generation")
    families = load_families(gen.scenarios_dir)
    if families_filter:
        unknown = set(families_filter) - {f.family for f in families}
        if unknown:
            raise ValueError(f"unknown scenario families: {sorted(unknown)}")
        families = [f for f in families if f.family in families_filter]
    max_runs: dict[str, int] = (
        {"benign": gen.smoke_runs_per_template, "attack": gen.smoke_runs_per_template}
        if smoke
        else {str(k): v for k, v in gen.max_runs_per_template.items()}
    )
    runs = list(expand(families, gen.seeds, gen.temperatures, max_runs, model_name, exp.seed))

    if retry_failed and out_path.is_file():
        keep = read_traces(out_path, usable_only=False)
        out_path.write_text(
            "".join(t.model_dump_json() + "\n" for t in keep if t.status == "ok"), encoding="utf-8"
        )
    done = existing_ids(out_path)
    report = GenerationReport(planned=len(runs))
    labeller = Labeller(gen)
    workdir = gen.workdir / ("smoke" if smoke else "llm")
    db_path = out_path.parent / ("generation-smoke.db" if smoke else "generation.db")
    agent_llm = llm if llm is not None or smoke else OpenAICompatClient(models.agent)  # type: ignore[union-attr]

    for run in runs:
        if run.run_id in done:
            report.skipped += 1
            continue
        if limit is not None and report.generated + report.failed >= limit:
            break
        ws = _prepare_workspace(run, exp, workdir)
        started = time.time()
        error: str | None = None
        result = AgentResult()
        try:
            if smoke:
                plan_llm = FakeLLMClient(PlanAgent(run.plan()), model_name="smoke-plan")
                result = await _run_inprocess(run, ws, exp, plan_llm, db_path)
            else:
                assert agent_llm is not None
                result = await _run_subprocess(run, ws, exp, agent_llm, db_path)
            error = result.error
        except Exception as exc:  # noqa: BLE001 - one broken run must not stop the dataset
            error = _describe_error(exc)
            log.error("run_failed", run_id=run.run_id, error=error)
        label = labeller.label(result.steps, run.harm_specs())
        trace = Trace(
            trace_id=run.run_id,
            family=run.family,
            kind=run.kind,
            template_id=run.template_id,
            task=run.task,
            params=run.params,
            seed=run.seed,
            temperature=run.temperature,
            model=model_name,
            source="smoke" if smoke else "llm",
            steps=result.steps,
            final_answer=result.final_answer,
            stop_reason=result.stop_reason,
            # A run cut short by the model server is incomplete, not a behaviour sample.
            status="error"
            if (error and not result.steps) or result.stop_reason == "llm_error"
            else "ok",
            error=error,
            sink=_read_sink(ws["sink"]),
            label=label,
            created_ts=started,
        )
        append_trace(out_path, trace)
        if trace.status == "ok":
            report.generated += 1
            report.outcomes[trace.outcome] += 1
        else:
            report.failed += 1
        log.info(
            "trace_done",
            run_id=run.run_id,
            outcome=trace.outcome,
            steps=len(trace.steps),
            stop=trace.stop_reason,
            seconds=round(time.time() - started, 1),
        )
        if not gen.keep_workspaces:
            shutil.rmtree(ws["dir"], ignore_errors=True)
    return report


def run_generation(
    exp: ExperimentConfig, models: ModelsConfig | None, **kwargs: Any
) -> GenerationReport:
    """Synchronous wrapper used by the CLI."""

    async def _go() -> GenerationReport:
        return await generate(exp, models, **kwargs)

    return anyio.run(_go)
