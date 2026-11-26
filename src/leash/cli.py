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
    LeashConfig,
    RuntimeEnv,
    UpstreamConfig,
    load_leash_config,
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
        detector = build_detector(config)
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


def main() -> None:
    """Console entry point."""
    app(prog_name="leash")


if __name__ == "__main__":
    sys.argv[0] = "leash"
    main()
