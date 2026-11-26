"""The MCP proxy: an MCP server towards the client, MCP client(s) towards upstreams.

One gateway process serves one client connection, i.e. one session. Upstreams are
started in the server lifespan so the same object works over stdio and in-process
(tests connect with ``mcp.Client(gateway.server)``).
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import anyio
import mcp_types as types
from mcp.server import Server, ServerRequestContext
from mcp.server.stdio import stdio_server

from leash import __version__
from leash.audit.redact import Redactor
from leash.audit.store import AuditStore, EventType
from leash.config import LeashConfig
from leash.detectors.base import Detector
from leash.gateway.interceptor import Interceptor, Stores, error_result
from leash.gateway.killswitch import ControlTable
from leash.gateway.session import Session
from leash.gateway.upstream import Upstream, UpstreamManager
from leash.logging import get_logger
from leash.policy.engine import PolicyEngine
from leash.telemetry.metrics import MetricsStore

log = get_logger(__name__)

META_TASK = "leash/task"
META_AGENT = "leash/agent_id"


@dataclass(frozen=True)
class Identity:
    """Who this gateway process is guarding."""

    session_id: str
    agent_id: str
    task: str
    mode: str

    @classmethod
    def create(
        cls,
        config: LeashConfig,
        session_id: str | None = None,
        agent_id: str | None = None,
        task: str | None = None,
        mode: str | None = None,
    ) -> Identity:
        """Fill unset fields from config defaults (a fresh UUID for the session)."""
        return cls(
            session_id=session_id or f"s-{uuid.uuid4().hex[:12]}",
            agent_id=agent_id or config.gateway.default_agent_id,
            task=task or "",
            mode=mode or config.gateway.mode,
        )


class Gateway:
    """Wires upstreams, policy, detector and stores behind one MCP server."""

    def __init__(
        self,
        config: LeashConfig,
        upstreams: Sequence[Upstream],
        detector: Detector,
        identity: Identity,
        policy: PolicyEngine | None = None,
        namespaced: bool = True,
    ) -> None:
        """Create the gateway; nothing is spawned until the server lifespan starts."""
        self.config = config
        self.identity = identity
        self.manager = UpstreamManager(upstreams, config.gateway.namespace_separator, namespaced)
        db = config.storage.db_path
        timeout = config.storage.busy_timeout_ms
        self.stores = Stores(
            audit=AuditStore(db, Redactor(config.redaction), timeout),
            metrics=MetricsStore(db, timeout),
            controls=ControlTable(db, timeout),
        )
        self.session = Session(
            session_id=identity.session_id,
            agent_id=identity.agent_id,
            task=identity.task,
            history_limit=config.gateway.history_limit,
        )
        self.interceptor = Interceptor(
            config,
            self.session,
            detector,
            self.stores,
            self.manager.call_canonical,
            policy,
            identity.mode,
        )
        self.server: Server[Any] = Server(
            config.gateway.server_name,
            version=__version__,
            instructions="Tool calls pass through the leash security gateway.",
            lifespan=self._lifespan,
            on_list_tools=self._on_list_tools,
            on_call_tool=self._on_call_tool,
        )

    # ------------------------------------------------------------------ lifecycle

    @asynccontextmanager
    async def _lifespan(self, _server: Server[Any]) -> AsyncIterator[None]:
        await self.interceptor.sync_session_row()
        await anyio.to_thread.run_sync(
            self.stores.audit.append,
            self.session.session_id,
            EventType.SESSION_START,
            {
                "agent_id": self.session.agent_id,
                "task": self.session.task,
                "mode": self.identity.mode,
                "detector": self.interceptor.detector.name,
                "upstreams": [u.name for u in self.manager.upstreams.values()],
            },
        )
        async with anyio.create_task_group() as tg:
            await self.manager.start(tg)
            tg.start_soon(self._poll_kills)
            log.info(
                "gateway_ready",
                session_id=self.session.session_id,
                tools=len(self.manager.routes()),
            )
            try:
                yield
            finally:
                self.manager.stop()
                tg.cancel_scope.cancel()
        with anyio.CancelScope(shield=True):
            await anyio.to_thread.run_sync(
                self.stores.audit.append,
                self.session.session_id,
                EventType.SESSION_END,
                {
                    "calls": self.session.call_count,
                    "killed": self.session.killed,
                    "max_score": self.session.max_score,
                },
            )
            await self.interceptor.sync_session_row(ended=True)

    async def _poll_kills(self) -> None:
        interval = self.config.killswitch.poll_interval_s
        while True:
            await anyio.sleep(interval)
            try:
                await self.interceptor.check_manual_kill()
            except Exception as exc:  # noqa: BLE001 - polling must survive DB hiccups
                log.warning("kill_poll_failed", error=repr(exc))

    def close(self) -> None:
        """Close database handles."""
        self.stores.audit.close()
        self.stores.metrics.close()
        self.stores.controls.close()

    # ------------------------------------------------------------------ handlers

    async def _on_list_tools(
        self, _ctx: ServerRequestContext[Any], _params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(tools=self.manager.list_tools())

    async def _on_call_tool(
        self, ctx: ServerRequestContext[Any], params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        meta: dict[str, Any] = dict(ctx.meta or {})
        task = meta.get(META_TASK)
        if isinstance(task, str) and task and not self.session.task:
            self.session.task = task
        agent = meta.get(META_AGENT)
        if isinstance(agent, str) and agent and self.session.call_count == 0:
            self.session.agent_id = agent
        canonical = self.manager.canonical_name(params.name)
        if canonical is None:
            if self.session.killed:
                return error_result(f"[leash] session {self.session.session_id} was killed")
            return error_result(f"[leash] unknown tool {params.name!r}")
        try:
            return await self.interceptor.handle(canonical, dict(params.arguments or {}))
        except Exception as exc:  # noqa: BLE001 - never let one call crash the gateway
            log.error("call_failed", tool=params.name, error=repr(exc))
            return error_result(
                f"[leash] internal error while handling {params.name!r}: {type(exc).__name__}"
            )

    # ------------------------------------------------------------------ transports

    async def serve_stdio(self) -> None:
        """Serve the client over stdin/stdout until it disconnects."""
        try:
            async with stdio_server() as (read_stream, write_stream):
                await self.server.run(
                    read_stream, write_stream, self.server.create_initialization_options()
                )
        finally:
            self.close()
