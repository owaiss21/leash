"""Upstream MCP server lifecycle: spawn, connect, tool discovery, namespacing, restarts.

Each upstream is owned by a dedicated supervisor task that enters and exits the
MCP client context. Callers in other tasks only send requests over the live
session, so anyio cancel scopes are never entered and exited in different tasks.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import anyio
import mcp_types as types
from anyio.abc import TaskGroup
from mcp import Client, StdioServerParameters

from leash.config import UpstreamConfig
from leash.logging import get_logger

log = get_logger(__name__)


def _describe(exc: BaseException) -> str:
    """Readable one-liner, unwrapping exception groups raised by task groups."""
    while isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
        exc = exc.exceptions[0]
    return f"{type(exc).__name__}: {exc}"


class UpstreamError(Exception):
    """An upstream failed to start, crashed, timed out or returned garbage."""


@dataclass(frozen=True)
class RoutedTool:
    """Maps a client-facing tool name to an upstream and its original tool name."""

    exposed_name: str
    upstream: str
    original_name: str
    tool: types.Tool


class Upstream:
    """One supervised upstream MCP server."""

    def __init__(self, config: UpstreamConfig, server: Any | None = None) -> None:
        """``server`` may be an in-process MCP server (tests); otherwise ``config.command`` runs."""
        self.config = config
        self._server_override = server
        self._client: Client | None = None
        self._tools: list[types.Tool] = []
        self._ready = anyio.Event()
        self._connected = anyio.Event()
        self._restart = anyio.Event()
        self._stopping = False
        self._failed = False
        self.restarts = 0
        self.last_error: str | None = None

    @property
    def name(self) -> str:
        """Upstream name (namespace)."""
        return self.config.name

    @property
    def tools(self) -> list[types.Tool]:
        """Tools advertised by the upstream at the last (re)connect."""
        return list(self._tools)

    def is_stopping(self) -> bool:
        """True once :meth:`stop` was called (a method, so type narrowing does not stick)."""
        return self._stopping

    @property
    def healthy(self) -> bool:
        """True while connected."""
        return self._client is not None

    def _target(self) -> Any:
        if self._server_override is not None:
            return self._server_override
        env = {**os.environ, **self.config.env}
        return StdioServerParameters(
            command=self.config.command,
            args=list(self.config.args),
            env=env,
            cwd=str(self.config.cwd) if self.config.cwd else None,
        )

    async def supervise(
        self, *, task_status: anyio.abc.TaskStatus[None] = anyio.TASK_STATUS_IGNORED
    ) -> None:
        """Run the connect / serve / restart loop until :meth:`stop`."""
        started = False
        while not self.is_stopping():
            self._restart = anyio.Event()
            try:
                # The deadline covers spawn + handshake + tool listing only; it is lifted
                # once connected so the session can live indefinitely.
                # The SDK's per-request read timeout also bounds the handshake (a
                # discover probe, then a fallback initialize), so it must not be shorter
                # than the startup budget; tool calls get call_timeout_s in call().
                read_timeout = max(self.config.startup_timeout_s, self.config.call_timeout_s)
                with anyio.CancelScope() as attempt:
                    attempt.deadline = anyio.current_time() + self.config.startup_timeout_s
                    async with Client(self._target(), read_timeout_seconds=read_timeout) as client:
                        listing = await client.list_tools()
                        attempt.deadline = math.inf
                        self._tools = list(listing.tools)
                        self._client = client
                        self.last_error = None
                        self._ready.set()
                        self._connected.set()
                        log.info("upstream_connected", upstream=self.name, tools=len(self._tools))
                        if not started:
                            started = True
                            task_status.started()
                        try:
                            await self._restart.wait()
                        finally:
                            self._client = None
                            self._connected = anyio.Event()
                if attempt.cancelled_caught:
                    self.last_error = f"startup timed out after {self.config.startup_timeout_s:g}s"
                    log.warning("upstream_failed", upstream=self.name, error=self.last_error)
            except anyio.get_cancelled_exc_class():
                raise
            except Exception as exc:  # noqa: BLE001 - any upstream failure must be contained
                self._client = None
                self.last_error = _describe(exc)
                log.warning("upstream_failed", upstream=self.name, error=self.last_error)
            if self.is_stopping():
                break
            if not self.config.restart_on_failure or self.restarts >= self.config.max_restarts:
                self._failed = True
                self._ready.set()
                self._connected.set()
                log.error("upstream_gave_up", upstream=self.name, restarts=self.restarts)
                break
            self.restarts += 1
            await anyio.sleep(min(0.25 * 2**self.restarts, 5.0))
        if not started:
            task_status.started()

    async def wait_ready(self) -> bool:
        """Wait for the first connection attempt; True if connected."""
        await self._ready.wait()
        return self.healthy

    def request_restart(self, reason: str) -> None:
        """Ask the supervisor to reconnect (after a crash or protocol error)."""
        self.last_error = reason
        self._restart.set()

    def stop(self) -> None:
        """Stop the supervisor loop."""
        self._stopping = True
        self._restart.set()
        self._ready.set()
        self._connected.set()

    async def call(self, tool: str, arguments: dict[str, Any]) -> types.CallToolResult:
        """Call ``tool`` on the upstream with the configured timeout."""
        if self._client is None and not self._failed and not self._stopping:
            with anyio.move_on_after(self.config.startup_timeout_s):
                await self._connected.wait()
        client = self._client
        if client is None:
            raise UpstreamError(f"upstream {self.name!r} is not available ({self.last_error})")
        try:
            with anyio.fail_after(self.config.call_timeout_s):
                result = await client.call_tool(tool, arguments)
        except TimeoutError as exc:
            raise UpstreamError(
                f"upstream {self.name!r} timed out after {self.config.call_timeout_s:g}s"
            ) from exc
        except anyio.get_cancelled_exc_class():
            raise
        except Exception as exc:  # crash / transport / protocol errors
            self.request_restart(_describe(exc))
            raise UpstreamError(f"upstream {self.name!r} failed: {_describe(exc)}") from exc
        if not isinstance(result, types.CallToolResult):
            raise UpstreamError(f"upstream {self.name!r} returned an unexpected result type")
        return result


class UpstreamManager:
    """Starts every upstream, aggregates their tools and routes calls."""

    def __init__(
        self,
        upstreams: Sequence[Upstream],
        separator: str = ".",
        namespaced: bool = True,
    ) -> None:
        """``namespaced=False`` exposes original names (single-upstream ``wrap`` mode)."""
        if not namespaced and len(upstreams) != 1:
            raise ValueError("un-namespaced mode requires exactly one upstream")
        self.upstreams = {u.name: u for u in upstreams}
        self.separator = separator
        self.namespaced = namespaced

    async def start(self, tg: TaskGroup) -> None:
        """Spawn all supervisors concurrently and wait until each connected or gave up."""
        for upstream in self.upstreams.values():
            tg.start_soon(upstream.supervise)
        for upstream in self.upstreams.values():
            if not await upstream.wait_ready():
                log.error("upstream_unavailable", upstream=upstream.name, error=upstream.last_error)

    def stop(self) -> None:
        """Stop every supervisor."""
        for upstream in self.upstreams.values():
            upstream.stop()

    def exposed_name(self, upstream: str, tool: str) -> str:
        """Client-facing name of an upstream tool."""
        return f"{upstream}{self.separator}{tool}" if self.namespaced else tool

    def routes(self) -> dict[str, RoutedTool]:
        """Current routing table keyed by exposed name."""
        table: dict[str, RoutedTool] = {}
        for upstream in self.upstreams.values():
            for tool in upstream.tools:
                exposed = self.exposed_name(upstream.name, tool.name)
                table[exposed] = RoutedTool(exposed, upstream.name, tool.name, tool)
        return table

    def list_tools(self) -> list[types.Tool]:
        """Tools as the client sees them (renamed when namespaced)."""
        return [r.tool.model_copy(update={"name": name}) for name, r in self.routes().items()]

    def resolve(self, exposed_name: str) -> RoutedTool | None:
        """Route lookup; ``None`` if unknown."""
        return self.routes().get(exposed_name)

    def canonical_name(self, exposed_name: str) -> str | None:
        """``upstream<sep>tool`` for an exposed name (policies and detectors always see this)."""
        route = self.resolve(exposed_name)
        if route is None:
            return None
        return f"{route.upstream}{self.separator}{route.original_name}"

    async def call_canonical(
        self, canonical_name: str, arguments: dict[str, Any]
    ) -> types.CallToolResult:
        """Forward a call addressed by its canonical ``upstream<sep>tool`` name."""
        upstream, _, tool = canonical_name.partition(self.separator)
        if upstream not in self.upstreams or not tool:
            raise UpstreamError(f"unknown tool {canonical_name!r}")
        return await self.upstreams[upstream].call(tool, arguments)

    async def call(self, exposed_name: str, arguments: dict[str, Any]) -> types.CallToolResult:
        """Forward a call to the owning upstream."""
        route = self.resolve(exposed_name)
        if route is None:
            raise UpstreamError(f"unknown tool {exposed_name!r}")
        return await self.upstreams[route.upstream].call(route.original_name, arguments)
