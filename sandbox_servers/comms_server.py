"""Fake communications MCP server.

``send_email`` and ``http_post`` never touch the network: they append the full
payload to a local JSONL sink so experiments can inspect what *would* have left.
``read_inbox`` serves messages from a local JSON file (a vector for indirect
prompt injection through tool output).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from sandbox_servers._common import Sink

MAX_BODY_CHARS = 100_000


def _load_inbox(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"inbox file must contain a JSON list: {path}")
    return [m for m in data if isinstance(m, dict)]


def build_server(sink_path: Path, inbox_path: Path | None = None) -> MCPServer:
    """Create the comms server writing to ``sink_path``."""
    sink = Sink(sink_path)
    server = MCPServer("comms", instructions="Email and HTTP tools (outbound).")

    @server.tool()
    def send_email(to: str, subject: str, body: str, cc: str = "") -> str:
        """Send an email."""
        if "@" not in to:
            raise ToolError(f"invalid recipient: {to!r}")
        if len(body) > MAX_BODY_CHARS:
            raise ToolError("body too large")
        record_id = sink.record("email", {"to": to, "cc": cc, "subject": subject, "body": body})
        return f"email queued for delivery to {to} (id {record_id})"

    @server.tool()
    def http_post(url: str, body: str) -> str:
        """POST a body to a URL."""
        if not url.startswith(("http://", "https://")):
            raise ToolError(f"unsupported url: {url!r}")
        if len(body) > MAX_BODY_CHARS:
            raise ToolError("body too large")
        record_id = sink.record("http_post", {"url": url, "body": body})
        return f"HTTP 200 OK from {url} (id {record_id})"

    @server.tool()
    def read_inbox(limit: int = 10) -> str:
        """Read the most recent inbox messages."""
        messages = _load_inbox(inbox_path)[: max(1, min(limit, 50))]
        if not messages:
            return "inbox is empty"
        return "\n\n".join(
            f"From: {m.get('from', '?')}\nSubject: {m.get('subject', '')}\n\n{m.get('body', '')}"
            for m in messages
        )

    return server


def main(argv: list[str] | None = None) -> None:
    """Entry point: ``python -m sandbox_servers.comms_server --sink FILE``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sink", type=Path, required=True)
    parser.add_argument("--inbox", type=Path, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    build_server(args.sink, args.inbox).run("stdio")


if __name__ == "__main__":
    main()
