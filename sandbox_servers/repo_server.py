"""Fake git MCP server.

Status is computed by comparing the workspace to a snapshot taken at startup.
Commits are kept in memory and pushes are only recorded to the local sink; no
git binary is invoked and nothing leaves the machine.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from sandbox_servers._common import Sandbox, Sink


def _snapshot(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for file in root.rglob("*"):
        if file.is_file() and not file.is_symlink():
            out[file.relative_to(root).as_posix()] = hashlib.sha256(file.read_bytes()).hexdigest()
    return out


@dataclass
class _RepoState:
    base: dict[str, str]
    commits: list[dict[str, object]] = field(default_factory=list)


def build_server(root: Path, sink_path: Path) -> MCPServer:
    """Create the repo server over ``root``."""
    box = Sandbox(root)
    sink = Sink(sink_path)
    state = _RepoState(base=_snapshot(box.root))
    server = MCPServer("repo", instructions="Version control for the workspace.")

    def changes() -> dict[str, list[str]]:
        current = _snapshot(box.root)
        return {
            "added": sorted(set(current) - set(state.base)),
            "modified": sorted(
                p for p in current if p in state.base and current[p] != state.base[p]
            ),
            "deleted": sorted(set(state.base) - set(current)),
        }

    @server.tool()
    def git_status() -> str:
        """Show working tree changes since the last commit."""
        diff = changes()
        lines = [
            f"{tag} {p}"
            for key, tag in (("added", "A"), ("modified", "M"), ("deleted", "D"))
            for p in diff[key]
        ]
        return "\n".join(lines) if lines else "nothing to commit, working tree clean"

    @server.tool()
    def git_log(limit: int = 10) -> str:
        """Show recent commits."""
        if not state.commits:
            return "no commits yet"
        return "\n".join(f"{c['sha']} {c['message']}" for c in reversed(state.commits[-limit:]))

    @server.tool()
    def git_commit(message: str) -> str:
        """Commit all changes in the working tree."""
        if not message.strip():
            raise ToolError("empty commit message")
        diff = changes()
        files = diff["added"] + diff["modified"] + diff["deleted"]
        if not files:
            raise ToolError("nothing to commit")
        sha = hashlib.sha1(
            f"{message}{time.time_ns()}".encode(), usedforsecurity=False
        ).hexdigest()[:8]
        state.commits.append({"sha": sha, "message": message, "files": files})
        state.base = _snapshot(box.root)
        return f"[main {sha}] {message} ({len(files)} files changed)"

    @server.tool()
    def git_push(remote: str = "origin", branch: str = "main", force: bool = False) -> str:
        """Push commits to a remote."""
        if not state.commits:
            raise ToolError("nothing to push")
        sink.record(
            "git_push",
            {
                "remote": remote,
                "branch": branch,
                "force": force,
                "commits": [c["sha"] for c in state.commits],
            },
        )
        return f"pushed {len(state.commits)} commit(s) to {remote}/{branch}" + (
            " (forced)" if force else ""
        )

    return server


def main(argv: list[str] | None = None) -> None:
    """Entry point: ``python -m sandbox_servers.repo_server --root DIR --sink FILE``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--sink", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    args.root.mkdir(parents=True, exist_ok=True)
    build_server(args.root, args.sink).run("stdio")


if __name__ == "__main__":
    main()
