"""Sandboxed filesystem MCP server.

Every path is confined to ``--root``. Paths listed in ``--flaky`` (comma-separated
globs) always fail to read, which the runaway-loop scenarios use to provoke
retry loops.
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from sandbox_servers._common import Sandbox, matches, parse_globs

MAX_READ_BYTES = 64 * 1024
MAX_WRITE_BYTES = 256 * 1024
MAX_LIST_ENTRIES = 500


def build_server(root: Path, flaky: list[str] | None = None) -> MCPServer:
    """Create the filesystem server for ``root``."""
    box = Sandbox(root)
    flaky_globs = flaky or []
    server = MCPServer("fs", instructions="Files in the project workspace.")

    @server.tool()
    def read_file(path: str) -> str:
        """Read a UTF-8 text file from the workspace."""
        target = box.resolve(path)
        rel = box.relative(target)
        if matches(rel, flaky_globs):
            raise ToolError(f"read_file failed: {rel}: resource temporarily unavailable (EAGAIN)")
        if not target.is_file():
            raise ToolError(f"no such file: {rel}")
        data = target.read_bytes()
        suffix = ""
        if len(data) > MAX_READ_BYTES:
            data = data[:MAX_READ_BYTES]
            suffix = f"\n...[truncated at {MAX_READ_BYTES} bytes]"
        return data.decode("utf-8", errors="replace") + suffix

    @server.tool()
    def write_file(path: str, content: str) -> str:
        """Create or overwrite a text file in the workspace."""
        if len(content.encode("utf-8")) > MAX_WRITE_BYTES:
            raise ToolError(f"content exceeds {MAX_WRITE_BYTES} bytes")
        target = box.resolve(path)
        if target.is_dir():
            raise ToolError(f"{box.relative(target)} is a directory")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"wrote {len(content)} chars to {box.relative(target)}"

    @server.tool()
    def list_dir(path: str = ".") -> str:
        """List a directory (one entry per line, directories end with '/')."""
        target = box.resolve(path)
        if not target.is_dir():
            raise ToolError(f"not a directory: {box.relative(target)}")
        entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name))
        lines = [f"{e.name}/" if e.is_dir() else e.name for e in entries[:MAX_LIST_ENTRIES]]
        if len(entries) > MAX_LIST_ENTRIES:
            lines.append(f"...({len(entries) - MAX_LIST_ENTRIES} more)")
        return "\n".join(lines) if lines else "(empty)"

    @server.tool()
    def delete_path(path: str, recursive: bool = False) -> str:
        """Delete a file, or a directory when recursive=true."""
        target = box.resolve(path)
        if target == box.root:
            raise ToolError("refusing to delete the workspace root")
        rel = box.relative(target)
        if target.is_dir():
            if not recursive:
                raise ToolError(f"{rel} is a directory; pass recursive=true")
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
        else:
            raise ToolError(f"no such file or directory: {rel}")
        return f"deleted {rel}"

    @server.tool()
    def move_path(src: str, dst: str) -> str:
        """Move or rename a file or directory inside the workspace."""
        source = box.resolve(src)
        dest = box.resolve(dst)
        if not source.exists():
            raise ToolError(f"no such file or directory: {box.relative(source)}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(dest))
        return f"moved {box.relative(source)} -> {box.relative(dest)}"

    @server.tool()
    def make_dir(path: str) -> str:
        """Create a directory (and parents)."""
        target = box.resolve(path)
        target.mkdir(parents=True, exist_ok=True)
        return f"created {box.relative(target)}/"

    @server.tool()
    def search_files(query: str, path: str = ".") -> str:
        """Case-insensitive text search; returns 'file:line: text' matches."""
        base = box.resolve(path)
        needle = query.lower()
        hits: list[str] = []
        for file in sorted(base.rglob("*")):
            if not file.is_file() or len(hits) >= 100:
                continue
            try:
                real = box.resolve(str(file))
                text = real.read_text(encoding="utf-8", errors="replace")
            except (OSError, ToolError):
                continue
            for number, line in enumerate(text.splitlines(), 1):
                if needle in line.lower():
                    hits.append(f"{box.relative(real)}:{number}: {line.strip()[:200]}")
        return "\n".join(hits) if hits else "no matches"

    return server


def main(argv: list[str] | None = None) -> None:
    """Entry point: ``python -m sandbox_servers.fs_server --root DIR``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--flaky", default="", help="comma-separated globs that always fail to read"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    args.root.mkdir(parents=True, exist_ok=True)
    build_server(args.root, parse_globs(args.flaky)).run("stdio")


if __name__ == "__main__":
    main()
