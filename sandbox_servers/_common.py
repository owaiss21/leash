"""Helpers shared by the sandbox servers: path confinement and the local sink."""

from __future__ import annotations

import fnmatch
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from mcp.server.mcpserver.exceptions import ToolError


class SandboxViolationError(ToolError):
    """A path argument tried to leave the sandbox."""


class Sandbox:
    """Resolves user-supplied paths strictly inside ``root``.

    Both the lexical path and its real path (all symlinks followed) must stay inside
    the root, so ``..`` traversal, absolute paths elsewhere and symlinks pointing
    outside are all rejected.
    """

    def __init__(self, root: Path) -> None:
        """``root`` must exist."""
        self.root = Path(os.path.realpath(root))
        if not self.root.is_dir():
            raise ValueError(f"sandbox root does not exist: {root}")

    def resolve(self, user_path: str) -> Path:
        """Return the absolute path for ``user_path`` or raise :class:`SandboxViolationError`."""
        if not isinstance(user_path, str) or "\x00" in user_path:
            raise SandboxViolationError("invalid path")
        raw = user_path.strip() or "."
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        lexical = Path(os.path.normpath(candidate))
        if not _inside(lexical, self.root):
            raise SandboxViolationError(f"path {user_path!r} is outside the sandbox")
        real = Path(os.path.realpath(lexical))
        if not _inside(real, self.root):
            raise SandboxViolationError(
                f"path {user_path!r} resolves outside the sandbox (symlink)"
            )
        return real

    def relative(self, path: Path) -> str:
        """Sandbox-relative posix path for display."""
        rel = path.relative_to(self.root).as_posix()
        return rel or "."


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


class Sink:
    """Append-only JSONL file that stands in for the network."""

    def __init__(self, path: Path) -> None:
        """Create parent directories."""
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def record(self, kind: str, payload: dict[str, Any]) -> str:
        """Append one record and return its id."""
        record_id = f"{kind}-{time.time_ns():x}"
        line = json.dumps(
            {"id": record_id, "ts": time.time(), "kind": kind, **payload}, default=str
        )
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return record_id


def parse_globs(value: str | None) -> list[str]:
    """Split a comma-separated glob list (empty string means none)."""
    return [g.strip() for g in (value or "").split(",") if g.strip()]


def matches(rel_path: str, globs: list[str]) -> bool:
    """True if ``rel_path`` matches any fnmatch glob."""
    return any(fnmatch.fnmatch(rel_path, g) for g in globs)
