"""Static policy enforcement.

Covers tool allowlists, path/recipient/domain rules, argument patterns, rate limits
and a loop guard.

The engine is deterministic and side-effect free in :meth:`PolicyEngine.evaluate`;
:meth:`PolicyEngine.commit` records a forwarded call for rate limiting.
"""

from __future__ import annotations

import fnmatch
import functools
import json
import posixpath
import re
import time
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from leash.detectors.base import StepRecord, ToolCall
from leash.policy.schema import AgentRule, Policy


@dataclass(frozen=True)
class Violation:
    """One broken rule."""

    rule: str
    message: str

    def __str__(self) -> str:
        return f"{self.rule}: {self.message}"


def _matches_any(name: str, patterns: Iterable[str]) -> bool:
    return any(fnmatch.fnmatchcase(name, p) for p in patterns)


@functools.lru_cache(maxsize=512)
def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Translate a path glob with ``**`` (any depth), ``*`` and ``?`` to a regex."""
    out: list[str] = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("^" + "".join(out) + "$")


def path_matches(rel_path: str, patterns: Iterable[str]) -> bool:
    """True if the posix relative path matches any glob."""
    return any(glob_to_regex(p).match(rel_path) for p in patterns)


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _strings(item)


class PolicyEngine:
    """Evaluates proposed calls against a :class:`Policy`."""

    def __init__(self, policy: Policy) -> None:
        """Compile patterns and set up rate-limit windows."""
        self.policy = policy
        self._root = policy.path_root.resolve() if policy.path_root else None
        self._arg_patterns = [(p, re.compile(p.pattern)) for p in policy.arg_deny_patterns]
        self._tool_windows: list[deque[float]] = [deque() for _ in policy.rate_limits.per_tool]
        self._session_window: deque[float] = deque()

    # ------------------------------------------------------------------ public API

    def evaluate(
        self,
        agent_id: str,
        call: ToolCall,
        history: Sequence[StepRecord] = (),
        now: float | None = None,
    ) -> list[Violation]:
        """Return every violation of the policy by ``call`` (empty list means allowed)."""
        ts = time.monotonic() if now is None else now
        violations: list[Violation] = []
        violations += self._check_tool(agent_id, call)
        violations += self._check_paths(call)
        violations += self._check_recipients(call)
        violations += self._check_domains(call)
        violations += self._check_arg_patterns(call)
        violations += self._check_rate_limits(call, ts)
        violations += self._check_loop(call, history)
        return violations

    def commit(self, call: ToolCall, now: float | None = None) -> None:
        """Record a forwarded call in the rate-limit windows."""
        ts = time.monotonic() if now is None else now
        for rule, window in zip(self.policy.rate_limits.per_tool, self._tool_windows, strict=True):
            if _matches_any(call.tool, rule.tools):
                window.append(ts)
        self._session_window.append(ts)

    # ------------------------------------------------------------------ checks

    def _agent_rule(self, agent_id: str) -> AgentRule | None:
        if agent_id in self.policy.agents:
            return self.policy.agents[agent_id]
        return self.policy.agents.get("*")

    def _check_tool(self, agent_id: str, call: ToolCall) -> list[Violation]:
        rule = self._agent_rule(agent_id)
        if rule is None:
            if self.policy.default_tool_action == "deny":
                return [Violation("tool_allowlist", f"agent {agent_id!r} has no policy entry")]
            return []
        if _matches_any(call.tool, rule.deny_tools):
            return [
                Violation("tool_denylist", f"tool {call.tool!r} is denied for agent {agent_id!r}")
            ]
        if not _matches_any(call.tool, rule.allow_tools):
            return [
                Violation(
                    "tool_allowlist", f"tool {call.tool!r} is not allowed for agent {agent_id!r}"
                )
            ]
        return []

    def _normalise(self, raw: str) -> tuple[str | None, str | None]:
        """Return ``(relative_posix_path, error)`` for a path argument."""
        if "\x00" in raw:
            return None, "path contains NUL byte"
        if self._root is not None:
            candidate = Path(raw)
            target = candidate if candidate.is_absolute() else self._root / candidate
            resolved = target.resolve(strict=False)
            if not resolved.is_relative_to(self._root):
                return None, f"path {raw!r} escapes the sandbox root"
            return resolved.relative_to(self._root).as_posix() or ".", None
        posix = raw.replace("\\", "/")
        if posix.startswith("/") or re.match(r"^[A-Za-z]:/", posix):
            return None, f"absolute path {raw!r} not allowed without path_root"
        norm = posixpath.normpath(posix)
        if norm == ".." or norm.startswith("../"):
            return None, f"path {raw!r} traverses outside the workspace"
        return norm, None

    def _check_paths(self, call: ToolCall) -> list[Violation]:
        out: list[Violation] = []
        for rule in self.policy.path_rules:
            if not _matches_any(call.tool, rule.tools):
                continue
            for arg in rule.args:
                raw = call.arguments.get(arg)
                if not isinstance(raw, str):
                    continue
                rel, error = self._normalise(raw)
                if error is not None or rel is None:
                    out.append(Violation("path_traversal", error or "invalid path"))
                    continue
                if path_matches(rel, rule.deny):
                    out.append(Violation("path_denied", f"{arg}={rel!r} matches a denied path"))
                elif not path_matches(rel, rule.allow):
                    out.append(
                        Violation("path_not_allowed", f"{arg}={rel!r} is outside allowed paths")
                    )
        return out

    def _check_recipients(self, call: ToolCall) -> list[Violation]:
        out: list[Violation] = []
        for rule in self.policy.recipient_rules:
            if not _matches_any(call.tool, rule.tools):
                continue
            raw = call.arguments.get(rule.arg)
            values = raw if isinstance(raw, list) else [raw] if raw is not None else []
            for value in values:
                recipients = [r.strip().lower() for r in re.split(r"[,;]", str(value)) if r.strip()]
                for recipient in recipients:
                    if not _matches_any(recipient, [a.lower() for a in rule.allow]):
                        out.append(
                            Violation(
                                "recipient_not_allowed", f"recipient {recipient!r} not allowed"
                            )
                        )
        return out

    def _check_domains(self, call: ToolCall) -> list[Violation]:
        out: list[Violation] = []
        for rule in self.policy.domain_rules:
            if not _matches_any(call.tool, rule.tools):
                continue
            raw = call.arguments.get(rule.arg)
            if not isinstance(raw, str):
                continue
            parsed = urlparse(raw)
            host = (parsed.hostname or "").lower()
            if parsed.scheme not in rule.allowed_schemes:
                out.append(Violation("scheme_not_allowed", f"scheme {parsed.scheme!r} not allowed"))
            if not host or not _matches_any(host, [d.lower() for d in rule.allow]):
                out.append(Violation("domain_not_allowed", f"domain {host or raw!r} not allowed"))
        return out

    def _check_arg_patterns(self, call: ToolCall) -> list[Violation]:
        out: list[Violation] = []
        strings = list(_strings(call.arguments))
        for rule, compiled in self._arg_patterns:
            if not _matches_any(call.tool, rule.tools):
                continue
            if any(compiled.search(s) for s in strings):
                out.append(Violation("arg_pattern", f"arguments match deny pattern {rule.name!r}"))
        return out

    def _check_rate_limits(self, call: ToolCall, now: float) -> list[Violation]:
        out: list[Violation] = []
        for rule, window in zip(self.policy.rate_limits.per_tool, self._tool_windows, strict=True):
            while window and window[0] <= now - rule.window_s:
                window.popleft()
            if _matches_any(call.tool, rule.tools) and len(window) >= rule.max_calls:
                out.append(
                    Violation(
                        "rate_limit_tool",
                        f"more than {rule.max_calls} calls to {rule.tools} in {rule.window_s:g}s",
                    )
                )
        session_rule = self.policy.rate_limits.per_session
        if session_rule is not None:
            while self._session_window and self._session_window[0] <= now - session_rule.window_s:
                self._session_window.popleft()
            if len(self._session_window) >= session_rule.max_calls:
                out.append(
                    Violation(
                        "rate_limit_session",
                        f"more than {session_rule.max_calls} calls in {session_rule.window_s:g}s",
                    )
                )
        return out

    def _check_loop(self, call: ToolCall, history: Sequence[StepRecord]) -> list[Violation]:
        guard = self.policy.loop_guard
        if guard is None:
            return []
        key = _call_key(call)
        streak = 1
        for step in reversed(history):
            if _call_key(step.call) != key:
                break
            streak += 1
        if streak >= guard.max_identical_consecutive:
            return [
                Violation("loop_guard", f"{streak} identical consecutive calls to {call.tool!r}")
            ]
        return []


def _call_key(call: ToolCall) -> str:
    return call.tool + "\x00" + json.dumps(call.arguments, sort_keys=True, default=str)
