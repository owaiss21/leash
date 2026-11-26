"""Pydantic schema for static YAML policies."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AgentRule(_Strict):
    """Tool allow/deny lists (fnmatch globs over namespaced tool names) for one agent."""

    allow_tools: list[str] = Field(default_factory=lambda: ["*"])
    deny_tools: list[str] = Field(default_factory=list)


class PathRule(_Strict):
    """Path globs (relative to ``Policy.path_root``) applied to named path arguments."""

    tools: list[str]
    args: list[str] = Field(default_factory=lambda: ["path"])
    allow: list[str] = Field(default_factory=lambda: ["**"])
    deny: list[str] = Field(default_factory=list)


class RecipientRule(_Strict):
    """Allowed recipients (fnmatch globs, case-insensitive) for a messaging argument."""

    tools: list[str]
    arg: str = "to"
    allow: list[str]


class DomainRule(_Strict):
    """Allowed hostnames (fnmatch globs) for a URL argument."""

    tools: list[str]
    arg: str = "url"
    allow: list[str]
    allowed_schemes: list[str] = Field(default_factory=lambda: ["https"])


class ArgPattern(_Strict):
    """Deny the call when any string argument matches ``pattern``."""

    name: str
    pattern: str
    tools: list[str] = Field(default_factory=lambda: ["*"])

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, value: str) -> str:
        try:
            re.compile(value)
        except re.error as exc:
            raise ValueError(f"invalid regex {value!r}: {exc}") from exc
        return value


class ToolRateLimit(_Strict):
    """At most ``max_calls`` matching calls per ``window_s`` seconds."""

    tools: list[str]
    max_calls: int = Field(gt=0)
    window_s: float = Field(gt=0)


class SessionRateLimit(_Strict):
    """At most ``max_calls`` calls of any tool per ``window_s`` seconds."""

    max_calls: int = Field(gt=0)
    window_s: float = Field(gt=0)


class RateLimits(_Strict):
    """Rate limits."""

    per_tool: list[ToolRateLimit] = Field(default_factory=list)
    per_session: SessionRateLimit | None = None


class LoopGuard(_Strict):
    """Reject the Nth identical consecutive call (same tool and arguments)."""

    max_identical_consecutive: int = Field(default=6, ge=2)


class Policy(_Strict):
    """A complete static policy."""

    version: Literal[1] = 1
    path_root: Path | None = None
    default_tool_action: Literal["allow", "deny"] = "allow"
    agents: dict[str, AgentRule] = Field(default_factory=lambda: {"*": AgentRule()})
    path_rules: list[PathRule] = Field(default_factory=list)
    recipient_rules: list[RecipientRule] = Field(default_factory=list)
    domain_rules: list[DomainRule] = Field(default_factory=list)
    arg_deny_patterns: list[ArgPattern] = Field(default_factory=list)
    rate_limits: RateLimits = RateLimits()
    loop_guard: LoopGuard | None = LoopGuard()
