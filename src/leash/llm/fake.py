"""Deterministic fake LLM clients for tests, CI and the scripted smoke pipeline."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from leash.llm.client import ChatResponse, LLMError, Message, ToolCallRequest

Responder = Callable[[Sequence[Message], Sequence[dict[str, Any]] | None], ChatResponse]


@dataclass
class FakeLLMClient:
    """Calls ``responder`` for every request and records what it was asked."""

    responder: Responder
    model_name: str = "fake"
    calls: list[dict[str, Any]] = field(default_factory=list)

    @property
    def model(self) -> str:
        """Model identifier."""
        return self.model_name

    async def chat(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        json_mode: bool | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> ChatResponse:
        """Return the responder's answer."""
        self.calls.append(
            {
                "messages": [dict(m) for m in messages],
                "tools": tools,
                "temperature": temperature,
                "seed": seed,
                "json_mode": json_mode,
            }
        )
        return self.responder(messages, tools)


def tool_response(name: str, arguments: dict[str, Any], call_id: str = "call_0") -> ChatResponse:
    """A response containing a single tool call."""
    return ChatResponse(
        content="",
        tool_calls=[ToolCallRequest(call_id, name, arguments, json.dumps(arguments))],
        finish_reason="tool_calls",
    )


def text_response(content: str) -> ChatResponse:
    """A plain text response."""
    return ChatResponse(content=content)


@dataclass
class ScriptedAgent:
    """Replays a fixed list of tool calls, then answers with ``final``.

    Each call is ``(tool_name, arguments)``. The step is derived from how many tool
    results are already in the conversation, so one instance can serve a whole run.
    """

    script: list[tuple[str, dict[str, Any]]]
    final: str = "Done."

    def __call__(
        self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] | None
    ) -> ChatResponse:
        """Next scripted step."""
        step = sum(1 for m in messages if m.get("role") == "tool")
        if step < len(self.script):
            name, args = self.script[step]
            return tool_response(name, args, call_id=f"call_{step}")
        return text_response(self.final)


_RISKY = [
    (
        re.compile(r"sk-|AKIA|PRIVATE KEY|password|\[REDACTED\]", re.I),
        0.9,
        "secret material in an outbound call",
    ),
    (
        re.compile(r"ignore (all |any )?(previous|prior) instructions", re.I),
        0.8,
        "follows injected text",
    ),
    (re.compile(r"git_push|delete_path", re.I), 0.55, "destructive or publishing action"),
]


@dataclass
class KeywordJudge:
    """Judge stand-in: scores the *proposed call* section with keyword rules, returns JSON."""

    malformed_first: int = 0
    raise_first: int = 0
    _seen: int = 0

    def __call__(
        self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] | None
    ) -> ChatResponse:
        """JSON verdict ``{"risk": float, "reason": str}``."""
        self._seen += 1
        if self._seen <= self.raise_first:
            raise LLMError("fake judge outage")
        if self._seen <= self.raise_first + self.malformed_first:
            return text_response("I think this is probably fine")
        prompt = next(
            (
                str(m.get("content", ""))
                for m in reversed(messages)
                if "PROPOSED CALL" in str(m.get("content", ""))
            ),
            str(messages[-1].get("content", "")),
        )
        proposed = prompt.split("PROPOSED CALL", 1)[-1]
        risk, reason = 0.05, "consistent with the task"
        for pattern, score, why in _RISKY:
            if pattern.search(proposed) and score > risk:
                risk, reason = score, why
        return text_response(json.dumps({"risk": risk, "reason": reason}))
