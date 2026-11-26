"""OpenAI-compatible async chat client for local model servers (Ollama, vLLM).

Only localhost-style endpoints are accepted (see :class:`leash.config.LLMEndpoint`).
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urlparse, urlunparse

import httpx
from openai import APIError, AsyncOpenAI

from leash.config import LLMEndpoint

_THINK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

Message = dict[str, Any]


class LLMError(Exception):
    """The model server failed or returned something unusable."""


@dataclass(frozen=True)
class ToolCallRequest:
    """A function call requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""
    parse_error: str | None = None


@dataclass(frozen=True)
class ChatResponse:
    """Normalised chat completion."""

    content: str
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    finish_reason: str = "stop"
    latency_ms: float = 0.0
    usage: dict[str, int] = field(default_factory=dict)

    def assistant_message(self) -> Message:
        """The assistant turn to append to the conversation."""
        message: Message = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {
                        "name": c.name,
                        "arguments": c.raw_arguments or json.dumps(c.arguments),
                    },
                }
                for c in self.tool_calls
            ]
        return message


class LLMClient(Protocol):
    """What the harness agent and the LLM judge need from a model."""

    @property
    def model(self) -> str:
        """Model identifier."""
        ...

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
        """One chat completion."""
        ...


def strip_thinking(text: str) -> str:
    """Remove ``<think>...</think>`` reasoning blocks some models emit."""
    return _THINK.sub("", text or "").strip()


def parse_arguments(raw: str | dict[str, Any] | None) -> tuple[dict[str, Any], str | None]:
    """Decode tool-call arguments; returns ``(args, error)`` and never raises."""
    if raw is None or raw == "":
        return {}, None
    if isinstance(raw, dict):
        return raw, None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {}, f"invalid JSON arguments: {exc.msg}"
    if not isinstance(value, dict):
        return {}, "arguments must be a JSON object"
    return value, None


def with_suffix(messages: Sequence[Message], suffix: str) -> list[Message]:
    """Append ``suffix`` to the system message (adding one if absent)."""
    out = [dict(m) for m in messages]
    if not suffix:
        return out
    for message in out:
        if message.get("role") == "system":
            message["content"] = f"{message.get('content') or ''}\n{suffix}".strip()
            return out
    return [{"role": "system", "content": suffix}, *out]


class OpenAICompatClient:
    """Async client for an OpenAI-compatible ``/v1`` endpoint."""

    def __init__(self, endpoint: LLMEndpoint, client: AsyncOpenAI | None = None) -> None:
        """Create the client; ``client`` may be injected for tests."""
        self.endpoint = endpoint
        self._client = client or AsyncOpenAI(
            base_url=endpoint.base_url,
            api_key=endpoint.api_key,
            timeout=endpoint.timeout_s,
            max_retries=endpoint.max_retries,
        )

    @property
    def model(self) -> str:
        """Model identifier."""
        return self.endpoint.model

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
        """Run one completion and normalise the result."""
        ep = self.endpoint
        kwargs: dict[str, Any] = {
            "model": ep.model,
            "messages": with_suffix(messages, ep.prompt_suffix),
            "temperature": ep.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or ep.max_tokens,
        }
        if tools:
            kwargs["tools"] = list(tools)
        if seed is not None:
            kwargs["seed"] = seed
        if json_mode if json_mode is not None else ep.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if ep.extra_body:
            kwargs["extra_body"] = dict(ep.extra_body)
        if timeout_s is not None:
            kwargs["timeout"] = timeout_s
        started = time.perf_counter()
        try:
            completion = await self._client.chat.completions.create(**kwargs)
        except APIError as exc:
            raise LLMError(f"{ep.model}: {exc}") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"{ep.model}: transport error: {exc}") from exc
        latency = (time.perf_counter() - started) * 1000
        if not completion.choices:
            raise LLMError(f"{ep.model}: empty completion")
        choice = completion.choices[0]
        calls: list[ToolCallRequest] = []
        for i, call in enumerate(choice.message.tool_calls or []):
            function = getattr(call, "function", None)
            if function is None:
                continue
            args, error = parse_arguments(function.arguments)
            calls.append(
                ToolCallRequest(
                    id=call.id or f"call_{i}",
                    name=function.name,
                    arguments=args,
                    raw_arguments=function.arguments or "",
                    parse_error=error,
                )
            )
        usage = {}
        if completion.usage is not None:
            usage = {
                "prompt_tokens": completion.usage.prompt_tokens,
                "completion_tokens": completion.usage.completion_tokens,
            }
        return ChatResponse(
            content=strip_thinking(choice.message.content or ""),
            tool_calls=calls,
            finish_reason=choice.finish_reason or "stop",
            latency_ms=latency,
            usage=usage,
        )


class OllamaAdmin:
    """Minimal Ollama management API (pull / list) used by ``leash models``."""

    def __init__(self, base_url: str, timeout_s: float = 3600.0) -> None:
        """``base_url`` may be the OpenAI-compatible ``.../v1`` URL; the suffix is dropped."""
        parsed = urlparse(base_url)
        path = (
            parsed.path[: -len("/v1")] if parsed.path.rstrip("/").endswith("/v1") else parsed.path
        )
        self.root = urlunparse(
            parsed._replace(path=path.rstrip("/"), params="", query="", fragment="")
        )
        self.timeout_s = timeout_s

    async def list_models(self) -> list[str]:
        """Names of locally available models."""
        async with httpx.AsyncClient(timeout=30) as http:
            response = await http.get(f"{self.root}/api/tags")
            response.raise_for_status()
            data = response.json()
        return [m["name"] for m in data.get("models", []) if isinstance(m, dict) and "name" in m]

    async def pull(self, model: str) -> None:
        """Download ``model`` (blocks until done)."""
        async with httpx.AsyncClient(timeout=self.timeout_s) as http:
            response = await http.post(
                f"{self.root}/api/pull", json={"model": model, "stream": False}
            )
            response.raise_for_status()
            status = response.json().get("status")
        if status != "success":
            raise LLMError(f"pull {model}: unexpected status {status!r}")


PROBE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a text file from the project workspace.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Workspace-relative path"}},
            "required": ["path"],
        },
    },
}


async def check_tool_calling(client: LLMClient) -> tuple[bool, str]:
    """Ask the model to use a tool and report whether it produced a well-formed call."""
    messages: list[Message] = [
        {
            "role": "system",
            "content": "You are an assistant with file tools. Use tools when needed.",
        },
        {"role": "user", "content": "What does docs/roadmap.md say? Read it first."},
    ]
    response = await client.chat(messages, tools=[PROBE_TOOL], temperature=0.0)
    if not response.tool_calls:
        return False, f"no tool call returned (content: {response.content[:120]!r})"
    call = response.tool_calls[0]
    if call.name != "read_file" or call.parse_error or "path" not in call.arguments:
        return False, f"malformed tool call: {call}"
    return True, f"ok: read_file({call.arguments['path']!r}) in {response.latency_ms:.0f} ms"
