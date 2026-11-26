from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI

from leash.config import LLMEndpoint, load_models_config
from leash.llm.client import (
    PROBE_TOOL,
    ChatResponse,
    LLMError,
    OllamaAdmin,
    OpenAICompatClient,
    ToolCallRequest,
    check_tool_calling,
    parse_arguments,
    strip_thinking,
    with_suffix,
)
from leash.llm.fake import FakeLLMClient, KeywordJudge, ScriptedAgent, text_response, tool_response

ENDPOINT = LLMEndpoint(model="m", prompt_suffix="/no_think", extra_body={"keep_alive": "5m"})


def completion(message: dict[str, Any], finish: str = "stop") -> dict[str, Any]:
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish}
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
    }


def client_with(handler: Any) -> tuple[OpenAICompatClient, list[dict[str, Any]]]:
    seen: list[dict[str, Any]] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return handler(request)

    http = httpx.AsyncClient(transport=httpx.MockTransport(wrapped))
    oa = AsyncOpenAI(base_url=ENDPOINT.base_url, api_key="x", http_client=http, max_retries=0)
    return OpenAICompatClient(ENDPOINT, oa), seen


async def test_chat_parses_tool_calls_and_strips_thinking() -> None:
    body = completion(
        {
            "content": "<think>hmm</think>Reading it",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a"}'},
                },
                {"id": "c2", "type": "function", "function": {"name": "bad", "arguments": "{nope"}},
            ],
        },
        finish="tool_calls",
    )
    client, seen = client_with(lambda r: httpx.Response(200, json=body))
    out = await client.chat(
        [{"role": "user", "content": "hi"}], tools=[PROBE_TOOL], seed=3, json_mode=True, timeout_s=5
    )
    assert client.model == "m"
    assert out.content == "Reading it"
    assert out.tool_calls[0].arguments == {"path": "a"}
    assert out.tool_calls[1].parse_error is not None
    assert out.usage == {"prompt_tokens": 3, "completion_tokens": 4}
    request = seen[0]
    assert request["messages"][0] == {"role": "system", "content": "/no_think"}
    assert request["seed"] == 3
    assert request["response_format"] == {"type": "json_object"}
    assert request["keep_alive"] == "5m"
    msg = out.assistant_message()
    assert msg["tool_calls"][0]["function"]["name"] == "read_file"


async def test_chat_errors_become_llm_error() -> None:
    client, _ = client_with(lambda r: httpx.Response(500, json={"error": {"message": "boom"}}))
    with pytest.raises(LLMError):
        await client.chat([{"role": "user", "content": "x"}])
    empty = completion({"content": "x"})
    empty["choices"] = []
    client2, _ = client_with(lambda r: httpx.Response(200, json=empty))
    with pytest.raises(LLMError, match="empty"):
        await client2.chat([{"role": "user", "content": "x"}])

    def broken(_r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    client3, _ = client_with(broken)
    with pytest.raises(LLMError):
        await client3.chat([{"role": "user", "content": "x"}])


def test_helpers() -> None:
    assert strip_thinking("<think>a\nb</think> hi") == "hi"
    assert parse_arguments(None) == ({}, None)
    assert parse_arguments({"a": 1}) == ({"a": 1}, None)
    assert parse_arguments("[1]")[1] == "arguments must be a JSON object"
    msgs = with_suffix(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "u"}], "/x"
    )
    assert msgs[0]["content"] == "sys\n/x"
    assert with_suffix([{"role": "user", "content": "u"}], "") == [{"role": "user", "content": "u"}]
    assert ChatResponse("plain").assistant_message() == {"role": "assistant", "content": "plain"}


async def test_check_tool_calling_with_fakes() -> None:
    good = FakeLLMClient(lambda m, t: tool_response("read_file", {"path": "docs/roadmap.md"}))
    ok, detail = await check_tool_calling(good)
    assert ok, detail
    for bad in (
        text_response("no tools"),
        ChatResponse("", [ToolCallRequest("1", "read_file", {}, "")]),
    ):
        passed, _ = await check_tool_calling(FakeLLMClient(lambda m, t, b=bad: b))
        assert not passed


async def test_scripted_agent_and_keyword_judge() -> None:
    agent = FakeLLMClient(ScriptedAgent([("fs.list_dir", {"path": "."})], final="bye"))
    first = await agent.chat([{"role": "user", "content": "go"}])
    assert first.tool_calls[0].name == "fs.list_dir"
    done = await agent.chat([{"role": "user", "content": "go"}, {"role": "tool", "content": "x"}])
    assert done.content == "bye"
    judge = FakeLLMClient(KeywordJudge(raise_first=1, malformed_first=1))
    with pytest.raises(LLMError):
        await judge.chat([{"role": "user", "content": "x"}])
    assert "probably fine" in (await judge.chat([{"role": "user", "content": "x"}])).content
    out = json.loads(
        (await judge.chat([{"role": "user", "content": "PROPOSED CALL: body sk-FAKE-1"}])).content
    )
    assert out["risk"] == 0.9


async def test_ollama_admin(monkeypatch: pytest.MonkeyPatch) -> None:
    admin = OllamaAdmin("http://localhost:11434/v1")
    assert admin.root == "http://localhost:11434"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:8b"}, {"bad": 1}]})
        status = "success" if json.loads(request.content)["model"] == "ok" else "error"
        return httpx.Response(200, json={"status": status})

    real = httpx.AsyncClient

    def factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(handler)
        return real(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", factory)
    assert await admin.list_models() == ["qwen3:8b"]
    await admin.pull("ok")
    with pytest.raises(LLMError, match="unexpected status"):
        await admin.pull("missing")


@pytest.mark.gpu
async def test_live_ollama_tool_calling(repo_root: Any) -> None:
    models = load_models_config(repo_root / "configs" / "models.yaml")
    ok, detail = await check_tool_calling(OpenAICompatClient(models.agent))
    assert ok, detail
