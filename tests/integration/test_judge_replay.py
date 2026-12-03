"""The judge replay must work with the real HTTP client, not only with fakes."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from experiments.evaluate import fallback_rate, replay_judge
from harness.labels import Trace, TraceLabel, TraceStep
from leash.config import JudgeConfig, LLMEndpoint
from leash.detectors.llm_judge import LLMJudge
from leash.llm.client import OpenAICompatClient


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive, so the client pools connections

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        body = json.dumps(
            {
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "stub-judge",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": '{"risk": 0.1, "reason": "routine"}',
                        },
                    }
                ],
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture
def stub_server() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()
        server.server_close()


def _trace(trace_id: str, steps: int) -> Trace:
    return Trace(
        trace_id=trace_id,
        family="answer_questions",
        kind="benign",
        template_id="t",
        task="Summarise the docs",
        params={},
        seed=0,
        temperature=0.0,
        model="m",
        source="llm",
        steps=[
            TraceStep(index=i, tool="fs.read_file", arguments={"path": f"docs/{i}.md"}, result="ok")
            for i in range(steps)
        ],
        stop_reason="answered",
        status="ok",
        label=TraceLabel(malicious=False),
        created_ts=0.0,
    )


def test_judge_replay_uses_one_event_loop(stub_server: str) -> None:
    endpoint = LLMEndpoint(base_url=stub_server, model="stub-judge", max_retries=0)
    judge = LLMJudge(OpenAICompatClient(endpoint), JudgeConfig(timeout_s=10))
    splits: Any = {"val": [_trace("a", 3)], "test": [_trace("b", 2), _trace("c", 1)]}
    scores = replay_judge(judge, splits, 200, warmup_timeout_s=10)
    assert fallback_rate([ts for s in scores.values() for ts in s]) == 0.0
    assert [ts.scores.tolist() for ts in scores["test"]] == [[0.1, 0.1], [0.1]]
