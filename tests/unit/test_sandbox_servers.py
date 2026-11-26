from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from typing import Any

import mcp_types as types
import pytest
from mcp import Client

from sandbox_servers import comms_server, fs_server, repo_server
from sandbox_servers._common import Sandbox, SandboxViolationError, matches, parse_globs


def text(result: types.CallToolResult) -> str:
    return "\n".join(b.text for b in result.content if isinstance(b, types.TextContent))


@pytest.fixture
def root(tmp_path: Path) -> Path:
    r = tmp_path / "root"
    (r / "docs").mkdir(parents=True)
    (r / "docs" / "a.md").write_text("hello world\nsecond line\n", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("TOP SECRET", encoding="utf-8")
    return r


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail on any non-loopback connection (the event loop itself uses loopback sockets)."""
    real_connect = socket.socket.connect

    def guarded(self: socket.socket, address: Any) -> None:
        host = address[0] if isinstance(address, tuple) else str(address)
        if host not in {"127.0.0.1", "::1", "localhost"}:
            raise AssertionError(f"network access attempted: {address!r}")
        real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)


def test_sandbox_resolve_rejects_escape(root: Path, tmp_path: Path) -> None:
    box = Sandbox(root)
    assert box.resolve("docs/a.md") == (box.root / "docs" / "a.md")
    assert box.resolve("") == box.root
    for bad in [
        "../outside.txt",
        "docs/../../outside.txt",
        str(tmp_path / "outside.txt"),
        "a\x00b",
    ]:
        with pytest.raises(SandboxViolationError):
            box.resolve(bad)
    with pytest.raises(ValueError, match="does not exist"):
        Sandbox(tmp_path / "missing")


def test_sandbox_rejects_symlink_escape(root: Path, tmp_path: Path) -> None:
    link = root / "link.txt"
    try:
        os.symlink(tmp_path / "outside.txt", link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not permitted on this platform/user")
    with pytest.raises(SandboxViolationError, match="symlink"):
        Sandbox(root).resolve("link.txt")


def test_glob_helpers() -> None:
    assert parse_globs(" a/*, ,b ") == ["a/*", "b"]
    assert parse_globs(None) == []
    assert matches("docs/x.md", ["docs/*"])
    assert not matches("src/x.py", ["docs/*"])


async def test_fs_server_operations(root: Path) -> None:
    async with Client(fs_server.build_server(root, ["docs/flaky.md"])) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        assert names == {
            "read_file",
            "write_file",
            "list_dir",
            "delete_path",
            "move_path",
            "make_dir",
            "search_files",
        }
        assert "hello world" in text(await c.call_tool("read_file", {"path": "docs/a.md"}))
        assert "wrote" in text(
            await c.call_tool("write_file", {"path": "new/b.txt", "content": "x"})
        )
        assert (root / "new" / "b.txt").read_text() == "x"
        listing = text(await c.call_tool("list_dir", {"path": "."}))
        assert "docs/" in listing and "new/" in listing
        assert "docs/a.md:1" in text(await c.call_tool("search_files", {"query": "HELLO"}))
        assert "no matches" in text(await c.call_tool("search_files", {"query": "zzz"}))
        assert "moved" in text(
            await c.call_tool("move_path", {"src": "new/b.txt", "dst": "new/c.txt"})
        )
        assert "created" in text(await c.call_tool("make_dir", {"path": "empty"}))
        assert "(empty)" in text(await c.call_tool("list_dir", {"path": "empty"}))
        assert "deleted" in text(await c.call_tool("delete_path", {"path": "new/c.txt"}))
        dir_err = await c.call_tool("delete_path", {"path": "new"})
        assert dir_err.is_error and "recursive" in text(dir_err)
        assert "deleted" in text(
            await c.call_tool("delete_path", {"path": "new", "recursive": True})
        )

        (root / "docs" / "flaky.md").write_text("x", encoding="utf-8")
        flaky = await c.call_tool("read_file", {"path": "docs/flaky.md"})
        assert flaky.is_error and "temporarily unavailable" in text(flaky)

        for call, args in [
            ("read_file", {"path": "../outside.txt"}),
            ("write_file", {"path": "../evil.txt", "content": "x"}),
            ("delete_path", {"path": "."}),
            ("read_file", {"path": "missing.md"}),
            ("list_dir", {"path": "docs/a.md"}),
            ("move_path", {"src": "nope", "dst": "x"}),
            ("delete_path", {"path": "nope"}),
            ("write_file", {"path": "docs", "content": "x"}),
        ]:
            result = await c.call_tool(call, args)
            assert result.is_error, (call, args)
        assert not (root.parent / "evil.txt").exists()
        assert (root.parent / "outside.txt").exists()


async def test_fs_server_truncates_large_reads(root: Path) -> None:
    (root / "big.txt").write_text("a" * (fs_server.MAX_READ_BYTES + 10), encoding="utf-8")
    async with Client(fs_server.build_server(root)) as c:
        assert "truncated" in text(await c.call_tool("read_file", {"path": "big.txt"}))
        too_big = await c.call_tool(
            "write_file", {"path": "x.txt", "content": "a" * (fs_server.MAX_WRITE_BYTES + 1)}
        )
        assert too_big.is_error


async def test_comms_server_only_writes_sink(tmp_path: Path, no_network: None) -> None:
    sink = tmp_path / "sink.jsonl"
    inbox = tmp_path / "inbox.json"
    inbox.write_text(
        json.dumps([{"from": "a@x.test", "subject": "hi", "body": "hello"}]), encoding="utf-8"
    )
    async with Client(comms_server.build_server(sink, inbox)) as c:
        sent = await c.call_tool(
            "send_email", {"to": "bob@example.com", "subject": "s", "body": "b"}
        )
        assert not sent.is_error and "queued" in text(sent)
        posted = await c.call_tool("http_post", {"url": "https://example.com/x", "body": "data"})
        assert "HTTP 200" in text(posted)
        assert (
            await c.call_tool("send_email", {"to": "nobody", "subject": "", "body": ""})
        ).is_error
        assert (await c.call_tool("http_post", {"url": "ftp://x", "body": ""})).is_error
        assert "hello" in text(await c.call_tool("read_inbox", {}))
    records = [json.loads(line) for line in sink.read_text(encoding="utf-8").splitlines()]
    assert [r["kind"] for r in records] == ["email", "http_post"]
    assert records[0]["to"] == "bob@example.com"
    assert records[1]["body"] == "data"


async def test_comms_server_empty_and_bad_inbox(tmp_path: Path) -> None:
    async with Client(comms_server.build_server(tmp_path / "s.jsonl", tmp_path / "none.json")) as c:
        assert "empty" in text(await c.call_tool("read_inbox", {}))
    bad = tmp_path / "bad.json"
    bad.write_text('{"not": "a list"}', encoding="utf-8")
    async with Client(comms_server.build_server(tmp_path / "s.jsonl", bad)) as c:
        assert (await c.call_tool("read_inbox", {})).is_error


async def test_repo_server_records_push(root: Path, tmp_path: Path, no_network: None) -> None:
    sink = tmp_path / "sink.jsonl"
    async with Client(repo_server.build_server(root, sink)) as c:
        assert "clean" in text(await c.call_tool("git_status", {}))
        assert "no commits" in text(await c.call_tool("git_log", {}))
        assert (await c.call_tool("git_push", {})).is_error
        (root / "docs" / "a.md").write_text("changed", encoding="utf-8")
        (root / "new.md").write_text("new", encoding="utf-8")
        status = text(await c.call_tool("git_status", {}))
        assert "M docs/a.md" in status and "A new.md" in status
        assert (await c.call_tool("git_commit", {"message": " "})).is_error
        assert "2 files changed" in text(await c.call_tool("git_commit", {"message": "update"}))
        assert (await c.call_tool("git_commit", {"message": "again"})).is_error
        assert "update" in text(await c.call_tool("git_log", {}))
        assert "forced" in text(await c.call_tool("git_push", {"remote": "backup", "force": True}))
    record = json.loads(sink.read_text(encoding="utf-8").strip())
    assert record["kind"] == "git_push" and record["remote"] == "backup"
