"""The MCP server's action log records each tool call, with credentials masked."""
import asyncio
import json

import pytest
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError

from msight_agent.shared import action_log


def _server():
    server = FastMCP("test")

    @server.tool()
    def start(rtsp_url: str) -> str:
        return json.dumps({"status": "ok"})

    @server.tool()
    def broken() -> str:
        raise RuntimeError("boom")

    action_log.install(server)
    return server


async def _calls(server):
    async with Client(server) as client:
        await client.call_tool("start", {"rtsp_url": "rtsp://admin:hunter2@10.0.0.5/stream"})
        with pytest.raises(ToolError):
            await client.call_tool("broken", {})


def test_every_call_is_logged_with_credentials_masked(tmp_path, monkeypatch):
    log = tmp_path / "actions.jsonl"
    monkeypatch.setattr(action_log, "ACTION_LOG_PATH", log)
    asyncio.run(_calls(_server()))

    ok, failed = [json.loads(line) for line in log.read_text().splitlines()]
    assert ok["tool"] == "start" and ok["status"] == "ok"
    assert ok["arguments"]["rtsp_url"] == "rtsp://***@10.0.0.5/stream"
    assert "hunter2" not in log.read_text()
    assert failed["tool"] == "broken" and failed["status"] == "raised" and "boom" in failed["error"]
