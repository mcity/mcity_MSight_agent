"""Append-only log of every tool call the MCP server runs, with the caller, masked arguments
and outcome. Written by the server, where neither agent can read or change it."""
import json
import logging
import re
import time
from datetime import datetime
from typing import Any

from msight_agent.shared.paths import LOG_DIR

ACTION_LOG_PATH = LOG_DIR / "actions" / "actions.jsonl"
_URL_CREDENTIALS_RE = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s@:]+(?::[^/\s@]*)?@")
_RESULT_EXCERPT_CHARS = 300


def mask_credentials(value: Any) -> Any:
    """`value` with `scheme://user:pass@` reduced to `scheme://***@`, recursively."""
    if isinstance(value, str):
        return _URL_CREDENTIALS_RE.sub(r"\1***@", value)
    if isinstance(value, dict):
        return {k: mask_credentials(v) for k, v in value.items()}
    if isinstance(value, list):
        return [mask_credentials(v) for v in value]
    return value


def _client_name(server) -> str:
    """The caller's X-MSight-Client header, else the MCP client's self-reported name."""
    try:
        context = server._mcp_server.request_context
    except LookupError:  # outside a request
        return ""
    request = getattr(context, "request", None)
    if request is not None and (named := request.headers.get("x-msight-client")):
        return named
    try:
        info = context.session.client_params.clientInfo
        return f"{info.name}/{info.version}"
    except AttributeError:
        return ""


def _result_text(result) -> str:
    return " ".join(getattr(part, "text", "") for part in result or [])[:_RESULT_EXCERPT_CHARS]


def write_action(record: dict) -> None:
    try:
        ACTION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(ACTION_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")
    except OSError as e:
        logging.warning(f"[ACTIONS] Could not write {ACTION_LOG_PATH}: {e}")


def install(server) -> None:
    """Wrap `server`'s tool dispatch so every call is recorded after it runs (or fails)."""
    manager = server._tool_manager
    call_tool = manager.call_tool

    async def recorded_call_tool(key: str, arguments: dict):
        started, error, result = time.monotonic(), "", None
        try:
            result = await call_tool(key, arguments)
            return result
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            raise
        finally:
            text = _result_text(result)
            write_action({
                "ts": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                "client": _client_name(server),
                "tool": key,
                "arguments": mask_credentials(arguments),
                "duration_ms": round((time.monotonic() - started) * 1000, 1),
                "status": "raised" if error else ("error" if '"status": "error"' in text else "ok"),
                "error": error,
                "result": mask_credentials(text),
            })

    manager.call_tool = recorded_call_tool
