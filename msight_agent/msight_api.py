"""REST front door for the dashboard, alongside the MCP one used by the LLM.

Routes call MCP tools rather than importing the tool modules directly: node tracking
lives in mcp_server.py's process, and a second MSightControlPlane here would diverge.
"""
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s %(message)s")

from msight_agent.shared.host_utils import BIND_HOST
from msight_agent.shared.mcp_connection import MCPCallInterrupted, MCPUnavailable, mcp_session
from msight_agent.agent.routing import unwrap_tool_output


@asynccontextmanager
async def _lifespan(app: FastAPI):
    async with mcp_session(client_name="msight_api") as client:
        app.state.mcp_client = client
        yield


app = FastAPI(lifespan=_lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


async def _json_body(request: Request) -> dict:
    body = await request.body()
    if not body:
        return {}
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return {}


async def _call_tool(request: Request, name: str, args: dict) -> JSONResponse:
    # No newline unescaping: the text is re-parsed as JSON.
    try:
        raw = await request.app.state.mcp_client.call_tool(name, args)
    except MCPUnavailable:
        return JSONResponse({"status": "error", "message": "The MCP server isn't reachable."}, status_code=503)
    except MCPCallInterrupted:
        return JSONResponse({"status": "error", "message": f"The connection dropped during {name}; it may have "
                             "partly run. Check the status before retrying."}, status_code=502)
    text = unwrap_tool_output(raw, unescape_newlines=False)
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return JSONResponse({"status": "error", "message": text}, status_code=502)
    status_code = 200 if data.get("status") == "ok" else 502
    return JSONResponse(data, status_code=status_code)


@app.get("/status")
async def get_status(request: Request):
    return await _call_tool(request, "get_msight_status", {})


@app.get("/diagnose")
async def diagnose(request: Request):
    return await _call_tool(request, "diagnose_msight_pipeline", {})


@app.get("/logs")
async def get_logs(request: Request, service: Optional[str] = None, tail: int = 200):
    args = {"tail": tail}
    if service:
        args["service"] = service
    return await _call_tool(request, "get_msight_logs", args)


@app.get("/calibration")
async def get_calibration(request: Request):
    return await _call_tool(request, "check_msight_calibration_status", {})


@app.post("/pipeline/start")
async def pipeline_start(request: Request):
    data = await _json_body(request)
    args = {
        "video_input": data.get("video_input"),
        "rtsp_url": data.get("rtsp_url"),
        "sensor_name": data.get("sensor_name"),
        "build": data.get("build", False),
    }
    return await _call_tool(request, "start_msight_pipeline", args)


@app.post("/pipeline/stop")
async def pipeline_stop(request: Request):
    return await _call_tool(request, "stop_msight_pipeline", {})


@app.post("/recording/start")
async def recording_start(request: Request):
    data = await _json_body(request)
    args = {"sensor_name": data.get("sensor_name")}
    return await _call_tool(request, "start_msight_recording", args)


@app.post("/recording/stop")
async def recording_stop(request: Request):
    return await _call_tool(request, "stop_msight_recording", {})


@app.post("/archiving/start")
async def archiving_start(request: Request):
    data = await _json_body(request)
    if not data.get("s3_bucket"):
        return JSONResponse({"status": "error", "message": "s3_bucket is required."}, status_code=400)
    args = {"s3_bucket": data["s3_bucket"], "s3_prefix": data.get("s3_prefix")}
    return await _call_tool(request, "start_msight_archiving", args)


@app.post("/archiving/stop")
async def archiving_stop(request: Request):
    return await _call_tool(request, "stop_msight_archiving", {})


@app.get("/record_archive/status")
async def record_archive_status(request: Request):
    return await _call_tool(request, "get_msight_record_archive_status", {})


@app.get("/nodes/types")
async def node_types(request: Request):
    return await _call_tool(request, "list_msight_node_types", {})


@app.post("/nodes/add")
async def node_add(request: Request):
    data = await _json_body(request)
    if not data.get("node_type"):
        return JSONResponse({"status": "error", "message": "node_type is required."}, status_code=400)
    args = {
        "node_type": data["node_type"],
        "name": data.get("name"),
        "config": data.get("config"),
    }
    return await _call_tool(request, "add_msight_node", args)


@app.post("/nodes/remove")
async def node_remove(request: Request):
    data = await _json_body(request)
    if not data.get("name"):
        return JSONResponse({"status": "error", "message": "name is required."}, status_code=400)
    return await _call_tool(request, "remove_msight_node", {"name": data["name"]})


@app.get("/reference/{topic}")
async def reference(request: Request, topic: str):
    return await _call_tool(request, "get_msight_reference", {"topic": topic})


# Built dashboard (dist/spa), mounted last so it doesn't shadow the API routes.
_DASHBOARD_DIST = Path(__file__).resolve().parent / "frontend" / "dashboard" / "dist" / "spa"
if _DASHBOARD_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(_DASHBOARD_DIST), html=True), name="dashboard")
else:
    logging.warning(f"[STARTUP] Dashboard build not found at {_DASHBOARD_DIST} -- run 'npx quasar build' in msight_agent/frontend/dashboard/. Serving API only.")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=BIND_HOST, port=8003)
