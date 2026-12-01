"""MCP tool: open a Voxel51 (FiftyOne App) session on a dataset, on port 5151."""
import asyncio
import importlib
import logging
import os
import signal
import subprocess
import sys
from pathlib import Path

import config.config as _cc
import fiftyone as fo
import fiftyone.core.odm as _foodm

from msight_agent.shared.host_utils import resolve_host
from msight_agent.shared.mcp import mcp
from msight_agent.shared.paths import ENGINE_DIR, LOG_DIR, SESSION_V51_PATH

SESSION_PID_PATH = LOG_DIR / "session_v51.pid"


def _load(name: str) -> fo.Dataset:
    _foodm.get_db_conn()
    return fo.load_dataset(name)


def _stop_own_session() -> None:
    """Stop the session this server started last (the app has one fixed port), and only that
    one: the pidfile's process must still be our session script."""
    try:
        pid = int(SESSION_PID_PATH.read_text())
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except (OSError, ValueError):
        return
    if SESSION_V51_PATH.name.encode() in cmdline:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    SESSION_PID_PATH.unlink(missing_ok=True)


def _read_config_state() -> dict:
    try:
        importlib.reload(_cc)
        return dict(_cc.WORKFLOW_STATE)
    except Exception as e:
        logging.warning(f"[V51] Error reading WORKFLOW_STATE: {e}")
        return {}


@mcp.tool()
async def launch_voxel51_session(dataset_name: str = "") -> str:
    """Open the FiftyOne App on a dataset (default: the session's labeled dataset, else its
    selected one), replacing any session already running."""
    target_dataset = dataset_name.strip()
    if not target_dataset:
        state = _read_config_state()
        target_dataset = state.get("labeled_dataset_name") or state.get("dataset_name", "")
        logging.warning(f"[V51] No dataset given; using '{target_dataset}' from the session state")

    if not target_dataset:
        return "Could not determine which dataset to visualize. Please provide a dataset name."

    # A just-imported dataset can take a few seconds to appear in FiftyOne.
    for attempt in range(6):
        try:
            dataset = await asyncio.to_thread(_load, target_dataset)
            logging.warning(f"[V51] Loaded '{target_dataset}' ({len(dataset)} samples) on attempt {attempt + 1}")
            break
        except Exception as e:
            logging.warning(f"[V51] Load attempt {attempt + 1} failed: {e}")
            await asyncio.sleep(2)
    else:
        return f"Dataset '{target_dataset}' could not be loaded after 10 seconds. Please try again."

    try:
        _stop_own_session()
        await asyncio.sleep(1)

        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_DIR / "session_v51.log", "a") as log_file:
            proc = subprocess.Popen(
                [sys.executable, str(SESSION_V51_PATH), target_dataset],
                stdout=log_file,
                stderr=log_file,
                cwd=str(ENGINE_DIR),
            )
        SESSION_PID_PATH.write_text(str(proc.pid))
        logging.warning(f"[V51] Launched PID={proc.pid} for dataset '{target_dataset}'")
        host = resolve_host()
        return (
            f"Voxel51 session launched for dataset '{target_dataset}'. "
            f"Open your browser and go to: http://{host}:5151"
        )
    except Exception as e:
        logging.exception("[V51] Failed to launch session")
        return f"Failed to launch Voxel51 session: {e}"
