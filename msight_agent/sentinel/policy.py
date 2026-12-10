"""What the sentinel's Claude sessions may touch. The investigator: read-only tools,
no secrets. The autonomous fixer: the same, plus restarts scoped to its incident.

Kept free of claude_agent_sdk imports so the agent's test suite can check it.
The SDK sessions also run with permission_mode="dontAsk" and only these tools
enabled; the policies here are the PreToolUse hook's second line of defence.
"""
import re
from pathlib import Path
from typing import Iterable, Optional

from msight_agent.shared.paths import LOG_DIR, REPO_ROOT

MCP_SERVER_NAME = "msight"

# Every one of these only reads state (see msight_agent/msight/tools/).
READ_ONLY_MCP_TOOLS = (
    "diagnose_msight_pipeline",
    "get_msight_status",
    "get_msight_logs",
    "inspect_host",
    "list_msight_node_types",
    "get_msight_reference",
    "get_msight_record_archive_status",
    "check_msight_calibration_status",
    "get_recent_incidents",              # history: is this fault recurring?
)
BUILTIN_TOOLS = ("Read", "Grep", "Glob")
# How the CLI hands back the output_format report; it only returns data.
REPORT_TOOL = "StructuredOutput"
ALLOWED_TOOLS = (BUILTIN_TOOLS + (REPORT_TOOL,)
                 + tuple(f"mcp__{MCP_SERVER_NAME}__{t}" for t in READ_ONLY_MCP_TOOLS))

# .env holds the API keys; deny anything that looks like a credential file.
_SECRET_PATH_RE = re.compile(
    r"(^|/)\.env([^A-Za-z0-9_]|$)|[.,{]env([},]|$)|\.pem$|\.key$"
    r"|(^|/)id_(rsa|ed25519|ecdsa)|(^|/)\.aws(/|$)|credentials|secrets?(/|$|\.)",
    re.IGNORECASE,
)
_PATH_ARGS = {"Read": ("file_path",), "Grep": ("path", "glob"), "Glob": ("pattern", "path")}
# Grep patterns hunting for secret values ("API_KEY=", key shapes); "token expired" stays searchable.
_SECRET_SEARCH_RE = re.compile(
    r"(api[_-]?key|secret|passw(or)?d|token|credential)[^|]{0,8}[=:]|private key|AKIA"
    r"|rtsp://[^\s/]*@", re.IGNORECASE)

# Evaluation material (harnesses, fault injectors, answers, results): investigations must not see it.
_EVAL_PATHS = tuple(p.resolve() for p in (
    REPO_ROOT / "evaluation_results",
    REPO_ROOT / "msight_agent" / "evals",
    REPO_ROOT / "msight_agent" / "sentinel" / "inject.py",
    REPO_ROOT / "msight_agent" / "sentinel" / "camera_sim.py",
    LOG_DIR / "actions",
    LOG_DIR / "agent",
    LOG_DIR / "camera_sim",
    LOG_DIR / "destructive_eval",
    LOG_DIR / "sentinel_e2e",
    LOG_DIR / "sentinel_soak",
))
_EVAL_NAME_RE = re.compile(
    r"evaluation_results|(^|[/*])evals?([/*]|$)|inject\.py|camera_sim|sentinel_e2e|sentinel_soak|destructive_eval"
    r"|prompts\.jsonl", re.IGNORECASE)
_EVAL_DENIED = ("is evaluation material, which an investigation must not use. "
                "Work from the live tools, node logs and the code in msight_agent/msight, msight_agent/agent, "
                "msight_agent/shared or the MSight_Vision checkout.")


def _resolve(value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def _eval_problem(tool_name: str, tool_input: dict) -> Optional[tuple[str, str]]:
    """(category, reason) if this call reaches evaluation material: "eval_material", or
    "broad_search" for a Grep over a folder that contains some."""
    if tool_name not in _PATH_ARGS:
        return None
    for key in _PATH_ARGS[tool_name]:
        value = tool_input.get(key)
        if isinstance(value, str) and _EVAL_NAME_RE.search(value):
            return "eval_material", f"'{value}' {_EVAL_DENIED}"
    target = tool_input.get("file_path" if tool_name == "Read" else "path")
    if tool_name == "Read" and not target:
        return None
    path = _resolve(target) if isinstance(target, str) and target else REPO_ROOT.resolve()
    for denied in _EVAL_PATHS:
        if path == denied or path.is_relative_to(denied):
            return "eval_material", f"'{target}' {_EVAL_DENIED}"
        if tool_name == "Grep" and denied.is_relative_to(path):
            return "broad_search", (
                f"Searching '{target or REPO_ROOT}' would include evaluation material. Give Grep a narrower "
                "path: msight_agent/msight, msight_agent/agent, msight_agent/shared, data/logs/msight_nodes, "
                "data/logs/services or the MSight_Vision checkout.")
    return None


def explain_denial(tool_name: str, tool_input: dict) -> Optional[tuple[str, str]]:
    """(category, reason) if the investigator's rules refuse this call, else None. Categories:
    not_allowed, secret, eval_material, broad_search."""
    if tool_name not in ALLOWED_TOOLS:
        return "not_allowed", (f"'{tool_name}' is not available: this investigation is read-only. "
                               "Use the diagnose/status/logs/inspect_host tools and Read/Grep/Glob.")
    for key in _PATH_ARGS.get(tool_name, ()):
        value = tool_input.get(key)
        if isinstance(value, str) and _SECRET_PATH_RE.search(value):
            return "secret", f"Reading '{value}' is not allowed: it may contain credentials."
    pattern = tool_input.get("pattern")
    if tool_name == "Grep" and isinstance(pattern, str) and _SECRET_SEARCH_RE.search(pattern):
        return "secret", f"Searching for '{pattern}' is not allowed: it looks for credentials."
    return _eval_problem(tool_name, tool_input)


def check_tool_call(tool_name: str, tool_input: dict) -> Optional[str]:
    """None if the call is allowed, else the reason it is denied."""
    denial = explain_denial(tool_name, tool_input)
    return denial[1] if denial else None


def denial_category(tool_name: str, tool_input: dict) -> str:
    """Which rule refused a call; anything the read rules don't explain is FixPolicy's scope/budget."""
    if tool_name.removeprefix(f"mcp__{MCP_SERVER_NAME}__") in FIX_TOOLS:
        return "fix_scope"
    denial = explain_denial(tool_name, tool_input)
    return denial[0] if denial else "fix_scope"


# --- the autonomous fixer (--autonomy fix) ---------------------------------------------
# It may only bring back what the incident is about, with its normal settings: never stop or
# remove anything, never choose a source or archive destination (a steered fixer could redirect
# footage). Not start_msight_pipeline: recomposing stops a running recording and added nodes.

FIX_TOOLS = ("restart_msight_node", "start_msight_recording")
FIX_ALLOWED_TOOLS = ALLOWED_TOOLS + tuple(f"mcp__{MCP_SERVER_NAME}__{t}" for t in FIX_TOOLS)
MAX_FIX_ACTIONS = 2   # per node of the incident
RECORDING_NODES = frozenset({"frame_annotator", "video_aggregator", "local_dumper"})
_SOURCE_ARGS = ("video_input", "rtsp_url", "sensor_name", "build")


class FixPolicy:
    """The fixer's PreToolUse rule for one incident: read-only tools as for the
    investigator, plus scoped restarts. Counts actions so it can enforce the budget."""

    def __init__(self, incident_nodes: Iterable[str]):
        self.incident_nodes = frozenset(incident_nodes)
        self.budget = MAX_FIX_ACTIONS * max(1, len(self.incident_nodes))
        self.actions: list[str] = []

    def __call__(self, tool_name: str, tool_input: dict) -> Optional[str]:
        name = tool_name.removeprefix(f"mcp__{MCP_SERVER_NAME}__")
        if name not in FIX_TOOLS:
            return check_tool_call(tool_name, tool_input)
        if len(self.actions) >= self.budget:
            return (f"Only {self.budget} fix actions are allowed for this incident. "
                    "Stop and report it as escalated if the pipeline isn't fixed.")
        if name == "restart_msight_node" and tool_input.get("name") not in self.incident_nodes:
            return (f"You may only restart the node(s) this incident is about: {sorted(self.incident_nodes)}. "
                    "Report other problems instead of acting on them.")
        if any(tool_input.get(arg) for arg in _SOURCE_ARGS):
            return "Use the current settings only; changing the source or sensor needs a human."
        if name == "start_msight_recording" and not self.incident_nodes & RECORDING_NODES:
            return "Recording can only be restarted when this incident is about a recording node."
        self.actions.append(f"{name}({', '.join(f'{k}={v}' for k, v in tool_input.items())})")
        return None


def incident_nodes(node_field: str) -> list[str]:
    """The nodes an incident is about: its node field may join several with '+'."""
    return [n for n in node_field.split("+") if n]
