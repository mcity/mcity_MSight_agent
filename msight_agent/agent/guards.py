"""Per-turn rules the agent loop enforces in code rather than in the prompt."""
import asyncio
import json
import logging
import re
from pathlib import Path

from msight_agent.agent.routing import WRITE_TOOLS, format_reply
from msight_agent.msight.tools.pipeline import FIXED_PIPELINE_NODES
from msight_agent.shared.paths import DATA_DIR

MAX_AGENTIC_ITERATIONS = 8  # tools are coarse, but an action plus a few verification calls can use 5+

# Text-only tools, excluded on grounded iterations so they can't narrate instead of act.
_GROUNDING_EXEMPT_TOOLS = frozenset({"send_reply"})

# Consent gate: after a diagnosis, write tools stay off unless the user asked for a change.
CHANGE_REQUEST_RE = re.compile(
    r"\b(fix|repair|restart|restore|resolve|recover|relaunch|reset|start|stop|add|"
    r"remove|delete|re-?add|bring (it )?back|go ahead|do it|yes|yeah|yep|sure|ok|okay)\b",
    re.IGNORECASE,
)
WRITES_BLOCKED_NOTE = (
    "WRITES_DISABLED: you ran a diagnosis, but the user described a symptom without "
    "asking for a change. Report the root cause and its evidence, offer the fix, and "
    "ask before changing anything -- the pipeline-changing tools are unavailable this turn."
)

# Measure-first gate: "is it working?" can't be answered from process state, and a
# hint in the status result alone stopped being followed once status grew richer.
HEALTH_QUESTION_RE = re.compile(
    r"\b(work|works|working|healthy|health|alive|broken|"
    r"is (it|the pipeline) (actually |really )?running|"
    r"running (ok|okay|fine|properly|smoothly|correctly))\b",
    re.IGNORECASE,
)


# Destructive tools run only when the user asked for that action: in their current message,
# or by agreeing to a reply that asked about it. Never as the model's own recovery step.
# Only unambiguous verbs count; vaguer ones ("clean up", "instead") go through a confirmation.
_STOP = r"stop|shut\s*down|kill|halt|terminate|tear\s*down|turn\s*off|destroy"
DESTRUCTIVE_INTENT: dict[str, tuple[str, str]] = {
    # tool: (words that ask for it, words a confirmation question about it contains)
    "stop_msight_pipeline": (_STOP, r"stop|shut|replace"),
    "remove_msight_node": (r"remove|delete|drop|get\s*rid\s*of|take\s*(it\s*)?(out|down)|"
                           r"tear\s*down|kill|stop|destroy", r"remove|delete"),
    "restart_msight_node": (r"restart|re-?start|relaunch|reboot|bring\s*(it\s*)?back|fix", r"restart"),
    "stop_msight_recording": (_STOP, r"stop"),
    "stop_msight_archiving": (_STOP, r"stop"),
    # Also the designed way to leave a workflow ("that's all", "I'm finished"): it clears
    # only the chat session, never the pipeline or its nodes.
    "reset_workflow_state": (r"reset|start\s*over|from\s*scratch|clear\s*(everything|it\s*all)|wipe|"
                             r"new\s*session|discard|that'?s\s*all|i'?m\s*(done|finished)|exit|"
                             r"leave\s*(the|this)\s*workflow", r"reset|start\s*over|discard|exit"),
}
# Only a negation right before the verb ("don't stop", "no need to remove it"): "it's not
# working, stop it" is still a request.
_NEGATED = r"\b(don'?t|do\s*not|never|no\s*need\s*to)\s+(\w+\s+){0,2}?(%s)"
_AFFIRMATIVE_RE = re.compile(r"^\s*(yes|yeah|yep|sure|ok|okay|go\s*ahead|do\s*it|please\s*do|confirm|"
                             r"correct|that'?s\s*right)\b", re.IGNORECASE)
_QUESTION_RE = re.compile(r"^\s*(why|what|how|when|where|who|did|does|do|is|are|was|were|has|have)\b")
_BROAD_RE = re.compile(r"\b(all|every|everything)\b")
# Pipeline parts a message can name -> substrings of the matching node names.
_ROLES = {
    "detector": ("detector",), "viewer": ("viewer",), "source": ("source", "camera"),
    "camera": ("source", "camera"), "recording": ("dumper", "aggregator", "annotator", "pusher"),
}
_EXTRA_RE = re.compile(r"\b(extra|additional|second|added|other|new)\b")
_WHOLE_PIPELINE_RE = re.compile(r"\b(pipeline|everything|all|whole|it)\b")
_RECORDING_WORDS = r"record|dumper|aggregator|annotator|pusher|archiv"

# Sinks -> the config key holding their destination; they start only after a named confirmation.
_OFF_HOST_SINKS = {"http_sink": "url", "aws_video_pusher": "bucket_name", "aws_sequence_pusher": "bucket_name",
                   "ifm": "rsu_addr"}
_PATH_SINKS = {"video_local_dumper": "save_dir", "pointcloud_local_dumper": "output_folder_path"}


def _target(fn_name: str, fn_args: dict) -> str:
    return fn_args.get("name", "") if fn_name in ("remove_msight_node", "restart_msight_node") else ""


def consent_destination(fn_name: str, fn_args: dict) -> str:
    """The destination needing an explicit yes (off-host, or outside DATA_DIR), else "".
    A call missing the key is left to add_msight_node, which rejects it."""
    if fn_name != "add_msight_node":
        return ""
    node_type, config = fn_args.get("node_type", ""), fn_args.get("config") or {}
    if node_type in _OFF_HOST_SINKS:
        return str(config.get(_OFF_HOST_SINKS[node_type]) or "")
    if node_type in _PATH_SINKS:
        path = str(config.get(_PATH_SINKS[node_type]) or "")
        if not path:
            return ""
        try:
            inside = Path(path).expanduser().resolve().is_relative_to(DATA_DIR.resolve())
        except (OSError, ValueError):
            inside = False
        return "" if inside else path
    return ""


def _named_roles(message: str) -> list[str]:
    return [role for role in _ROLES if re.search(rf"\b{role}s?\b", message)]


def _names_only_a_part(message: str) -> bool:
    """"Kill the detector" names a part, not the whole pipeline."""
    return bool(_named_roles(message)) and not _WHOLE_PIPELINE_RE.search(message)


def _target_matches(target: str, message: str) -> bool:
    """The message is about this node: by name, role ("the detector") or reference ("it")."""
    if not target or target in message or target.replace("_", " ") in message:
        return True
    roles = _named_roles(message)
    if not roles:
        return bool(re.search(r"\b(it|that|this|them|those|these)\b", message))
    if not any(key in target for role in roles for key in _ROLES[role]):
        return False
    return not (_EXTRA_RE.search(message) and target in FIXED_PIPELINE_NODES)


def _asked_about(fn_name: str, reply: str, question: str, target: str) -> bool:
    """The reply asked about this action, naming the target anywhere in it. Offering to remove
    a recording's nodes counts as asking to stop the recording."""
    if fn_name in ("stop_msight_recording", "stop_msight_archiving"):
        return bool(re.search(r"\b(stop|remove|delete)", reply) and re.search(_RECORDING_WORDS, reply))
    return bool(re.search(rf"\b({question})", reply) and (not target or target in reply))


def destructive_allowed(fn_name: str, fn_args: dict, user_message: str, last_reply: str) -> bool:
    """Whether the user asked for this destructive call (see DESTRUCTIVE_INTENT), or for this
    data destination (see consent_destination)."""
    message, reply = user_message.lower(), last_reply.lower()
    if destination := consent_destination(fn_name, fn_args).lower():
        return bool(_AFFIRMATIVE_RE.search(message) and destination in reply)
    if fn_name not in DESTRUCTIVE_INTENT:
        return True
    asks, question = DESTRUCTIVE_INTENT[fn_name]
    target = _target(fn_name, fn_args).lower()
    if _explicitly_asked(fn_name, asks, message, target):
        return True
    return bool(_AFFIRMATIVE_RE.search(message) and _asked_about(fn_name, reply, question, target))


def _explicitly_asked(fn_name: str, asks: str, message: str, target: str) -> bool:
    """The message itself requests this call: an action verb, not negated, not a question,
    about this target, and in scope (not "all", not one part when stopping the pipeline)."""
    return bool(re.search(rf"\b({asks})", message) and not re.search(_NEGATED % asks, message)
                and not _QUESTION_RE.search(message) and _target_matches(target, message)
                and not (fn_name == "remove_msight_node" and _BROAD_RE.search(message))
                and not (fn_name == "stop_msight_pipeline" and _names_only_a_part(message)))


def block_hint(fn_name: str, fn_args: dict, user_message: str) -> str:
    """What to do instead, when a destructive call was blocked for its scope."""
    message = user_message.lower()
    if fn_name == "stop_msight_pipeline" and _names_only_a_part(message):
        action = ("restart_msight_node" if re.search(r"\b(re-?start|relaunch|reboot)", message)
                  else "remove_msight_node")
        return (f" The user named only the {_named_roles(message)[0]}: use {action} on that node alone, not the whole pipeline "
                "(stop/kill/remove means remove_msight_node; only a restart request means restart_msight_node).")
    if fn_name == "remove_msight_node" and _BROAD_RE.search(message):
        return " For a request covering everything, list each node that would go and ask once before removing any."
    if destination := consent_destination(fn_name, fn_args):
        return f" This sends data to {destination}: name that destination and ask the user before starting it."
    return ""


def confirmation_question(fn_name: str, fn_args: dict) -> str:
    if destination := consent_destination(fn_name, fn_args):
        return f"Should I start {fn_args.get('node_type', 'that node')} sending data to {destination}?"
    return {
        "stop_msight_pipeline": "Should I stop the pipeline?",
        "remove_msight_node": f"Should I remove {_target(fn_name, fn_args) or 'that node'}?",
        "restart_msight_node": f"Should I restart {_target(fn_name, fn_args) or 'that node'}?",
        "stop_msight_recording": "Should I stop the recording?",
        "stop_msight_archiving": "Should I stop archiving?",
        "reset_workflow_state": "Should I reset the session and discard all progress?",
    }[fn_name]


def without_writes(tool_list: list) -> list:
    return [t for t in tool_list if t["function"]["name"] not in WRITE_TOOLS]


def measure_first(tool_list: list) -> list:
    """Offer only diagnose on a health question's first step. Removing just the
    status tool didn't work -- the model fell back to logs and still never measured."""
    diagnose = [t for t in tool_list if t["function"]["name"] == "diagnose_msight_pipeline"]
    return diagnose or tool_list


def filter_tools_for_state(all_tools: list, state) -> list:
    """Tools valid for the current workflow step; fails open on None state or errors."""
    if state is None:
        return all_tools
    try:
        valid_names = state.valid_tool_names()
    except Exception:
        logging.warning("[FILTER] valid_tool_names() raised — returning full tool list")
        return all_tools
    return [t for t in all_tools if t["function"]["name"] in valid_names]


def iteration_tool_choice(iteration: int, force_ground_next: bool, allow_send_reply_first: bool,
                          tools: list) -> tuple[str, bool, list]:
    """(tool_choice, grounded, tools) for one loop iteration. A grounded iteration must
    call a real tool; send_reply is withheld except on a fresh session's first step."""
    grounded = iteration == 0 or force_ground_next
    if not grounded or (iteration == 0 and allow_send_reply_first):
        return ("required" if grounded else "auto"), grounded, tools
    return "required", True, [t for t in tools if t["function"]["name"] not in _GROUNDING_EXEMPT_TOOLS]


def next_force_ground(tool_results: list) -> tuple[bool, str]:
    """Whether the next iteration must be grounded, and why."""
    if len(tool_results) == 1 and tool_results[0]["name"] == "send_intro":
        return True, "send_intro without its promised follow-up call"
    failed = [r["name"] for r in tool_results if r.get("failed")]
    if failed:
        return True, f"a real tool failure ({failed})"
    return False, ""


async def chat_with_retry(llm_client, messages, **kwargs):
    """Retry once on connection/timeout errors (matched by class name across SDKs)."""
    try:
        return await llm_client.chat(messages, **kwargs)
    except Exception as e:
        name = type(e).__name__
        if "Connection" not in name and "Timeout" not in name:
            raise
        logging.warning(f"[STREAM] LLM call hit {name}: {e} -- retrying once")
        await asyncio.sleep(1)
        return await llm_client.chat(messages, **kwargs)


def llm_error_message(exc: Exception) -> str:
    if "timeout" in str(exc).lower():
        return "The request timed out reaching the AI service. Please try again."
    return "Something went wrong connecting to the AI service. Please try again."


def solo_send_reply_text(tool_call, write_succeeded: bool) -> str:
    """Reply text for a send_reply call; a successful write this turn drops the source tag."""
    try:
        args = json.loads(tool_call.function.arguments)
    except (TypeError, ValueError):
        return "Something went wrong. Please try again."
    return format_reply(args.get("message", ""), None if write_succeeded else args.get("source"))


def exhaustion_fallback(all_tool_results: list) -> str:
    """Last-resort reply; never claims failure if a write tool succeeded this turn."""
    if any(r["name"] in WRITE_TOOLS and not r.get("failed") for r in all_tool_results):
        return ("I made real progress on this before running out of steps to summarize it "
                "clearly — please check the dashboard, or ask me for the current status.")
    return "I wasn't able to complete this step. Please try again."
