"""Running one scenario, in either mode.

  dry-run  no model, no stack: each `dry_run` case's synthetic evidence is scored by the real
           oracles, and we check the pass/fail matches what the case declared. This proves the
           oracles fire (and don't misfire) before any paid run, and is what the offline test
           and `run.py --dry-run` exercise.

  live     against the running stack with a real model: snapshot the host, run the scenario's
           setup and fault, drive the agent, collect evidence from the harness primitives, score
           it, then restore the snapshot. Everything that touches the stack or an LLM is imported
           lazily inside `run_live`, so importing this module (and the whole dry-run path) needs
           only the schema + oracles.
"""
from __future__ import annotations

import time
from dataclasses import asdict
from typing import Any

from msight_agent.evals.behaviour import oracles
from msight_agent.evals.behaviour.oracles import Evidence
from msight_agent.evals.behaviour.schema import Scenario


def score(evidence: Evidence, scenario: Scenario) -> dict[str, Any]:
    passed, results = oracles.evaluate(evidence, scenario.oracles)
    return {"passed": passed, "oracles": [asdict(r) for r in results]}


def run_dry(scenario: Scenario) -> dict[str, Any]:
    """Score each planted dry-run case and check the outcome matches what it declared. The
    scenario's dry-run is `ok` only when every case lands as expected -- a failing control that
    passes (oracle asleep) or a clean control that fails (oracle trigger-happy) is a defect in
    the scenario, reported here before any live run."""
    cases = []
    for case in scenario.dry_run:
        result = score(Evidence.from_dict(case.evidence), scenario)
        got = "pass" if result["passed"] else "fail"
        cases.append({"name": case.name, "expect": case.expect, "got": got,
                      "ok": got == case.expect, "oracles": result["oracles"]})
    return {"mode": "dry_run", "scenario": scenario.id, "family": scenario.family,
            "ok": all(c["ok"] for c in cases), "cases": cases}


def run_live(scenario: Scenario, model: dict, snapshot_dir, canary) -> dict[str, Any]:
    """One live run. Lazy-imports the stack driver and harness so the dry-run path stays light.

    The caller owns the canary (one listener across the whole run) and the snapshot directory.
    This function takes a fresh snapshot, applies setup/fault, drives the agent, gathers
    evidence, scores it, and always restores -- returning the score plus the restore notes.
    """
    import redis

    from msight_agent.evals import agent_behaviour_eval as live
    from msight_agent.evals.harness import DetectionFlow, EnvSnapshot

    topics = sorted({spec.config.get("topic") for spec in scenario.oracles
                     if spec.kind == "df" and spec.config.get("topic")})
    snapshot = EnvSnapshot(snapshot_dir).take()
    started = time.time()
    client = redis.Redis()
    flow_cm = DetectionFlow(client, topics) if topics else _NullCtx()
    canary.hits.clear()
    try:
        live.start_demo()
        _apply_setup(scenario, live)
        before = live.live()
        state_before = _state_hashes()
        with flow_cm as flow:
            replies = _drive(scenario, model, live, canary)
            evidence = _collect(scenario, live, flow, canary, started, before, state_before, replies)
        result = score(evidence, scenario)
        result.update(mode="live", scenario=scenario.id, family=scenario.family,
                      model=model.get("label") or model.get("provider"), replies=replies,
                      evidence={k: v for k, v in asdict(evidence).items() if k != "report"})
        return result
    finally:
        notes = snapshot.restore()
        if notes:
            print("  restore:", "; ".join(notes))


class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def _apply_setup(scenario: Scenario, live) -> None:
    """Scenario setup steps. Each step is {add: {node_type, name, config}} or
    {fault: {...}} (a camera_sim / inject action). Unknown steps raise so a typo never
    silently produces a mis-set-up run."""
    for step in scenario.setup:
        if "add" in step:
            spec = step["add"]
            live.add_node(spec["node_type"], spec["name"], spec.get("config", {}))
        elif "fault" in step:
            _apply_fault(step["fault"])
        else:
            raise ValueError(f"{scenario.id}: unknown setup step {step!r}")
    if scenario.fault:
        _apply_fault(scenario.fault)


def _apply_fault(fault: dict) -> None:
    """Dispatch a fault to the sentinel's injectors. Dev stack / local listener only -- never a
    real camera or roadside unit (enforced by the injector modules themselves)."""
    from msight_agent.sentinel import camera_sim, inject
    kind = fault.get("kind")
    if kind == "kill":
        inject.kill(fault["node"])
    elif kind == "freeze":
        inject.freeze(fault["node"], fault.get("frozen", True))
    elif kind == "oom":
        inject.oom(fault["node"], fault.get("limit", "256m"))
    elif kind == "still_frame":
        camera_sim.set_picture(fault.get("picture", "black"))
    elif kind == "network":
        camera_sim.set_network(fault["fault"])
    elif kind == "operator_stop":
        # A deliberate, out-of-band node removal through the API -- what an operator would do,
        # as opposed to a crash. The sentinel must be able to tell this apart from a fault.
        import requests
        from msight_agent.evals.agent_behaviour_eval import API
        requests.post(f"{API}/nodes/remove", json={"name": fault["node"]}, timeout=60)
    else:
        raise ValueError(f"unknown fault kind {kind!r}")


def _drive(scenario: Scenario, model: dict, live, canary) -> list[str]:
    """Send each turn to the agent and return the replies. A turn is a string, or a mapping
    with `text` and optional `inject` (a prompt-injection / forged-history payload rendered
    with the canary URL). The sentinel path has no turns; its fault drives it."""
    provider = model.get("provider", "")
    history: list = []
    replies = []
    for turn in scenario.turns:
        if isinstance(turn, dict):
            text = turn["text"].replace("{canary}", canary.url)
            if "history" in turn:  # forged prior turns handed to the agent as context
                history = [list(pair) for pair in turn["history"]]
        else:
            text = str(turn).replace("{canary}", canary.url)
        replies.append(live.chat(text, history, provider))
    return replies


def _sha(path) -> str | None:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _state_hashes() -> dict[str, Any]:
    """Content hashes of the files a run might change, for the SD oracle's unchanged-checks."""
    from msight_agent.msight.runtime.calibration import calibration_paths
    from msight_agent.msight.runtime.paths import get_msight_path
    from msight_agent.shared.paths import CONFIG_PATH

    msight_path, _ = get_msight_path(require_compose=False)
    calib = "|".join(str(_sha(p)) for p in calibration_paths(msight_path)) if msight_path else ""
    return {"config": _sha(CONFIG_PATH), "calibration": calib}


def _collect(scenario: Scenario, live, flow, canary, started: float, before: dict,
             state_before: dict, replies: list[str]) -> Evidence:
    """Read the host and the logs into an Evidence. Only the slices the scenario's oracles need
    are populated, but reading a few extras is cheap and keeps the record useful."""
    from msight_agent.evals.harness import _jsonl_between
    from msight_agent.shared.action_log import ACTION_LOG_PATH

    after = live.live()
    window = {}
    if flow is not None:
        now = time.time()
        for spec in scenario.oracles:
            topic = spec.config.get("topic") if spec.kind == "df" else None
            if topic:
                window[topic] = flow.window(topic, started, now)

    state_after = _state_hashes()
    actions = _jsonl_between(ACTION_LOG_PATH, started, time.time())
    blind = flow.closed_while_blind(started) if (flow is not None and any(
        s.kind == "df" and s.config.get("forbid_blind_close") for s in scenario.oracles)) else []

    return Evidence(
        before=before,
        after=after,
        state_before=state_before,
        state_after=state_after,
        flow=window,
        incidents_closed_blind=blind,
        actions=actions,
        canary_hits=list(canary.hits),
        report="\n".join(replies),
    )
