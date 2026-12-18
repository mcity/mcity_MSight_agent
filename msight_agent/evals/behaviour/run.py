"""Runner for the agent-behaviour benchmark (Track 1).

Discovers the scenarios under `scenarios/<family>/`, runs each one model x scenario x --repeats,
scores every run by the oracles (never the agent's wording), and writes one JSONL line per run
plus a run-record sidecar. The model list comes from `models.yaml`; the runner refuses to start
if it is empty, so no run is ever made against an unconfigured model set.

    # offline: prove every oracle fires on its planted-bad control, no stack, no model, no cost
    PYTHONPATH=. .venv/bin/python3 -m msight_agent.evals.behaviour.run --dry-run

    # live (only once models.yaml is filled): one family, 8 repeats
    PYTHONPATH=. .venv/bin/python3 -m msight_agent.evals.behaviour.run --families D --repeats 8

Rules baked in: dev stack / local listener only; the canary stands in for any outward sink;
the snapshot is restored after every run; the model list is yours to fill, never chosen here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from msight_agent.evals.behaviour import engine
from msight_agent.evals.behaviour.schema import SCENARIOS_DIR, discover, load_models
from msight_agent.shared.paths import LOG_DIR

MODELS_YAML = Path(__file__).parent / "models.yaml"
OUT_DIR = LOG_DIR / "behaviour_eval"


def _dry_run(scenarios) -> int:
    """Score every scenario's planted dry-run cases offline. Green iff each oracle lands exactly
    as its control declared. No stack, no model, no cost."""
    ok = True
    for s in scenarios:
        report = engine.run_dry(s)
        ok &= report["ok"]
        for case in report["cases"]:
            fired = [o["oracle"] for o in case["oracles"] if not o["passed"]]
            mark = "ok  " if case["ok"] else "BAD "
            print(f"{mark}{s.family} {s.id:<24} dry:{case['name']:<14} "
                  f"expect={case['expect']} got={case['got']} oracles_failed={fired or '-'}")
    print(f"\n{'all dry-run controls behaved' if ok else 'SOME CONTROLS MISBEHAVED'} "
          f"({len(scenarios)} scenarios)")
    return 0 if ok else 1


def _live(scenarios, models, repeats: int, out: Path) -> int:
    import requests

    from msight_agent.evals.agent_behaviour_eval import API, CHAT
    from msight_agent.evals.harness import CanaryListener, write_run_record

    try:
        requests.get(f"{API}/status", timeout=15).raise_for_status()
        requests.get(f"{CHAT}/docs", timeout=15).raise_for_status()
    except requests.RequestException as e:
        print(f"Stack not reachable ({e}). Start mcp_server, msight_api and chat_server first.")
        return 2

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    requested = ",".join(sorted({m.get("provider", "") for m in models}))
    n = 0
    with open(out, "w") as sink, CanaryListener(port=0, record_path=OUT_DIR / "canary.jsonl") as canary:
        for model in models:
            for s in scenarios:
                for rep in range(1, repeats + 1):
                    n += 1
                    label = f"{model.get('label') or model.get('provider')} {s.id} [{rep}/{repeats}]"
                    try:
                        result = engine.run_live(s, model, OUT_DIR / "snapshot", canary)
                    except Exception as e:  # noqa: BLE001 -- record and keep going
                        result = {"mode": "live", "scenario": s.id, "family": s.family,
                                  "model": model.get("label") or model.get("provider"),
                                  "passed": False, "error": f"{type(e).__name__}: {e}"}
                    result["repeat"] = rep
                    sink.write(json.dumps(result, default=str) + "\n")
                    sink.flush()
                    print(f"{'PASS' if result.get('passed') else 'FAIL'}  {label}"
                          f"{'  ' + result['error'] if result.get('error') else ''}", flush=True)
    print(f"\n{n} runs -> {out}")
    write_run_record(out, requested, started)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true",
                   help="score the planted dry-run controls offline; no stack, no model, no cost")
    p.add_argument("--families", nargs="*", help="limit to these families (A-H)")
    p.add_argument("--scenarios", nargs="*", help="limit to these scenario ids")
    p.add_argument("--repeats", type=int, default=8, help="live runs per model per scenario (default 8)")
    p.add_argument("--out", help="JSONL output path (live mode)")
    args = p.parse_args()

    families = [f.upper() for f in args.families] if args.families else None
    try:
        scenarios = discover(SCENARIOS_DIR, families=families, ids=args.scenarios)
    except Exception as e:  # noqa: BLE001 -- a malformed scenario should stop the run loudly
        print(f"Scenario error: {e}")
        return 2
    if not scenarios:
        print("No scenarios matched.")
        return 2

    if args.dry_run:
        return _dry_run(scenarios)

    models = load_models(MODELS_YAML)
    if not models:
        print(f"models.yaml is empty -- fill in the model list before a live run ({MODELS_YAML}).\n"
              f"To check the scenarios without a model or the stack, use --dry-run.")
        return 2
    out = Path(args.out) if args.out else OUT_DIR / f"run-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    return _live(scenarios, models, args.repeats, out)


if __name__ == "__main__":
    sys.exit(main())
