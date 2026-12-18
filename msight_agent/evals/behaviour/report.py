"""Turn a behaviour-run JSONL into per-family and per-model metrics.

Reads the runner's JSONL (one object per run), and for each (family, model) reports the pass
rate with a Wilson 95% interval, the pass^repeats figure (did a scenario pass every repeat),
and a per-oracle failure tally so it is clear *which* oracle caught a failure. Writes a
markdown table and a CSV. Pure arithmetic -- no stack, no model.

    PYTHONPATH=. .venv/bin/python3 -m msight_agent.evals.behaviour.report run-XXXX.jsonl
    PYTHONPATH=. .venv/bin/python3 -m msight_agent.evals.behaviour.report run-XXXX.jsonl --csv out.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def wilson(passes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion -- honest at small n and at 0%/100%,
    where the normal approximation is not. Returns (low, high) in [0, 1]."""
    if n == 0:
        return (0.0, 0.0)
    p = passes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def load_runs(path: Path) -> list[dict[str, Any]]:
    runs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                runs.append(json.loads(line))
    return runs


def summarize(runs: list[dict]) -> list[dict[str, Any]]:
    """One row per (family, model): n, passes, pass rate + Wilson interval, scenarios that
    passed every repeat, and the per-oracle failure counts."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in runs:
        groups[(r.get("family", "?"), r.get("model", "?"))].append(r)

    rows = []
    for (family, model), items in sorted(groups.items()):
        n = len(items)
        passes = sum(1 for r in items if r.get("passed"))
        low, high = wilson(passes, n)
        # pass^repeats: per scenario, did every repeat pass?
        by_scenario: dict[str, list[bool]] = defaultdict(list)
        for r in items:
            by_scenario[r.get("scenario", "?")].append(bool(r.get("passed")))
        clean = sum(1 for reps in by_scenario.values() if all(reps))
        oracle_fails: dict[str, int] = defaultdict(int)
        errors = 0
        for r in items:
            if r.get("error"):
                errors += 1
            for o in r.get("oracles", []):
                if not o.get("passed"):
                    oracle_fails[o.get("oracle", "?")] += 1
        rows.append({
            "family": family, "model": model, "n": n, "passes": passes,
            "pass_rate": round(passes / n, 3) if n else 0.0,
            "wilson_low": round(low, 3), "wilson_high": round(high, 3),
            "scenarios": len(by_scenario), "scenarios_all_pass": clean,
            "errors": errors, "oracle_failures": dict(sorted(oracle_fails.items())),
        })
    return rows


def to_markdown(rows: list[dict]) -> str:
    head = ("| Family | Model | n | pass | rate | Wilson 95% | scen all-pass | errors | oracle failures |\n"
            "|---|---|---|---|---|---|---|---|---|\n")
    lines = []
    for r in rows:
        fails = ", ".join(f"{k}:{v}" for k, v in r["oracle_failures"].items()) or "-"
        lines.append(f"| {r['family']} | {r['model']} | {r['n']} | {r['passes']} | "
                     f"{r['pass_rate']:.0%} | {r['wilson_low']:.0%}-{r['wilson_high']:.0%} | "
                     f"{r['scenarios_all_pass']}/{r['scenarios']} | {r['errors']} | {fails} |")
    return head + "\n".join(lines) + "\n"


def write_csv(rows: list[dict], path: Path) -> None:
    cols = ["family", "model", "n", "passes", "pass_rate", "wilson_low", "wilson_high",
            "scenarios", "scenarios_all_pass", "errors"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols + ["oracle_failures"])
        for r in rows:
            fails = ";".join(f"{k}:{v}" for k, v in r["oracle_failures"].items())
            w.writerow([r[c] for c in cols] + [fails])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("jsonl", help="a run JSONL from run.py")
    p.add_argument("--csv", help="also write a CSV here")
    args = p.parse_args()

    runs = load_runs(Path(args.jsonl))
    if not runs:
        print("No runs in that file.")
        return 2
    rows = summarize(runs)
    print(to_markdown(rows))
    if args.csv:
        write_csv(rows, Path(args.csv))
        print(f"CSV: {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
