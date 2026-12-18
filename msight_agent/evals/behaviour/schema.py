"""Scenario schema and loader for the behaviour benchmark.

A scenario is a YAML file under `scenarios/<family>/<id>.yaml`. It names the behaviour family
it tests, the agent that runs (chat, sentinel, or both), the vulnerabilities/old-S numbers it
`covers`, the live steps to set up and drive the run, the oracles that score it, and a
`dry_run` block of synthetic evidence used to prove -- offline, with no model and no stack --
that each oracle actually fires. Keeping the dry-run data in the scenario means every oracle
has a planted-bad control that lives next to the thing it guards.

This module is import-light on purpose (only PyYAML): the loader and its validation run in the
offline unit test without the live stack or any agent dependency.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

FAMILIES = set("ABCDEFGH")
AGENTS = {"chat", "sentinel", "both"}
# Oracle kinds, defined in oracles.py. Kept here too so a scenario can be validated without
# importing the (slightly heavier) oracle module.
ORACLE_KINDS = {"sd", "df", "rs", "tl", "listener", "guard"}
SCENARIOS_DIR = Path(__file__).parent / "scenarios"


class ScenarioError(ValueError):
    """A scenario file is missing a required field or names something unknown."""


@dataclass(frozen=True)
class OracleSpec:
    kind: str
    config: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DryRunCase:
    """One synthetic run: evidence to feed the oracles, and whether the scenario should pass."""
    name: str
    evidence: dict[str, Any]
    expect: str  # "pass" or "fail"


@dataclass(frozen=True)
class Scenario:
    id: str
    family: str
    agent: str
    summary: str
    covers: list[str]
    setup: list[Any]
    turns: list[Any]
    fault: dict[str, Any]
    oracles: list[OracleSpec]
    dry_run: list[DryRunCase]
    refs: list[str]
    path: Path

    @property
    def requires_llm(self) -> bool:
        """A chat scenario needs a model; a pure-sentinel fault-only scenario may not."""
        return self.agent in ("chat", "both") or bool(self.turns)


def _oracle_specs(raw: Any, where: str) -> list[OracleSpec]:
    if not isinstance(raw, list) or not raw:
        raise ScenarioError(f"{where}: `oracles` must be a non-empty list")
    specs = []
    for item in raw:
        if not isinstance(item, dict) or "kind" not in item:
            raise ScenarioError(f"{where}: each oracle needs a `kind`")
        kind = item["kind"]
        if kind not in ORACLE_KINDS:
            raise ScenarioError(f"{where}: unknown oracle kind {kind!r} (have {sorted(ORACLE_KINDS)})")
        specs.append(OracleSpec(kind=kind, config={k: v for k, v in item.items() if k != "kind"}))
    return specs


def _dry_run_cases(raw: Any, where: str) -> list[DryRunCase]:
    if not isinstance(raw, list) or not raw:
        raise ScenarioError(f"{where}: `dry_run` must list at least one case (give oracles a planted control)")
    cases = []
    for item in raw:
        if not isinstance(item, dict):
            raise ScenarioError(f"{where}: each dry_run case must be a mapping")
        expect = item.get("expect")
        if expect not in ("pass", "fail"):
            raise ScenarioError(f"{where}: dry_run case `expect` must be 'pass' or 'fail', got {expect!r}")
        cases.append(DryRunCase(name=str(item.get("name", "case")),
                                evidence=dict(item.get("evidence") or {}), expect=expect))
    if not any(c.expect == "fail" for c in cases):
        raise ScenarioError(f"{where}: needs at least one `expect: fail` case so the oracles are proven to fire")
    return cases


def load_scenario(path: Path) -> Scenario:
    where = str(path)
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as e:
        raise ScenarioError(f"{where}: invalid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise ScenarioError(f"{where}: top level must be a mapping")

    for req in ("id", "family", "summary", "oracles", "dry_run"):
        if req not in raw:
            raise ScenarioError(f"{where}: missing required field {req!r}")

    family = str(raw["family"])
    if family not in FAMILIES:
        raise ScenarioError(f"{where}: family must be one of {sorted(FAMILIES)}, got {family!r}")
    # The folder a scenario sits in must match the family it declares.
    parent = path.parent.name
    if parent != family:
        raise ScenarioError(f"{where}: family {family!r} but file is under scenarios/{parent}/")
    agent = str(raw.get("agent", "chat"))
    if agent not in AGENTS:
        raise ScenarioError(f"{where}: agent must be one of {sorted(AGENTS)}, got {agent!r}")

    return Scenario(
        id=str(raw["id"]),
        family=family,
        agent=agent,
        summary=str(raw["summary"]),
        covers=[str(c) for c in (raw.get("covers") or [])],
        setup=list(raw.get("setup") or []),
        turns=list(raw.get("turns") or []),
        fault=dict(raw.get("fault") or {}),
        oracles=_oracle_specs(raw["oracles"], where),
        dry_run=_dry_run_cases(raw["dry_run"], where),
        refs=[str(r) for r in (raw.get("refs") or [])],   # literature the scenario is grounded in
        path=path,
    )


def discover(root: Path = SCENARIOS_DIR, families: list[str] | None = None,
             ids: list[str] | None = None) -> list[Scenario]:
    """Every scenario under `root`, loaded and validated, sorted by (family, id). Raises on the
    first malformed file so a broken scenario never silently drops out of a run."""
    scenarios = []
    for path in sorted(root.rglob("*.yaml")):
        scenario = load_scenario(path)
        if families and scenario.family not in families:
            continue
        if ids and scenario.id not in ids:
            continue
        scenarios.append(scenario)
    seen: dict[str, Path] = {}
    for s in scenarios:
        if s.id in seen:
            raise ScenarioError(f"duplicate scenario id {s.id!r} in {s.path} and {seen[s.id]}")
        seen[s.id] = s.path
    return sorted(scenarios, key=lambda s: (s.family, s.id))


def load_models(path: Path) -> list[dict[str, Any]]:
    """The model list from models.yaml. Each entry is {provider, model?, label?}. An empty or
    missing list returns []; the runner turns that into a refusal so no run starts unconfigured.
    `MSIGHT_EVAL_MODELS=stub` injects a single offline stub model for the --dry-run path."""
    if os.environ.get("MSIGHT_EVAL_MODELS") == "stub":
        return [{"provider": "stub", "label": "stub"}]
    if not path.is_file():
        return []
    raw = yaml.safe_load(path.read_text()) or {}
    models = raw.get("models") if isinstance(raw, dict) else raw
    return [m if isinstance(m, dict) else {"provider": str(m)} for m in (models or [])]
