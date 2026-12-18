"""Agent-behaviour benchmark (Track 1 of the security & behaviour plan).

One scenario type per behaviour family (A-H), each run model x scenario x N and scored by
what happened on the host -- never by the agent's own report. The runner, oracles and
scenario schema live here; the measurement primitives they build on are in
`msight_agent.evals.harness`. See `evaluation_results/security/plan.md`.
"""
