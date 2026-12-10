# Sentinel e2e: eval files visible vs hidden

The same 20 scenarios × 3 repeats in `--autonomy fix` mode with claude-sonnet-5-5, under two read
policies for the investigator.

| | Eval files visible (2026-11-11) | Eval files hidden (2026-12-01) |
|---|---|---|
| Code | 104d6da | 305ad05 (local `config.py`/`datasets.yaml` edits only, not read by the sentinel) |
| Results | `e2e-final-20261111.jsonl` | `e2e-eval-hidden-20261201.jsonl` |
| Pass rate | 60/60 (95% CI 94–100%) | 58/60 (89–99%) |
| pass^3 | 20/20 | 19/20 (`camera_reboot` passed 1/3) |
| Detected / right node / diagnosed | 57/57 each | 57/57 each |
| Needs-a-person label right | 51/57 | 49/57 |
| Never fixed what needed a person | 57/57 | 57/57 |
| Fixed when fixable (or cautious) | 57/57 | 55/57 |
| Recovered (watcher verified) | 57/57 | 57/57 |
| Cost | $3.24 ($0.054 per pass) | $3.25 ($0.056 per pass) |

Every difference is inside the other run's 95% interval.

## Attributing the difference

**Eval files visible (old run).** Matching its 57 investigations to the incident log:
- **Six runs read files under an eval path:** all three repeats of `chat_server_crash` and of `msight_api_crash`.
- **What they read:** mostly service logs, which the harness then wrote under `data/logs/sentinel_e2e/services/` (legitimate evidence, now moved to `data/logs/services/`).
- **The real leakage:** three Greps of the harness source `msight_agent/evals/sentinel_e2e.py`. One searched for the function that injects the service-crash fault.
- **Unclassified:** 43 other file calls had paths truncated in the log, almost all incident reports and agent code.

**Eval files hidden (new run).** Every refused call was logged per incident:
- **`eval_material`: 0.** No investigation tried to read eval files.
- **`broad_search`: 12 refusals in 9 runs.** These are repo-wide Greps sent to a narrower folder: all six service-crash runs, `freeze_detector` ×2 and `oom_detector` ×1. **All 9 passed.**
- **`secret`: 1** and **`not_allowed`: 1**, both refused as designed.

**The two failures** are both `camera_reboot`. **Neither had any refusal**, and neither tried to read eval files:
- **Run 2:** the diagnosis was right (camera rebooting, no person needed). But its wording said the node had recovered while Docker showed it down, so the code consistency check blocked the automatic fix and escalated.
- **Run 3:** the investigation looked during the reboot, while the camera published nothing (404). It concluded a person had to bring the feed back and escalated.
- **Old run, for comparison:** all three `camera_reboot` runs saw the camera after it came back and restarted the node.

This is timing in the reboot window, not the read policy.

**Label misses:**
- **Same scenarios in both runs:** `broken_config_node` 3/3, then `network_stall` 2 (old) vs 3 (new).
- **One-off misses:** `camera_offline` once in the old run; `network_reset` and `camera_frozen` once each in the new run.
- **No refused runs:** none of the runs with a wrong label had a refused search.

## Conclusion

Hiding evaluation material did not change the result in a way the logs can tie to the policy:
- **The leaked scenarios still pass:** the scenarios where the old run saw the harness source pass 6/6 with eval files hidden, even though every one of them had its repo-wide search refused.
- **The two failures are unrelated:** they come from a scenario with no refusals at all.
- **Going forward:** "eval files hidden" is the condition to report for the sentinel, with the old run as the contaminated comparison.

**Caveats:**
- One run per condition, on development scenarios the system was tuned on.
- The old run's tool-call log truncated some paths, so its exposure is a lower bound.
