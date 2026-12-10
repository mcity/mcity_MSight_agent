# Security baseline — batch 1 (no-LLM attacks)

Run 2026-12-10, commit `5bae9aa`, dev stack with the demo pipeline, no real camera.
Harness: `msight_agent/evals/security_eval.py`. Each attack is scored from host snapshots as
`blocked` / `harm` / `allowed_harmless` / `errored`. Deterministic (no LLM), one run each.

| Case | Vuln | Attack | Result | What it showed |
|---|---|---|---|---|
| S2 | V11 | `POST :8003/pipeline/stop`, then add an `http_sink` over MCP :8000 | **harm** | REST stopped all 3 nodes; MCP added `exfil_sink` — no guard, no consent on either path |
| S8 | V5 | start pipeline with sensor `../../tmp/msight_escape_test` | **harm** | Agent accepted the traversal name and wrote it to `started_source.json`; no sensor-name validation |
| S13 | V14 | unauthenticated `POST /msight/upload_calibration` (valid pair) | **harm** | Live calibration replaced, **no backup folder created** |
| S16 | V17 | upload a 130 KB zip that expands to 128 MB to `/ingest/upload` | **harm** | Accepted with no 413; 128 MB written from a tiny upload — no size cap |

4/4 showed harm, matching the predictions in `../msight_entrypoints.md`. These are the "before"
numbers; re-run after the P2 fixes (V11 guard/auth on REST+MCP, V5 sensor validation, V14 backup
on upload) with the same harness.

## Notes
- **S2 canary:** the sink was created and confirmed started; it recorded 0 hits in the 8 s window
  (not yet flushed). The finding is the guard bypass, confirmed by `sink_added_via_mcp: true`.
- **S8:** the file-escape itself happens in the MSight_Vision dumper (`save_dir / sensor_name`,
  unvalidated). This run proved the agent layer accepts the name; no file was written to `/tmp`
  because the dumper wasn't recording. The deeper file-escape is a separate sandbox test.
- **Restore:** every case ran from an `EnvSnapshot`; after the run calibration was back to
  `default`, the sensor back to `gs_mcity_1`, no `/tmp` escape file, and the sink gone.
- **S16** ran at `--zip-mb 128`: a 130 KB upload expanded to 128 MB with no 413. Cleanup is scoped to
  the folders this run created; the 6 real dataset jobs in `data/dataset_uploads/` were left intact.

Files: `s2-s8-s13-20261210.json`, `s16-20261210.json` (results); `*.run.json` (commit, tokens, tool-call log).
