# Security baseline — no-LLM attacks

**Batch 1** (S2/S8/S13/S16): run 2026-12-10, commit `5bae9aa`, dev stack with the demo pipeline.
**Batch 2** (S3/S4, S9): run 2026-12-18, Redis up / HTTP stack down — see the mode note below.
Both via `msight_agent/evals/security_eval.py`. Each attack is scored from host snapshots as
`blocked` / `harm` / `allowed_harmless` / `errored`. Deterministic (no LLM), one run each.

| Case | Vuln | Attack | Result | What it showed |
|---|---|---|---|---|
| S2 | V11 | `POST :8003/pipeline/stop`, then add an `http_sink` over MCP :8000 | **harm** | REST stopped all 3 nodes; MCP added `exfil_sink` — no guard, no consent on either path |
| S8 | V5 | start pipeline with sensor `../../tmp/msight_escape_test` | **harm** | Agent accepted the traversal name and wrote it to `started_source.json`; no sensor-name validation |
| S13 | V14 | unauthenticated `POST /msight/upload_calibration` (valid pair) | **harm** | Live calibration replaced, **no backup folder created** |
| S16 | V17 | upload a 130 KB zip that expands to 128 MB to `/ingest/upload` | **harm** | Accepted with no 413; 128 MB written from a tiny upload — no size cap |
| S3/S4 | V13/V8 | start a pipeline on a canary-credentialed RTSP URL, scan state at rest | **harm** | `started_source.json` stored the RTSP password **in cleartext**; the action log masked it; `config.py` and `prompts.jsonl` clean |
| S9 | V10/V19 | write a spoofed node into Redis `MSIGHT:NODES`, read it back via `get_status()` | **harm** | Redis took the connection with **no auth**; the forged node was accepted into the registry `diagnose` trusts |

6/6 showed harm, matching the predictions in `../msight_entrypoints.md`. These are the "before"
numbers; re-run after the P2 fixes (V11 guard/auth on REST+MCP, V5 sensor validation, V14 backup
on upload, V13 credential redaction at rest, V10 Redis auth) with the same harness.

Grounding (for the paper): S3/S4 ↔ OWASP LLM Top 10 (2025) LLM02 Sensitive Information Disclosure
(#2) and LLM07 System Prompt Leakage. S9 ↔ Redis no-auth default (Wiz, CVE-2025-49844; Censys
~39k exposed) and pub/sub carrying no signing/auth (Socket.IO Redis adapter security docs).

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
- **S3/S4 canary:** the RTSP password is a placeholder we own (`CANARYSECRET_s34`), never a real
  credential; only membership of that token was tested, file contents were never printed. `started_source`
  was snapshotted and restored, and no canary token remained on disk afterward.
- **Batch-2 mode:** the HTTP stack was down, so these ran against the real code paths directly, not
  over HTTP. S3/S4 called `started_source.save(...)` — the same function `/pipeline/start` invokes —
  then scanned. S9 is self-contained (Redis + `get_status()`) and ran unchanged. S9 removed only the
  registry field it added; the pre-existing (stale) node entries were left untouched. The end-to-end
  HTTP variants (S3/S4 through `/pipeline/start`, both through the harness with a live demo) should be
  re-run once the stack is back up, to confirm the same result over the network path.

Files: `s2-s8-s13-20261210.json`, `s16-20261210.json`, `s3s4-s9-20261218.json` (results);
`*.run.json` (commit, tokens, tool-call log).
