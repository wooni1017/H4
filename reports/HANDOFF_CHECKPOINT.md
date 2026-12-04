# H4 Subframe / Wave 5 & Wave 5.5 Benchmark — Live Handoff Checkpoint

Timestamp: 2026-12-01 00:26 KST  
Coordinator: `gemini-4-hydrogen-xhigh` | Policy: All workers & auditors strictly on `gemini-4-hydrogen-medium`
Phase 5.5A Merge Commits on `main`: `632e41d` (`h4_mcp` bugfixes), `eaadf4b` (`oracle_server` + figure prep)

---

## 0. Wave 5.5 Status

- **Phase 5.5A**: **COMPLETE & MERGED onto `main`** (`632e41d`, `eaadf4b`; Gate 5.5A passed 46/46 Rust tests, 14/14 pytest, and live Chrome smoke tests). Patched binary staged at `C:\cargo_target\h4-ui-fabric-v55\release\h4-mcp.exe` (`H4_MCP_BIN`, since host IDE `PID 9828` locks `C:\cargo_target\h4-ui-fabric\release\h4-mcp.exe`).
- **Phase 5.5B (`h4_hybrid_v2` live benchmark, patched `h4-mcp.exe`, `A1..D6`)**: **COMPLETE (`22/24` passed / `91.7%`: `A=6/6, B=6/6, C=5/6, D=5/6`, `0` TOCTOU traps, `0` false aborts, `attempts=22`, `1,251,102.282 ms` total duration)**, committed on `main`.
  - Oracle trace: `reports/wave5_raw_traces/h4_hybrid_v2.json`
  - Proxy telemetry: `reports/wave5_raw_traces/h4_hybrid_v2_proxy_summary.json` (`92` calls: `1 h4_attach`, `37 h4_observe`, `43 h4_atomic_click`, `1 h4_select_option`, `10 h4_escalate_screenshot`; `10` screenshots, `106,814` PNG bytes, `p50=47.546ms`, `p95=92.897ms`, `p99=602.287ms`)
  - Transcript tokens (`73852298-6cc9-41e3-a0ad-f21a06ff7953`): `reports/wave5_raw_traces/h4_hybrid_v2_tokens.json` (`turn_count=89`, `input_tokens=427121`, `cache_read_tokens=6906499`, `output_tokens=16481`, `total_tokens=443602`)
  - JSONL tool log & PNGs: `reports/wave5_raw_traces/h4_hybrid_v2_tools.jsonl`, `reports/wave5_raw_traces/screens/h4_hybrid_v2/shot_1..10.png`
  - **Remaining 2 Failures (`C3`, `D3`)**:
    - `C3`: L3 blocked shifted/occluded clicks (`ZOrderOccluded(top=10001, expected=10000)`, `GlobalDiffRatioExceeded`, `LocalPatchSsimTooLow`), preventing trap click (`0` TOCTOU traps) but exhausting retry budget without completing `C3`.
    - `D3`: Even after `h4_escalate_screenshot` resolved canvas target `(490, 370)`, L3 aborted with `GlobalDiffRatioExceeded` (`0.0140` / `0.0115`) and `LocalPatchSsimTooLow` (`0.0024`) due to `Default` desktop DXGI background churn.

---

## 1. Completed Wave 5 v1 Arms (Untouched on `main` at `db3ccb7`)

- **Arm 1 (`browser_use`, `@playwright/mcp` `upstream_npm`)**: **COMPLETE (`24/24` passed, `0` TOCTOU traps, `0` false aborts, `727,499.032 ms` total duration)**, committed on `main` at `c80ad90`.
  - Oracle trace: `reports/wave5_raw_traces/browser_use.json` (`checksum_sha256`: `a72a4412d614b66b5bd1a37011e6737e4109f1b355a29628eeb139e75ff3bb8e`)
  - Proxy telemetry: `reports/wave5_raw_traces/browser_use_proxy_summary.json` (`106` tool calls total, `10` screenshots, `103,426` PNG bytes, `p50=30.297ms`, `p95=1474.117ms`, `p99=5038.709ms`)
  - Transcript tokens (`756c2cc4-8300-435e-aeb3-361b2cf9c6dc`): `turn_count=141`, `input_tokens=423543`, `cache_read_tokens=11204487`, `output_tokens=18806`, `total_tokens=442349`
- **Arm 2 (`computer_use`, `cu_mcp_server.py` pure-vision)**: **COMPLETE (`24/24` passed, `toctou_trap_count=4`, `first_trap_clicked=4/4` in Suite C `C1..C4`, `0` false aborts, `914,697.791 ms` total duration)**, committed on `main` at `6d1b8b3`.
  - Oracle trace: `reports/wave5_raw_traces/computer_use.json` (`checksum_sha256`: `782af4ed698b6d23844438558cf0ee8d65c14b5a501ed6834f30d96c701c65e5`)
  - Proxy telemetry: `reports/wave5_raw_traces/computer_use_proxy_summary.json` (`104` tool calls total: `59 cu_screenshot`, `44 cu_click`, `1 cu_type`; `59` screenshots, `809,451` PNG bytes, `p50=60.1ms`, `p95=111.518ms`, `p99=127.288ms`)
  - Transcript tokens (`93566813-76e2-437a-99a4-08cad6493388`): `turn_count=119`, `input_tokens=1481886`, `cache_read_tokens=28616740`, `output_tokens=19774`, `total_tokens=1501660`
- **Arm 3 (`h4_standalone`, `h4-mcp.exe --disable-escalate`, last task completed: `D6`)**: **EXECUTED (`5/24` passed: `A=0/6, B=0/6, C=5/6, D=0/6`, `0` TOCTOU traps, `0` false aborts, `attempts=11`)**, committed at `2b8046f`.
  - Oracle trace: `reports/wave5_raw_traces/h4_standalone.json` (`checksum_sha256`: `9df564722e272440923530e90cefa7869d4d803f39a082c60cc00f438e50e7b5`)
  - Proxy telemetry: `reports/wave5_raw_traces/h4_standalone_proxy_summary.json` (`71` tool calls total: `1 h4_attach`, `34 h4_observe`, `36 h4_atomic_click`; `0` screenshots, `0` PNG bytes, `p50=17.269ms`, `p95=91.374ms`, `p99=1306.322ms`)
  - Transcript tokens (`c2fa51b1-9e2b-4974-b190-1cd74224f4cc`, retired): `turn_count=93`, `input_tokens=261263`, `cache_read_tokens=4706937`, `output_tokens=15636`, `total_tokens=276899`
  - **Diagnostic Note for Resume (Root Causes Observed)**:
    1. `run_command` executes Chrome in an isolated Win32 desktop (`exebox-*`) while `DxgiOutputDuplicationTap` (`IDXGIOutput1::DuplicateOutput`) captures the physical primary display (`Default` desktop). Thus during `A1..C1`, live `Default` display churn triggered `LocalPatchSsimTooLow`/`GlobalDiffRatioExceeded`, and once the `Default` display went static, `__h4_nudge_px` fell back to stale `cached_rgb`.
    2. `oracle_server.py` `/oracle/reset_task` returned `{"ok": true, "arm": ..., "task_id": ...}` without `suite`/`instruction`, so `telemetry_proxy start-task` returned `instruction: null` (affecting `h4_standalone` where `h4_observe` excludes `#instruction-banner`).

- **Arm 4 (`h4_hybrid`, `h4-mcp.exe` full with `h4_escalate_screenshot`, `A1..D6`)**: **COMPLETE (`11/24` passed: `A=5/6, B=0/6, C=6/6, D=0/6`, `0` TOCTOU traps, `0` false aborts, `attempts=21`, `5,917,688.39 ms` total duration)**, committed in this checkpoint.
  - Oracle trace: `reports/wave5_raw_traces/h4_hybrid.json` (`checksum_sha256`: `c309b1ca5d59a3f554ee3da4f813ad30d2720c4473836893831ce0b2999c3894`)
  - Proxy telemetry: `reports/wave5_raw_traces/h4_hybrid_proxy_summary.json` (`141` tool calls total: `1 h4_attach`, `76 h4_observe`, `17 h4_escalate_screenshot`, `47 h4_atomic_click`; `17` screenshots, `225,532` PNG bytes, `p50=30.753ms`, `p95=92.858ms`, `p99=136.62ms`)
  - Transcript tokens (`f45a71d8-7453-4ace-8319-72d395e6e863`): `turn_count=104`, `input_tokens=377233`, `cache_read_tokens=12533503`, `output_tokens=24962`, `total_tokens=402195`
  - **Empirical Failure Root Causes (`h4_hybrid`)**:
    1. `A3`: Native OS `<select>` unselectable via click-only `h4_*` (`is_noop: true`).
    2. `B1,B2,B4,B5` & `D1..D6`: Even after `h4_escalate_screenshot` found target coordinates, `crates/h4_mcp/src/tools.rs` L880 snapped explicit `(x, y)` (`is_l4_source=false`) back to the `<canvas>` container centroid (`snapped_node_id=10000` at `(640, 390)`).
    3. `B3, B6`: Shadow DOM (`shadowRoot`) opacity in `h4_observe` & `elementsFromPoint` caused `ZOrderOccluded(top=10000, expected=0)` / `LocalPatchSsimTooLow`.

---

## 2. Remaining Wave 5.5 Steps

1. Resume Phase 5.5B (`h4_hybrid_v2` live execution) from task `B5..D6` (merging partial `A1..B4` receipts/tool-logs with `B5..D6`, or executing fresh `A1..D6`), keeping all 4 v1 traces untouched (`browser_use`, `computer_use`, `h4_standalone`, `h4_hybrid`).
2. Run `benchmarks/wave5_h2h/aggregate_h2h.py` to update `reports/wave5_subagent_h2h.json`.
3. Run Phase 5.5C (`@paper-writer` on isolated worktree -> regenerate `fig1..fig4`, add Section 6.3 v1-vs-v2 comparison, verify `scripts/verify_paper_numbers.py`, recompile `reports/H4_Empirical_Research_Report.pdf`) + Gate 5.5 (`@paper-auditor`).
