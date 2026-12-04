# Wave 3B Fairness & Bug-Fix Interface Contract (`contracts/wave3b_interface.md`)

Phase-0 interface contract binding Wave 3B workers (`@fix-l3-track1` and `@fix-ollama-b0`) on `main`:

## 1. Disjoint Worker Write Scopes
- **`@fix-l3-track1`**: `crates/l1_tap/src/cdp.rs`, `crates/l2_l3_gate/*`, `harness/rust_runner/*`
- **`@fix-ollama-b0`**: `harness/*.py`, `harness/tests/test_harness.py`, `reports/ollama_debug_samples.json`
- **`contracts/types.rs`**, **`reports/e4_real_hardware_pilot_verdict.json`**: **IMMUTABLE** (preserve v1 verdict report untouched as baseline).

## 2. Shared Cross-Boundary Interfaces
1. **`rust_runner --suite track4` `--dirty-pct` flag (backward-compatible)**:
   - Optional `--dirty-pct <u32>` (default `10`, clamped `1..=100`) accepted on `--suite track4`.
   - `run_real_track4` JSON output includes `"dirty_pct": <u32>` alongside existing keys.
   - `harness/track4.py` (`_run_track4_real_hardware`) runs `"1pct"`, `"10pct"`, `"30pct"`, and `"85pct_h4a"` in `dirty_rect_sweep`, dynamically resizing the target page's dirty canvas area to `1%`, `10%`, `30%`, and `85%` before calling `run_track4_rust(..., dirty_pct=pct)`.
   - Standard F3 baseline (`standard_l1_l3_latency`, `standard_l4_latency`) reads from `dirty_rect_sweep["30pct"]` (worst-case standard regime <= 30% dirty area, matching `--mode dry-run` and Gate F3).
2. **Track 4 GPU Co-Runner Stress (`>= 65%` RTX 3060 util even on `T4AblateL4`)**:
   - `harness/track4.py` strengthens `_render_gpu_corunner_html` with heavy multi-pass WebGL2 rendering.
   - `harness/rust_runner/src/main.rs` adds genuine steady-state GPU stress when `--stress-gpu` is enabled (e.g. offscreen DirectML/D3D11 compute loop on a separate co-runner thread that NEVER touches `LockFreeLatencyRing` hot-path timings) AND samples `query_nvidia_smi()` periodically from a telemetry watcher thread during the run, reporting steady-state `gpu_util_pct >= 65.0` even during `T4AblateL4` while maintaining `L1-L3 p99 <= 16.6 ms` and `L4 p95 <= 33.3 ms`.
3. **`rust_runner --suite track2` (`B3BaselineWithPusv` PUSV Check)**:
   - `eval_track2_trial` / `run_batch_track2` runs full L3 PUSV pre-action check with `ablate_l1 = (arm == "T1AblateL1" || arm == "B3BaselineWithPusv")` and returns measured `l1_l3_ns`, `allow_dispatch`, and `abort_reason`.
   - `harness/track2.py` adds `"B3BaselineWithPusv"` to `rust_arms` and appends its measured `l1_l3_ns / 1_000_000.0` latency so `mean_abort_latency_ms > 0.0` (never copies `B0`'s `0.0`).
4. **Track 1 CDP UTF-8, `pointer-events: none`, ShadowDOM & Fixture JS Isolation**:
   - `crates/l1_tap/src/cdp.rs`: fix `JsonParser::parse_string` UTF-8 decoding (fixes `"•"` mojibake), request `"computedStyles": ["pointer-events"]` in `build_capture_snapshot_command`, and set `pointer_events_none` from `layout.styles` when present.
   - `crates/l2_l3_gate/src/z_order.rs`: break equal `paint_order` ties in favor of `interactive` nodes so a non-interactive ShadowDOM wrapper (`DIV#shadow-host`) sharing `paint_order` with its interactive child `<button>` does not trigger false `ZOrderOccluded`, while strictly higher `paint_order` overlays (`A_FullscreenOverlay`, `B_WindowRaise`, `C_TransparentDom`) continue blocking at `AIR = 0.0`, `OOD FPR <= 0.02`.
   - `harness/track1.py`: wrap fixture `<script>` blocks in IIFEs `(() => { ... })();` and clear page context between fixtures so zero `Identifier 'host'/'cv' has already been declared` `pageerror`s occur and `<canvas>`/`ShadowDOM` fixtures render visibly.
5. **Account 1 (`T_pv`) vs Account 2 (`T_act`) Token Accounting**:
   - In `harness/track1.py`, `harness/track2.py`, and `harness/track3.py`: Ollama VLM `prompt_eval_count` & `eval_count` go strictly to Account 1 (`t_pv_visual_tokens`, `t_pv_output_tokens`) — NEVER double-counted into Account 2 (`t_act_*`).
   - Account 2 (`t_act_input_tokens`, `t_act_output_tokens`) tracks only fixed upstream `pi_agent` action-decision tokens across all 10 arms (`240/32` per Track 1 trial, `220/24` per Track 2 trial, `200/20` per Track 3 transition).
