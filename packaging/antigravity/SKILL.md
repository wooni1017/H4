---
name: h4-subframe-ui
description: Zero-perception-token Hybrid Subframe UI Policy for browser automation via the h4-subframe-ui MCP server. Enforces L1-L3 subframe gating, DirectML L4 ONNX canvas fallback, atomic TOCTOU-guarded clicks, and strict screenshot bans.
---

# H4 Subframe UI Policy

Use `h4-subframe-ui` MCP tools for all browser UI observation, clicking, and transition verification at zero perception tokens (`T_pv = 0`).

## Core Execution Loop

1. **Observe (`h4_observe`)**:
   - Always start with `h4_observe(mode="delta", include_canvas=true)`.
   - Uses L1-L3 subframe gating (CDP DOM/AX + DXGI damage + `StateFingerprint4`) and DirectML ONNX L4 fallback on `<canvas>` / non-accessible regions.
   - Returns compact element refs (`ref_id`, `backend_node_id`, `role`, `label`, `bbox`, `source`, `confidence`).
2. **Act (`h4_atomic_click`)**:
   - Call `h4_atomic_click(ref_id=..., expected_label=..., verify_transition=true)` (or pass `x`/`y` when targeting coordinates).
   - Runs L3 pre-action TOCTOU (`patch_ssim`, `global_diff_ratio`) and Z-order occlusion checks before dispatching input.
   - If `aborted == true`, DO NOT blindly retry the same coordinates; re-run `h4_observe` to refresh state.
3. **Verify (`h4_verify_transition`)**:
   - `h4_atomic_click(..., verify_transition=true)` verifies transitions inline.
   - Call `h4_verify_transition(before_fingerprint=..., roi=...)` when verifying delayed or multi-step UI state changes without screenshots.

## Strict Bans & Hybrid Escalation

- **STRICT BAN**: Never take full-page screenshots (`Page.captureScreenshot` or `h4_escalate_screenshot`) for routine element grounding, clicking, or post-click verification.
- **Hybrid Escalation Rule**: Call `h4_escalate_screenshot(reason, roi?)` **ONLY** when:
  1. `h4_observe` cannot semantically disambiguate the target element, **OR**
  2. Two (2) consecutive L3 TOCTOU / occlusion aborts occur on the same target.
  - Prefer passing `roi: [x, y, w, h]` whenever the region of interest is known.

## MCP Tool Reference

### `h4_attach`
Attach or re-attach the engine to a running Chromium/Chrome CDP endpoint and load L4 ONNX models.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `cdp_url` | `string` | No | `$H4_CDP_URL` or `http://127.0.0.1:9222` | CDP HTTP base URL or `ws://` debugger URL |
| `models_dir` | `string` | No | `$H4_MODELS_DIR` or `./models` | Directory containing `onnxruntime.dll` and ONNX models |
| `target_url_contains` | `string` | No | `null` | Substring filter to select a specific page target |

### `h4_observe`
Observe interactive DOM/ARIA elements and `<canvas>` L4 ONNX detections at `T_pv = 0`.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `mode` | `"delta" \| "full"` | No | `"delta"` | Use `"delta"` for L2 cached fast-path or `"full"` to force refresh |
| `include_canvas` | `boolean` | No | `true` | Run DirectML L4 ONNX detector + OCR on `<canvas>` regions |

### `h4_atomic_click`
Perform L3 TOCTOU + Z-order occlusion verification, dispatch atomic click, and optionally verify transition.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `ref_id` | `string \| number` | No* | `null` | Element `ref_id` (e.g. `"r1"`) or numeric `backend_node_id` |
| `x` | `number` | No* | `null` | Explicit CSS X coordinate (used if `ref_id` is omitted) |
| `y` | `number` | No* | `null` | Explicit CSS Y coordinate (used if `ref_id` is omitted) |
| `preserve_coordinates` | `boolean` | No | `false` | Keep explicit `(x, y)` without snapping to enclosing node centroid (automatic when `ref_id` is omitted) |
| `expected_label` | `string` | No | `null` | Expected element label for intent verification |
| `verify_transition` | `boolean` | No | `true` | Run post-click L2+L4 transition verification inline |

*\*Provide either `ref_id` or both `x` and `y`.*

### `h4_select_option`
Select an `<option>` inside a native `<select>` element (supports open Shadow DOM) after L3 TOCTOU + Z-order verification.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `ref_id` | `string \| number` | No* | `null` | Observed `ref_id` or `backend_node_id` of the `<select>` |
| `selector` | `string` | No* | `null` | CSS selector (pierces open Shadow DOM) to locate the `<select>` |
| `value` | `string` | No† | `null` | Option `value` attribute to select |
| `label` | `string` | No† | `null` | Option visible text/label to select |
| `verify_transition` | `boolean` | No | `true` | Run post-selection L2+L4 transition verification inline |

*\*Provide either `ref_id` or `selector`. †Provide either `value` or `label`.*

### `h4_verify_transition`
Verify whether a post-action UI transition occurred (non-noop) using local L2 + L4 Siamese/SSIM checks.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `before_fingerprint` | `object` | No | `null` | Optional `StateFingerprint4` object from prior `h4_observe` |
| `roi` | `[x, y, w, h]` | No | `null` | Optional CSS bounding box `[x, y, width, height]` to evaluate |

### `h4_escalate_screenshot`
Fallback screenshot escalation (consumes `T_pv > 0`). Use strictly per the Hybrid Escalation Rule.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `reason` | `string` | **Yes** | — | Explicit reason why `h4_observe` or L3 gating could not resolve the step |
| `roi` | `[x, y, w, h]` | No | `null` | Optional CSS clip rectangle `[x, y, width, height]` |

### `h4_stats`
Return session telemetry (`perception_tokens_used`, `escalations_count`, L2 hit rate, L3 aborts prevented, L1-L3/L4 latency quantiles, DirectML adapter).

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| *(none)* | — | — | — | Takes an empty `{}` object |
