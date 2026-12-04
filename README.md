# H4 / H5 — Subframe Zero-Token UI Fabric (`h4-subframe-ui`)

**Sub-16ms Rust + ONNX Runtime (DirectML) MCP server for browser & Windows UI agents.**  
Zero perception/vision tokens (`T_pv = 0`) on standard flows, L3 TOCTOU & Z-order click safety, local `<canvas>` OCR, and speculative multi-step execution — built with **zero external Rust crate bloat** in the MCP/CDP/L1-L3 layers.

---

## Why H4 / H5?

Most browser agents stream full-page screenshots or massive DOM dumps on every turn, burning tokens while still misclicking when popups, overlays, or layout shifts appear between observation and action (**TOCTOU**).

H4/H5 replaces screenshot-heavy perception loops with a 4-layer local Rust + DirectML pipeline:

| Layer | Responsibility | Key Mechanism |
|---|---|---|
| **L1 Tap** | Sub-millisecond frame & DOM capture | Win32 `PrintWindow` window-scoped 60Hz push daemon + 64×64 tile dirty-rect scanner |
| **L2 Cache & Compact DSL** | Token-minimal observation | True `delta` diffing (`added` / `mutated` / `removed_ref_ids`) + Compact DSL (`r1 btn "Submit" @120,340`) |
| **L3 Pre-Action Safety Gate** | Sub-16ms click verification | Target-centric SSIM + perimeter ring diff + live Z-order check piercing Shadow DOM & same-origin `<iframe>` + layout-shift **auto-retarget** |
| **L4 Local Vision (DirectML)** | Non-DOM / `<canvas>` grounding | Background async-warmed ONNX Runtime (`PP-OCRv4` DBNet + CTC Rec + YOLO/contrast proposer) — **0 vision tokens** sent to the LLM |
| **H5 Macro Reflex Engine** | Zero-roundtrip multi-step plans | `h4_execute_plan` runs `[navigate → wait_for → click_text → type → select → scroll]` locally in Rust in a single MCP tool call |

---

## Benchmarks (Same Model, Real Hardware)

### 1. Wave 5 End-to-End Agent Benchmark (24 Tasks: DOM, `<canvas>`, TOCTOU Traps, Dynamic SPAs)
Evaluated with the **same LLM** (`gemini-4-neon-medium`) on `NVIDIA GeForce RTX 3060` (`DmlExecutionProvider`):

| Harness | Success | TOCTOU Misclicks | Total Turns | Total Tokens | Wall Time | Screenshots Sent |
|---|---|---|---|---|---|---|
| **H5 (`h4-mcp`)** | **24 / 24 (100%)** | **0** | **57** (`-59.6%`) | **238,671** (`-46.0%`) | **574.0s** (`-21.1%`) | **5** (0 on Canvas Suite B) |
| `browser-use` | 24 / 24 | — | 141 | 442,349 | 727.5s | Every turn |

### 2. Core Hardware Microbenchmarks (`RTX 3060`, `e4_real_hardware_pilot_v3.json`)
| Metric | Screenshot-Verify Baseline (`B0`) | H4 Full (`T0`) |
|---|---|---|
| **Perception Tokens (`T_pv`)** | `652,136` visual | **`0`** |
| **TOCTOU Attack Injection Rate** | `33.3%` | **`0.0%`** |
| **Post-Action No-Op F1 & Latency** | `1.0` at `13,725.9 ms` | **`1.0` at `5.67 ms`** |
| **L1–L3 Gate Latency** | — | **`p50 ~11–13 ms`**, **`p99 4.58 ms`** (synthetic) |
| **L4 DirectML Latency** | — | **`p50 ~6–8 ms`**, **`p95 11.82 ms`** |

### 3. Real-World Speed & Hardening
- **One-shot YouTube playback (`h4_execute_plan`)**: `2.53s` end-to-end (`1.80s` YouTube page load + `0.72s` H5 total, `0` perception tokens).
- **Async ONNX Warmup**: `h4_attach` returns in `~146ms` instead of blocking `1.6s` on model load; `auto_launch: true` spawns Chrome automatically if port `9222` is closed.
- **Fuzz-Hardened**: Verified against 167 protocol fuzz cases (`0` panics, `0` crashes), 5 live Chrome Chaos suites (DOM bombs, 3-level Shadow DOM, same-origin `<iframe>`, sync/async JS dialogs, hover layout shifts, 60fps canvas), and 60/60 Rust workspace tests.

---

## 18 MCP Tools (`h4-subframe-ui`)

- **Session & Navigation**: `h4_attach`, `h4_navigate`, `h4_tabs`, `h4_wait_for`, `h4_handle_dialog`, `h4_stats`
- **Observation & Reading**: `h4_observe` (`compact`/`json`, `full`/`delta`, Shadow DOM + OOPIF + `<canvas>` L4), `h4_read_text`, `h4_escalate_screenshot`
- **L3-Verified Interaction**: `h4_atomic_click`, `h4_type`, `h4_select_option`, `h4_hover`, `h4_scroll`, `h4_hotkey`, `h4_upload_file`, `h4_verify_transition`
- **Speculative Macro Reflex**: `h4_execute_plan` (`navigate`, `wait_for`, `click_text`, `click`, `type`, `select`, `scroll`, `hotkey`, `await_visual_change`)

---

## Quickstart (Windows + DirectML)

1. **Fetch DirectML runtime & ONNX models** into `models/`:
   ```powershell
   python scripts/fetch_models.py
   ```

2. **Build the Rust MCP server (`h4-mcp.exe`)**:
   ```powershell
   cargo build --release -p h4_mcp
   ```

3. **Add to your MCP client config** (Antigravity / Claude Desktop / Cursor):
   ```json
   {
     "mcpServers": {
       "h4-subframe-ui": {
         "command": "C:/cargo_target/h4-ui-fabric/release/h4-mcp.exe",
         "args": [],
         "env": {
           "H4_MODELS_DIR": "C:/path/to/H4/models"
         }
       }
     }
   }
   ```
   *(Or run `powershell -ExecutionPolicy Bypass -File scripts/install_antigravity_mcp.ps1 -Scope Global`.)*

4. **Run Chrome with CDP enabled** (or let `h4_attach(auto_launch=true)` launch it for you):
   ```powershell
   chrome.exe --remote-debugging-port=9222 --user-data-dir="C:\temp\h4_profile"
   ```

---

## Python Playwright & `browser-use` Bridges

```powershell
pip install -e . --no-build-isolation
```

```python
from playwright.sync_api import sync_playwright
from h4_ui_fabric import H4PlaywrightBridge

with sync_playwright() as p:
    browser = p.chromium.connect_over_cdp("http://127.0.0.1:9222")
    page = browser.contexts[0].pages[0]

    with H4PlaywrightBridge(page, cdp_url="http://127.0.0.1:9222") as h4:
        obs = h4.observe(mode="delta", include_canvas=True)
        res = h4.atomic_click(ref_id="r1", verify_transition=True)
        print(res, h4.stats())
```

## Workspace Tests

```powershell
cargo test --workspace
```

All 60 workspace tests (contracts, L1 tap, L2/L3 gate, L4 DirectML vision, and MCP stdio integration) pass out of the box.
