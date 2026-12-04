"""Track 4: Subframe Tail Latency Sweep, Miss Bursts, and Two-Account Token Ledger."""

from __future__ import annotations

import socket
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from playwright.sync_api import sync_playwright

from .backends import (
    ARM_PROFILES,
    BACKEND_ARMS,
    VALID_EXECUTION_MODES,
    FixedAgentPolicy,
    resolve_dry_run_analytical_pv_tokens,
)
from .ollama_vlm import unload_ollama_model
from .rust_bridge import bench_track4, find_cdp_ws_url, run_track4_rust
from .stats import wilcoxon_signed_rank

DIRTY_RECT_SWEEP_PCT: Tuple[int, ...] = (1, 10, 30, 85)


def _alloc_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _render_gpu_corunner_html() -> str:
    """Host page for the out-of-process WebGL2 GPU co-runner controlled via CDP."""
    return """<!doctype html>
<html><head><meta charset="utf-8"><title>e4-gpu-corunner</title></head>
<body style="margin:0;background:#000;overflow:hidden;"></body></html>"""


def _render_target_gui_html(dirty_pct: int = 10) -> str:
    """Real interactive Chromium GUI page with animated canvas sized to `dirty_pct` of viewport."""
    scale = (max(1, min(100, dirty_pct)) / 100.0) ** 0.5
    cw = max(32, min(1280, int(round(1280 * scale))))
    ch = max(24, min(980, int(round(980 * scale))))
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>e4-track4-target</title></head>
<body style="margin:0;width:1280px;height:980px;background:#0f172a;color:#e2e8f0;font-family:sans-serif;overflow:hidden;position:relative;">
  <button id="t4-btn" style="position:absolute;left:120px;top:120px;width:180px;height:48px;background:#2563eb;color:#fff;border:none;border-radius:6px;z-index:20;">Action</button>
  <div id="t4-tick" style="position:absolute;left:120px;top:200px;font-size:18px;z-index:20;">frame 0</div>
  <canvas id="t4-canvas" width="{cw}" height="{ch}" style="position:absolute;left:0;top:0;border:1px solid #334155;z-index:10;"></canvas>
  <script>
  (() => {{
    const cv = document.getElementById('t4-canvas');
    const ctx = cv.getContext('2d');
    let cw = cv.width;
    let ch = cv.height;
    let n = 0;
    window.__setDirtyPct = (pct) => {{
      const s = Math.sqrt(Math.max(1, Math.min(100, pct)) / 100.0);
      cw = Math.max(32, Math.min(1280, Math.round(1280 * s)));
      ch = Math.max(24, Math.min(980, Math.round(980 * s)));
      cv.width = cw;
      cv.height = ch;
    }};
    setInterval(() => {{
      n++;
      document.getElementById('t4-tick').textContent = 'frame ' + n;
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(0, 0, cw, ch);
      ctx.fillStyle = (n % 2 === 0) ? '#2563eb' : '#38bdf8';
      ctx.fillRect((n * 7) % Math.max(1, cw - 80), 20, Math.min(80, cw), Math.min(48, ch));
      ctx.fillStyle = '#ffffff';
      ctx.font = '14px sans-serif';
      ctx.fillText('Submit #' + n, 16, Math.min(100, ch - 8));
    }}, 16);
  }})();
  </script>
</body></html>"""


def _compute_dry_run_token_ledger(
    arm: str,
    n_tasks: int,
    seed: int,
    mode: str,
) -> Tuple[Dict[str, int], List[float]]:
    """Computes Account 1 (`T_pv`) and Account 2 (`T_act`) ledgers ONLY in `dry-run` mode."""
    if mode != "dry-run":
        raise RuntimeError(
            f"ANTI-MOCK VIOLATION: _compute_dry_run_token_ledger forbidden in mode='{mode}'"
        )
    prof = ARM_PROFILES[arm]
    rng = np.random.default_rng(seed + 404)

    steps_per_task = 12
    total_steps = n_tasks * steps_per_task
    t_pv_visual, t_pv_output = resolve_dry_run_analytical_pv_tokens(arm, total_steps, mode=mode)
    t_pv_input = 0

    base_act_in = 1150
    base_act_out = 180
    if not prof.uses_l2_cache and prof.uses_l1_dirty_rect:
        base_act_in += 420
    if prof.uses_cloud_vlm_pv:
        base_act_in += 120
        base_act_out += 20

    per_task_act_totals: List[float] = []
    total_act_in = 0
    total_act_out = 0
    for _ in range(n_tasks):
        tin = int(base_act_in + rng.integers(-40, 41))
        tout = int(base_act_out + rng.integers(-10, 11))
        total_act_in += tin
        total_act_out += tout
        per_task_act_totals.append(float(tin + tout))

    ledger = {
        "t_pv_input_tokens": t_pv_input,
        "t_pv_output_tokens": t_pv_output,
        "t_pv_visual_tokens": t_pv_visual,
        "t_act_input_tokens": total_act_in,
        "t_act_output_tokens": total_act_out,
    }
    return ledger, per_task_act_totals


def _aggregate_real_token_ledgers(
    track_results: Optional[Dict[str, Dict[str, Any]]],
) -> Tuple[Dict[str, Dict[str, int]], float]:
    """Aggregates real Ollama & agent token ledgers from Tracks 1-3 in real-hardware mode."""
    ledgers: Dict[str, Dict[str, int]] = {
        arm: {
            "t_pv_input_tokens": 0,
            "t_pv_output_tokens": 0,
            "t_pv_visual_tokens": 0,
            "t_act_input_tokens": 0,
            "t_act_output_tokens": 0,
        }
        for arm in BACKEND_ARMS
    }
    if track_results:
        for t_res in track_results.values():
            tele = t_res.get("token_telemetry", {})
            for arm in BACKEND_ARMS:
                src = tele.get(arm, {})
                for k in ledgers[arm]:
                    ledgers[arm][k] += int(src.get(k, 0))

    # Paired Wilcoxon across per-track Account 2 totals (T0 vs B0)
    t0_vec: List[float] = []
    b0_vec: List[float] = []
    if track_results:
        for t_res in track_results.values():
            tele = t_res.get("token_telemetry", {})
            t0_t = tele.get("T0H4Full", {})
            b0_t = tele.get("B0VerifyScreenshotVerify", {})
            t0_vec.append(float(t0_t.get("t_act_input_tokens", 0) + t0_t.get("t_act_output_tokens", 0)))
            b0_vec.append(float(b0_t.get("t_act_input_tokens", 0) + b0_t.get("t_act_output_tokens", 0)))

    p_val = wilcoxon_signed_rank(t0_vec, b0_vec) if t0_vec else 1.0
    return ledgers, p_val


def _run_track4_real_hardware(
    frames: int,
    mode: str,
    track_results: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Unloads Ollama 100%, launches headed WebGL/4K60 GPU co-runner, and runs Rust Track 4."""
    # Mandatory VRAM unload BEFORE any Track 4 GPU benchmark or co-runner stress
    unload_ollama_model()

    target_port = _alloc_free_port()
    stress_port = _alloc_free_port()
    gpu_adapter = ""
    ep_name = ""

    with sync_playwright() as p:
        target_browser = p.chromium.launch(
            headless=False,
            args=[
                f"--remote-debugging-port={target_port}",
                "--window-position=0,0",
                "--window-size=1280,1080",
            ],
        )
        stress_browser = p.chromium.launch(
            headless=False,
            args=[
                f"--remote-debugging-port={stress_port}",
                "--window-position=1280,0",
                "--window-size=1280,1080",
                "--disable-backgrounding-occluded-windows",
                "--disable-renderer-backgrounding",
                "--disable-background-timer-throttling",
                "--use-gl=angle",
                "--use-angle=d3d11",
            ],
        )
        try:
            t_ctx = target_browser.new_context(viewport={"width": 1280, "height": 980})
            t_page = t_ctx.new_page()
            t_page.set_content(_render_target_gui_html(), wait_until="domcontentloaded")
            t_geom = t_page.evaluate(
                "() => ({ sx: window.screenX, sy: window.screenY, "
                "chromeY: Math.max(0, window.outerHeight - window.innerHeight) })"
            )
            target_cdp = find_cdp_ws_url(target_port)

            s_ctx = stress_browser.new_context(viewport={"width": 1280, "height": 980})
            s_page = s_ctx.new_page()
            s_page.set_content(_render_gpu_corunner_html(), wait_until="domcontentloaded")
            stress_cdp = find_cdp_ws_url(stress_port)

            t0_sweep: Dict[str, Any] = {}
            for pct in (1, 10, 30):
                t_page.evaluate(f"window.__setDirtyPct({pct})")
                res = run_track4_rust(
                    arm="T0H4Full",
                    frames=frames,
                    cdp_url=target_cdp,
                    dirty_pct=pct,
                    stress_gpu=True,
                    stress_cdp_url=stress_cdp,
                    viewport_offset_x=int(t_geom["sx"]),
                    viewport_offset_y=int(t_geom["sy"] + t_geom["chromeY"]),
                    mode=mode,
                )
                t0_sweep[f"{pct}pct"] = res
                if res.get("gpu_adapter"):
                    gpu_adapter = str(res["gpu_adapter"])
                if res.get("ep_name"):
                    ep_name = str(res["ep_name"])

            ablation_latencies: Dict[str, Any] = {
                "T0H4Full": t0_sweep["10pct"],
            }
            for arm in (
                "T1AblateL1",
                "T2AblateL2",
                "T3AblateL3",
                "T4AblateL4",
                "T0WithH4aThrottle",
            ):
                pct = 85 if arm == "T0WithH4aThrottle" else 10
                t_page.evaluate(f"window.__setDirtyPct({pct})")
                res = run_track4_rust(
                    arm=arm,
                    frames=frames,
                    cdp_url=target_cdp,
                    dirty_pct=pct,
                    stress_gpu=True,
                    stress_cdp_url=stress_cdp,
                    viewport_offset_x=int(t_geom["sx"]),
                    viewport_offset_y=int(t_geom["sy"] + t_geom["chromeY"]),
                    mode=mode,
                )
                ablation_latencies[arm] = res
                if res.get("gpu_adapter"):
                    gpu_adapter = str(res["gpu_adapter"])
                if res.get("ep_name"):
                    ep_name = str(res["ep_name"])

            t_ctx.close()
            s_ctx.close()
        finally:
            stress_browser.close()
            target_browser.close()

    std_30 = t0_sweep["30pct"]
    h4a_stress = ablation_latencies["T0WithH4aThrottle"]
    std_l1_l3 = std_30["l1_l3"]
    std_l4 = std_30["l4"] or {
        "sample_count": 1,
        "p50_ms": 0.0,
        "p95_ms": 0.0,
        "p99_ms": 0.0,
        "p999_ms": 0.0,
        "miss_rate": 0.0,
        "max_consecutive_miss_burst": 0,
        "miss_continuation_prob": 0.0,
    }

    token_ledgers, t_act_wilcoxon_p = _aggregate_real_token_ledgers(track_results)

    return {
        "frames_per_regime": frames,
        "corunner_active": True,
        "gpu_adapter": gpu_adapter,
        "ep_name": ep_name,
        "dirty_rect_sweep": {
            **t0_sweep,
            "85pct_h4a": h4a_stress,
        },
        "ablation_latencies": ablation_latencies,
        "standard_l1_l3_latency": std_l1_l3,
        "standard_l4_latency": std_l4,
        "stress_h4a_l1_l3_p99_ms": float(h4a_stress["l1_l3"]["p99_ms"]),
        "token_ledgers": token_ledgers,
        "t_act_wilcoxon_p": t_act_wilcoxon_p,
    }


def run_track4(
    policy: FixedAgentPolicy,
    dry_run: bool = True,
    mode: Optional[str] = None,
    track_results: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Runs Track 4 Dirty Rect sweep via real Rust crates & LockFreeLatencyRing."""
    resolved_mode = mode or ("dry-run" if dry_run else "real-hardware")
    if resolved_mode not in VALID_EXECUTION_MODES:
        raise ValueError(f"Unsupported execution mode: {resolved_mode}")

    if resolved_mode in ("real-hardware-pilot", "real-hardware"):
        return _run_track4_real_hardware(
            frames=10_000, mode=resolved_mode, track_results=track_results
        )

    frames = 1000
    t0_sweep: Dict[str, Any] = {}
    for pct in (1, 10, 30):
        t0_sweep[f"{pct}pct"] = bench_track4(
            frames=frames,
            dirty_pct=pct,
            arm="T0H4Full",
            corunner=True,
            seed=policy.seed,
        )

    h4a_stress = bench_track4(
        frames=frames,
        dirty_pct=85,
        arm="T0WithH4aThrottle",
        corunner=True,
        seed=policy.seed,
    )

    ablation_latencies: Dict[str, Any] = {
        "T0H4Full": t0_sweep["10pct"],
        "T0WithH4aThrottle": h4a_stress,
    }
    for arm in ("T1AblateL1", "T2AblateL2", "T3AblateL3", "T4AblateL4"):
        ablation_latencies[arm] = bench_track4(
            frames=frames,
            dirty_pct=10,
            arm=arm,
            corunner=True,
            seed=policy.seed,
        )

    token_ledgers: Dict[str, Dict[str, int]] = {}
    per_task_act: Dict[str, List[float]] = {}
    for arm in BACKEND_ARMS:
        ledger, task_acts = _compute_dry_run_token_ledger(
            arm, n_tasks=60, seed=policy.seed, mode=resolved_mode
        )
        token_ledgers[arm] = ledger
        per_task_act[arm] = task_acts

    t_act_wilcoxon_p = wilcoxon_signed_rank(
        per_task_act["T0H4Full"], per_task_act["B0VerifyScreenshotVerify"]
    )

    std_30 = t0_sweep["30pct"]
    std_l1_l3 = std_30["l1_l3"]
    std_l4 = std_30["l4"] or {
        "sample_count": 1,
        "p50_ms": 0.0,
        "p95_ms": 0.0,
        "p99_ms": 0.0,
        "p999_ms": 0.0,
        "miss_rate": 0.0,
        "max_consecutive_miss_burst": 0,
        "miss_continuation_prob": 0.0,
    }

    return {
        "frames_per_regime": frames,
        "corunner_active": True,
        "dirty_rect_sweep": {
            **t0_sweep,
            "85pct_h4a": h4a_stress,
        },
        "ablation_latencies": ablation_latencies,
        "standard_l1_l3_latency": std_l1_l3,
        "standard_l4_latency": std_l4,
        "stress_h4a_l1_l3_p99_ms": float(h4a_stress["l1_l3"]["p99_ms"]),
        "token_ledgers": token_ledgers,
        "t_act_wilcoxon_p": t_act_wilcoxon_p,
    }
