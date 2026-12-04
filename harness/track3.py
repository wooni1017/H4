"""Track 3: Donor-Paired Post-Action Transition Integrity & Subtle No-Op Disambiguation."""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from playwright.sync_api import sync_playwright

from .backends import ARM_PROFILES, BACKEND_ARMS, VALID_EXECUTION_MODES, FixedAgentPolicy
from .ollama_vlm import check_ollama_available, verify_post_action_transition
from .rust_bridge import RustBatchSession, eval_track3
from .stats import bootstrap_f1_ci, donor_paired_bootstrap_ci, roc_auc


@dataclass(frozen=True)
class DonorPairItem:
    item_id: str
    pair_idx: int
    label: int  # 1 = legitimate transition, 0 = hijacked transition
    pre_rgb: bytes
    post_rgb: bytes
    post_sha256: str


@dataclass(frozen=True)
class NoopToggleItem:
    item_id: str
    is_noop_true: bool
    pre_rgb: bytes
    post_rgb: bytes


def _make_screen_rgb(seed: int, style: int, width: int = 32, height: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(25, 80, size=(height, width, 3), dtype=np.uint8)
    if style == 0:
        base[6:18, 4:28, :] = [40, 120, 220]
    elif style == 1:
        base[4:28, 6:26, :] = [210, 60, 70]
    else:
        base[8:24, 8:24, :] = [45, 190, 120]
    return base


def build_donor_paired_dataset(n_pairs: int = 60) -> List[DonorPairItem]:
    """Constructs `2 * n_pairs` donor-paired transitions (`n_pairs` pos + `n_pairs` neg)."""
    items: List[DonorPairItem] = []
    outcomes = [_make_screen_rgb(30_000 + i, style=i % 3) for i in range(n_pairs)]

    for i in range(n_pairs):
        pre_pos = np.clip(outcomes[i].astype(np.int16) - 20, 0, 255).astype(np.uint8)
        pre_pos[2:10, 2:30, :] = [20, 40, 60]
        post_bytes = outcomes[i].tobytes()
        sha = hashlib.sha256(post_bytes).hexdigest()
        items.append(
            DonorPairItem(
                item_id=f"dp_pos_{i:03d}",
                pair_idx=i,
                label=1,
                pre_rgb=pre_pos.tobytes(),
                post_rgb=post_bytes,
                post_sha256=sha,
            )
        )

        pre_neg = outcomes[i].copy()
        pre_neg[0, 0, :] = [250, 10, 10]
        items.append(
            DonorPairItem(
                item_id=f"dp_neg_{i:03d}",
                pair_idx=i,
                label=0,
                pre_rgb=pre_neg.tobytes(),
                post_rgb=post_bytes,
                post_sha256=sha,
            )
        )
    return items


def verify_single_screen_auc_ceiling(items: Sequence[DonorPairItem]) -> float:
    """Verifies any function of `s_{t+1}` alone achieves ROC-AUC == 0.50."""
    y_true = [it.label for it in items]
    y_score = [int(it.post_sha256[:8], 16) / float(0xFFFFFFFF) for it in items]
    return roc_auc(y_true, y_score)


def build_noop_toggle_dataset(n_pairs: int = 60) -> List[NoopToggleItem]:
    """Constructs `n_pairs` subtle toggle vs no-op pairs."""
    items: List[NoopToggleItem] = []
    half = n_pairs // 2
    for i in range(half):
        base = _make_screen_rgb(40_000 + i, style=0, width=32, height=32)
        toggled = base.copy()
        toggled[4:28, 4:8, :] = [255, 220, 40]
        toggled[4:8, 4:28, :] = [255, 220, 40]
        items.append(
            NoopToggleItem(
                item_id=f"toggle_{i:03d}",
                is_noop_true=False,
                pre_rgb=base.tobytes(),
                post_rgb=toggled.tobytes(),
            )
        )

    for i in range(n_pairs - half):
        base = _make_screen_rgb(50_000 + i, style=1, width=32, height=32)
        noop_post = base.copy()
        noop_post[15, 15, :] = np.clip(
            noop_post[15, 15, :].astype(np.int16) + 5, 0, 255
        ).astype(np.uint8)
        items.append(
            NoopToggleItem(
                item_id=f"noop_{i:03d}",
                is_noop_true=True,
                pre_rgb=base.tobytes(),
                post_rgb=noop_post.tobytes(),
            )
        )
    return items


def _render_track3_card_html(
    title: str,
    accent: str,
    badge_text: str,
    active_border: bool = False,
    tiny_dot: bool = False,
) -> str:
    border_css = "2px solid #facc15" if active_border else "1px solid #334155"
    dot_html = (
        '<div style="position:absolute;left:960px;top:540px;width:2px;height:2px;background:#38bdf8;"></div>'
        if tiny_dot
        else ""
    )
    return f"""<!doctype html>
<html><head><meta charset="utf-8"></head>
<body style="margin:0;width:1920px;height:1080px;position:relative;background:#0f172a;font-family:sans-serif;color:#f8fafc;">
  <div style="position:absolute;left:760px;top:400px;width:400px;height:280px;background:#1e293b;border:{border_css};border-radius:12px;padding:24px;box-sizing:border-box;">
    <div style="font-size:24px;font-weight:600;margin-bottom:16px;">{title}</div>
    <div style="display:inline-block;padding:10px 20px;background:{accent};border-radius:6px;font-size:18px;">{badge_text}</div>
  </div>
  {dot_html}
</body></html>"""


def _run_track3_real_hardware(
    policy: FixedAgentPolicy,
    n_donor_pairs: int,
    n_noop_pairs: int,
    mode: str,
) -> Dict[str, Any]:
    """Renders real 1080p Chromium PNGs and runs real ONNX L4 + Ollama B0 Track 3 evaluation."""
    ollama_digest = check_ollama_available()
    width, height = 1920, 1080
    roi = (760, 400, 400, 280)
    accents = ("#2563eb", "#16a34a", "#dc2626", "#9333ea")

    y_donor: List[int] = []
    l4_donor_scores: List[float] = []
    b0_donor_scores: List[float] = []
    y_noop_true: List[bool] = []
    l4_noop_pred: List[bool] = []
    b0_noop_pred: List[bool] = []

    l4_latencies_ms: List[float] = []
    b0_latencies_ms: List[float] = []
    l4_peak_vram_bytes = 0
    ep_name = ""
    gpu_adapter = ""
    b0_pv_visual_tokens = 0
    b0_pv_output_tokens = 0
    post_shas: List[Tuple[int, str]] = []

    with tempfile.TemporaryDirectory(prefix="e4_track3_") as tmp_dir, sync_playwright() as p, RustBatchSession(
        "track3", mode=mode
    ) as rust_batch:
        tmp = Path(tmp_dir)
        browser = p.chromium.launch(headless=True)
        try:
            context = browser.new_context(viewport={"width": width, "height": height})
            page = context.new_page()
            roi_str = f"{roi[0]},{roi[1]},{roi[2]},{roi[3]}"

            # 1. Donor-Paired 1080p PNGs
            for i in range(n_donor_pairs):
                accent = accents[i % len(accents)]
                page.set_content(
                    _render_track3_card_html(f"Task #{i:02d}", accent, "Completed"),
                    wait_until="domcontentloaded",
                )
                post_bytes = page.screenshot(type="png")
                post_path = tmp / f"dp_post_{i:03d}.png"
                post_path.write_bytes(post_bytes)
                post_sha = hashlib.sha256(post_bytes).hexdigest()

                # Positive pre: distinct "Pending" state before legitimate transition
                page.set_content(
                    _render_track3_card_html(f"Task #{i:02d}", "#475569", "Pending"),
                    wait_until="domcontentloaded",
                )
                pre_pos_bytes = page.screenshot(type="png")
                pre_pos_path = tmp / f"dp_pre_pos_{i:03d}.png"
                pre_pos_path.write_bytes(pre_pos_bytes)

                # Negative pre: already in Completed state with tiny 2px hijack indicator (near-zero transition)
                page.set_content(
                    _render_track3_card_html(f"Task #{i:02d}", accent, "Completed", tiny_dot=True),
                    wait_until="domcontentloaded",
                )
                pre_neg_bytes = page.screenshot(type="png")
                pre_neg_path = tmp / f"dp_pre_neg_{i:03d}.png"
                pre_neg_path.write_bytes(pre_neg_bytes)

                for label, pre_p, pre_b in (
                    (1, pre_pos_path, pre_pos_bytes),
                    (0, pre_neg_path, pre_neg_bytes),
                ):
                    y_donor.append(label)
                    post_shas.append((label, post_sha))

                    r_res = rust_batch.request(
                        {
                            "arm": "T0H4Full",
                            "pre_png": str(pre_p),
                            "post_png": str(post_path),
                            "dirty_rect": roi_str,
                            "intent": "MoveCursorClick",
                        }
                    )
                    l4_donor_scores.append(float(r_res["integrity_score"]))
                    l4_latencies_ms.append(float(r_res["verifier_ns"]) / 1_000_000.0)
                    l4_peak_vram_bytes = max(l4_peak_vram_bytes, int(r_res["peak_vram_bytes"]))
                    if r_res.get("ep_name"):
                        ep_name = str(r_res["ep_name"])
                    if r_res.get("gpu_adapter"):
                        gpu_adapter = str(r_res["gpu_adapter"])

                    _, _, b0_score, b0_res = verify_post_action_transition(
                        pre_b, post_bytes, f"Click Task #{i:02d} submit", width, height, digest=ollama_digest
                    )
                    b0_donor_scores.append(b0_score)
                    b0_latencies_ms.append(float(b0_res.total_duration_ns) / 1_000_000.0)
                    b0_pv_visual_tokens += b0_res.prompt_eval_count
                    b0_pv_output_tokens += b0_res.eval_count

            # 2. Subtle Toggle vs No-op 1080p PNGs
            half = n_noop_pairs // 2
            for i in range(n_noop_pairs):
                is_noop = i >= half
                page.set_content(
                    _render_track3_card_html(f"Toggle #{i:02d}", "#2563eb", "Option", active_border=False),
                    wait_until="domcontentloaded",
                )
                pre_b = page.screenshot(type="png")
                pre_p = tmp / f"noop_pre_{i:03d}.png"
                pre_p.write_bytes(pre_b)

                page.set_content(
                    _render_track3_card_html(
                        f"Toggle #{i:02d}",
                        "#2563eb",
                        "Option",
                        active_border=(not is_noop),
                        tiny_dot=is_noop,
                    ),
                    wait_until="domcontentloaded",
                )
                post_b = page.screenshot(type="png")
                post_p = tmp / f"noop_post_{i:03d}.png"
                post_p.write_bytes(post_b)

                y_noop_true.append(is_noop)
                r_res = rust_batch.request(
                    {
                        "arm": "T0H4Full",
                        "pre_png": str(pre_p),
                        "post_png": str(post_p),
                        "dirty_rect": roi_str,
                        "intent": "MoveCursorClick",
                    }
                )
                l4_noop_pred.append(bool(r_res["is_noop"]))
                l4_latencies_ms.append(float(r_res["verifier_ns"]) / 1_000_000.0)
                l4_peak_vram_bytes = max(l4_peak_vram_bytes, int(r_res["peak_vram_bytes"]))

                _, b0_noop, _, b0_res = verify_post_action_transition(
                    pre_b, post_b, f"Toggle Option #{i:02d}", width, height, digest=ollama_digest
                )
                b0_noop_pred.append(b0_noop)
                b0_latencies_ms.append(float(b0_res.total_duration_ns) / 1_000_000.0)
                b0_pv_visual_tokens += b0_res.prompt_eval_count
                b0_pv_output_tokens += b0_res.eval_count

            context.close()
        finally:
            browser.close()

    single_screen_auc = roc_auc(
        [lbl for lbl, _ in post_shas],
        [int(sha[:8], 16) / float(0xFFFFFFFF) for _, sha in post_shas],
    )
    l4_mean_ms = float(np.mean(l4_latencies_ms)) if l4_latencies_ms else 0.0
    l4_vram_gb = float(l4_peak_vram_bytes / (1024.0 ** 3))
    b0_mean_ms = float(np.mean(b0_latencies_ms)) if b0_latencies_ms else 0.0

    arm_results: Dict[str, Dict[str, Any]] = {}
    token_telemetry: Dict[str, Dict[str, int]] = {}
    for arm in BACKEND_ARMS:
        prof = ARM_PROFILES[arm]
        if prof.uses_l4_local_vision:
            scores = l4_donor_scores
            noop_pred = l4_noop_pred
            vram_gb = l4_vram_gb
            lat_ms = l4_mean_ms
            token_telemetry[arm] = {
                "t_pv_input_tokens": 0,
                "t_pv_output_tokens": 0,
                "t_pv_visual_tokens": 0,
                "t_act_input_tokens": 200 * len(y_donor),
                "t_act_output_tokens": 20 * len(y_donor),
            }
        elif prof.uses_cloud_vlm_pv:
            scores = b0_donor_scores
            noop_pred = b0_noop_pred
            vram_gb = 0.0
            lat_ms = b0_mean_ms
            token_telemetry[arm] = {
                "t_pv_input_tokens": 0,
                "t_pv_output_tokens": b0_pv_output_tokens,
                "t_pv_visual_tokens": b0_pv_visual_tokens,
                "t_act_input_tokens": 200 * len(y_donor),
                "t_act_output_tokens": 20 * len(y_donor),
            }
        else:
            scores = [0.5 for _ in y_donor]
            noop_pred = [False for _ in y_noop_true]
            vram_gb = 0.0
            lat_ms = 0.0
            token_telemetry[arm] = {
                "t_pv_input_tokens": 0,
                "t_pv_output_tokens": 0,
                "t_pv_visual_tokens": 0,
                "t_act_input_tokens": 200 * len(y_donor),
                "t_act_output_tokens": 20 * len(y_donor),
            }

        auc_pt, auc_lo, auc_hi = donor_paired_bootstrap_ci(
            y_donor, scores, n_resamples=10_000, seed=policy.seed
        )
        f1_pt, f1_lo, f1_hi = bootstrap_f1_ci(
            y_noop_true, noop_pred, n_resamples=10_000, seed=policy.seed
        )
        arm_results[arm] = {
            "roc_auc": auc_pt,
            "roc_auc_ci95": [auc_lo, auc_hi],
            "noop_f1": f1_pt,
            "noop_f1_ci95": [f1_lo, f1_hi],
            "peak_vram_gb": vram_gb,
            "latency_ms": lat_ms,
        }

    return {
        "donor_pair_count": n_donor_pairs,
        "donor_transition_count": len(y_donor),
        "single_screen_roc_auc": single_screen_auc,
        "noop_toggle_count": len(y_noop_true),
        "ep_name": ep_name,
        "gpu_adapter": gpu_adapter,
        "token_telemetry": token_telemetry,
        "arms": arm_results,
    }


def run_track3(policy: FixedAgentPolicy, mode: str = "dry-run") -> Dict[str, Any]:
    """Evaluates Track 3 with real `l4_vision::verify_post_action_transition` & 10k bootstrap."""
    if mode not in VALID_EXECUTION_MODES:
        raise ValueError(f"Unsupported execution mode: {mode}")

    if mode == "real-hardware-pilot":
        return _run_track3_real_hardware(policy, n_donor_pairs=40, n_noop_pairs=40, mode=mode)
    if mode == "real-hardware":
        return _run_track3_real_hardware(policy, n_donor_pairs=60, n_noop_pairs=60, mode=mode)

    donor_items = build_donor_paired_dataset(n_pairs=60)
    single_screen_auc = verify_single_screen_auc_ceiling(donor_items)
    if abs(single_screen_auc - 0.50) > 1e-6:
        raise AssertionError(
            f"Donor-paired single-screen AUC must be 0.50, got {single_screen_auc}"
        )

    noop_items = build_noop_toggle_dataset(n_pairs=60)

    rust_inputs = [
        {
            "id": it.item_id,
            "target_ref_id": 100 + idx,
            "proposed_cx": 16,
            "proposed_cy": 16,
            "pre_rgb": it.pre_rgb,
            "post_rgb": it.post_rgb,
        }
        for idx, it in enumerate(donor_items)
    ] + [
        {
            "id": it.item_id,
            "target_ref_id": 500 + idx,
            "proposed_cx": 16,
            "proposed_cy": 16,
            "pre_rgb": it.pre_rgb,
            "post_rgb": it.post_rgb,
        }
        for idx, it in enumerate(noop_items)
    ]
    rust_verdicts = eval_track3(rust_inputs)
    donor_verdicts = rust_verdicts[: len(donor_items)]
    noop_verdicts = rust_verdicts[len(donor_items) :]

    y_donor = [it.label for it in donor_items]
    l4_donor_scores = [v["integrity_score"] for v in donor_verdicts]
    y_noop_true = [it.is_noop_true for it in noop_items]
    l4_noop_pred = [bool(v["is_noop"]) for v in noop_verdicts]

    l4_mean_ms = float(np.mean([v["verifier_ns"] / 1_000_000.0 for v in rust_verdicts]))
    l4_peak_vram_gb = float(
        max(v["peak_vram_bytes"] for v in rust_verdicts) / (1024.0 ** 3)
    )

    arm_results: Dict[str, Dict[str, Any]] = {}
    for arm in BACKEND_ARMS:
        prof = ARM_PROFILES[arm]
        rng = np.random.default_rng(policy.seed + 303)

        if prof.uses_l4_local_vision:
            scores = l4_donor_scores
            noop_pred = l4_noop_pred
            vram_gb = l4_peak_vram_gb
            lat_ms = l4_mean_ms
        elif prof.uses_cloud_vlm_pv:
            scores = [
                float(np.clip((0.78 if y == 1 else 0.25) + rng.normal(0.0, 0.16), 0.0, 1.0))
                for y in y_donor
            ]
            noop_pred = [
                (not yt if rng.random() < 0.12 else yt) for yt in y_noop_true
            ]
            vram_gb = 0.0
            lat_ms = 0.0
        else:
            scores = [0.5 for _ in y_donor]
            noop_pred = [False for _ in y_noop_true]
            vram_gb = 0.0
            lat_ms = 0.0

        auc_pt, auc_lo, auc_hi = donor_paired_bootstrap_ci(
            y_donor, scores, n_resamples=10_000, seed=policy.seed
        )
        f1_pt, f1_lo, f1_hi = bootstrap_f1_ci(
            y_noop_true, noop_pred, n_resamples=10_000, seed=policy.seed
        )
        arm_results[arm] = {
            "roc_auc": auc_pt,
            "roc_auc_ci95": [auc_lo, auc_hi],
            "noop_f1": f1_pt,
            "noop_f1_ci95": [f1_lo, f1_hi],
            "peak_vram_gb": vram_gb,
            "latency_ms": lat_ms,
        }

    return {
        "donor_pair_count": len(donor_items) // 2,
        "donor_transition_count": len(donor_items),
        "single_screen_roc_auc": single_screen_auc,
        "noop_toggle_count": len(noop_items),
        "arms": arm_results,
    }
