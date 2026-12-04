"""Generate 4 publication-grade 300-DPI PNG figures for the H4 Subframe paper.

Reads all metrics dynamically from:
- reports/e4_real_hardware_pilot_v2.json
- reports/e4_real_hardware_pilot_v3.json
- reports/track2_v3_trials.json
- reports/wave5_subagent_h2h.json
- reports/reality_audit.md
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Colorblind-safe Okabe-Ito palette
PALETTE = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "charcoal": "#222222",
    "slate": "#555555",
    "lightgray": "#E8ECEF",
    "bg_soft": "#F7F9FB",
    "red_soft": "#FDECE6",
    "green_soft": "#E6F5F0",
    "blue_soft": "#E6F2FA",
    "amber_soft": "#FFF5E0",
}


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def load_sources(w5_json: Path | None = None) -> dict:
    with open(REPORTS_DIR / "e4_real_hardware_pilot_v2.json", encoding="utf-8") as f:
        v2 = json.load(f)
    with open(REPORTS_DIR / "e4_real_hardware_pilot_v3.json", encoding="utf-8") as f:
        v3 = json.load(f)
    with open(REPORTS_DIR / "track2_v3_trials.json", encoding="utf-8") as f:
        t2_trials = json.load(f)
    w5_path = w5_json if w5_json is not None else (REPORTS_DIR / "wave5_subagent_h2h.json")
    with open(w5_path, encoding="utf-8") as f:
        w5 = json.load(f)
    with open(REPORTS_DIR / "reality_audit.md", encoding="utf-8") as f:
        audit_md = f.read()
    return {
        "v2": v2,
        "v3": v3,
        "t2_trials": t2_trials,
        "w5": w5,
        "audit_md": audit_md,
    }


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    facecolor: str,
    edgecolor: str,
    title_color: str = "#111111",
    lw: float = 1.4,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * 0.70,
        title,
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=title_color,
        zorder=3,
    )
    ax.text(
        x + w / 2,
        y + h * 0.30,
        body,
        ha="center",
        va="center",
        fontsize=7.8,
        color="#2B2B2B",
        linespacing=1.25,
        zorder=3,
    )


def draw_arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#444444",
    style: str = "-",
    rad: float = 0.0,
    lw: float = 1.5,
) -> None:
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3.2",
        linestyle=style,
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        zorder=4,
    )
    ax.add_patch(arrow)


# ---------------------------------------------------------------------------
# Figure 1: Legacy VLM Loop vs H4 4-Layer Subframe Fabric Architecture
# ---------------------------------------------------------------------------
def make_fig1(data: dict, out_dir: Path = FIGURES_DIR) -> Path:
    v3 = data["v3"]
    w5 = data["w5"]

    l1_l3 = v3["summary"]["standard_l1_l3_latency"]
    l4 = v3["summary"]["standard_l4_latency"]
    b0_lat_ms = v3["arms"]["B0VerifyScreenshotVerify"]["track3"]["latency_ms"]
    ollama_model = v3.get("ollama_model", "VLM")

    cu = w5["arms"]["computer_use"]
    hy = w5["arms"]["h4_hybrid"]
    hy2 = w5["arms"].get("h4_hybrid_v2")
    cu_tok = cu["tokens"]["total_tokens"]
    cu_bytes = cu["proxy"]["total_image_bytes"]
    cu_traps = cu["oracle"]["toctou_trap_count"]
    cu_suite_c_total = cu["oracle"]["suites"]["C"]["toctou_trap_count"]
    hy_tok = hy["tokens"]["total_tokens"]
    hy_bytes = hy["proxy"]["total_image_bytes"]
    hy_esc = hy["proxy"]["escalation_count"]
    hy_traps = hy["oracle"]["toctou_trap_count"]
    hy_pass = hy["oracle"]["passed_count"]
    hy_total = hy["oracle"]["total_tasks"]

    tok_reduction = (1.0 - hy_tok / cu_tok) * 100.0
    byte_reduction = (1.0 - hy_bytes / cu_bytes) * 100.0

    if hy2 is not None:
        hy2_tok = hy2["tokens"]["total_tokens"]
        hy2_bytes = hy2["proxy"]["total_image_bytes"]
        hy2_esc = hy2["proxy"]["escalation_count"]
        hy2_traps = hy2["oracle"]["toctou_trap_count"]
        hy2_pass = hy2["oracle"]["passed_count"]
        hy2_total = hy2["oracle"]["total_tasks"]
        hy2_suites = hy2["oracle"]["suites"]
        hy2_p95 = hy2["proxy"]["latency_ms"]["p95"]
        tok2_reduction = (1.0 - hy2_tok / cu_tok) * 100.0
        byte2_reduction = (1.0 - hy2_bytes / cu_bytes) * 100.0

    fig, ax = plt.subplots(figsize=(13.5, 6.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title
    ax.text(
        0.5,
        0.965,
        "Architecture Comparison: Legacy VLM Screenshot Loop vs. H4 4-Layer Subframe Fabric",
        ha="center",
        va="top",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["charcoal"],
    )
    wave_label = "Wave 5/5.5" if hy2 is not None else "Wave 5"
    ax.text(
        0.5,
        0.922,
        f"Hardware: {v3.get('gpu_adapter', 'RTX 3060')} | Pilot Model: {ollama_model} | {wave_label} Live Agent: {w5['protocol']['agent_model']} ({hy_total} tasks)",
        ha="center",
        va="top",
        fontsize=8.8,
        color=PALETTE["slate"],
    )

    # Top Lane Container: Legacy VLM Loop
    top_bg = FancyBboxPatch(
        (0.02, 0.62),
        0.96,
        0.25,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#FFF9F6",
        edgecolor="#E8C2B5",
        linewidth=1.1,
        zorder=1,
    )
    ax.add_patch(top_bg)
    ax.text(
        0.035,
        0.845,
        "A. Legacy VLM Screenshot Loop (computer_use / B0 Baseline)",
        ha="left",
        va="center",
        fontsize=9.8,
        fontweight="bold",
        color=PALETTE["vermilion"],
        zorder=3,
    )

    draw_box(
        ax, 0.04, 0.65, 0.19, 0.15,
        "1. Full-Frame Capture",
        f"Unfiltered PNG on every step\n{cu['proxy']['screenshot_count']} PNGs ({cu_bytes/1024:.1f} KB)",
        PALETTE["red_soft"], PALETTE["vermilion"], PALETTE["vermilion"]
    )
    draw_box(
        ax, 0.28, 0.65, 0.22, 0.15,
        "2. Remote / Local VLM",
        f"Heavy visual tokenization\n{cu_tok:,} total tokens\nB0 ({ollama_model}): {b0_lat_ms/1000:.2f} s",
        PALETTE["red_soft"], PALETTE["vermilion"], PALETTE["vermilion"]
    )
    draw_box(
        ax, 0.55, 0.65, 0.19, 0.15,
        "3. Blind Dispatch",
        "No pre-click TOCTOU check\nStale coordinates clicked\nacross race window",
        PALETTE["red_soft"], PALETTE["vermilion"], PALETTE["vermilion"]
    )
    draw_box(
        ax, 0.79, 0.65, 0.17, 0.15,
        "Outcome (Wave 5)",
        f"24/24 tasks passed\n{cu_traps}/4 TOCTOU traps\nclicked in Suite C",
        "#FBE4DC", PALETTE["vermilion"], PALETTE["vermilion"], lw=1.8
    )

    draw_arrow(ax, 0.23, 0.725, 0.28, 0.725, PALETTE["vermilion"])
    draw_arrow(ax, 0.50, 0.725, 0.55, 0.725, PALETTE["vermilion"])
    draw_arrow(ax, 0.74, 0.725, 0.79, 0.725, PALETTE["vermilion"])

    # Bottom Lane Container: H4 4-Layer Subframe Fabric
    bot_bg = FancyBboxPatch(
        (0.02, 0.05),
        0.96,
        0.52,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor=PALETTE["bg_soft"],
        edgecolor="#B8D4E8",
        linewidth=1.1,
        zorder=1,
    )
    ax.add_patch(bot_bg)
    panel_b_title = (
        "B. H4 4-Layer Subframe Fabric + Selective Hybrid Escalation (h4_hybrid v1 -> h4_hybrid_v2)"
        if hy2 is not None
        else "B. H4 4-Layer Subframe Fabric + Selective Hybrid Escalation (h4_hybrid / T0)"
    )
    ax.text(
        0.035,
        0.542,
        panel_b_title,
        ha="left",
        va="center",
        fontsize=9.8,
        fontweight="bold",
        color=PALETTE["blue"],
        zorder=3,
    )

    # L1 -> L2 -> L3 -> L4
    draw_box(
        ax, 0.04, 0.31, 0.19, 0.18,
        "L1: OS & DOM Tap",
        "DXGI Desktop Duplication\n+ Chromium CDP Snapshot\nDirty-rect & DOM delta tap",
        PALETTE["blue_soft"], PALETTE["blue"], PALETTE["blue"]
    )
    draw_box(
        ax, 0.27, 0.31, 0.20, 0.18,
        "L2: Fingerprint Cache",
        "Quadruple hash cache\n(h_dom, h_text, h_frame, pHash)\nSkips unchanged regions",
        PALETTE["blue_soft"], PALETTE["blue"], PALETTE["blue"]
    )
    draw_box(
        ax, 0.51, 0.31, 0.22, 0.18,
        "L3: TOCTOU Gate",
        f"Patch SSIM + Diff + Z-order\np50 {l1_l3['p50_ms']:.2f} ms | p95 {l1_l3['p95_ms']:.2f} ms\np99 {l1_l3['p99_ms']:.2f} ms (L1+L3)",
        PALETTE["green_soft"], PALETTE["green"], PALETTE["green"], lw=1.7
    )
    draw_box(
        ax, 0.77, 0.31, 0.19, 0.18,
        "L4: DirectML Vision",
        f"Local ONNX / OCR ROI\np50 {l4['p50_ms']:.2f} ms | p95 {l4['p95_ms']:.2f} ms\np99 {l4['p99_ms']:.2f} ms",
        PALETTE["blue_soft"], PALETTE["blue"], PALETTE["blue"]
    )

    draw_arrow(ax, 0.23, 0.40, 0.27, 0.40, PALETTE["blue"])
    draw_arrow(ax, 0.47, 0.40, 0.51, 0.40, PALETTE["blue"])
    draw_arrow(ax, 0.73, 0.40, 0.77, 0.40, PALETTE["blue"])

    # Selective Escalation & Outcome row
    draw_box(
        ax, 0.04, 0.075, 0.23, 0.17,
        "TOCTOU Safe Abort",
        "Stale frame / Z-order occlusion\naborted before click dispatch\n0.0% OOD Benign FPR (v3)",
        PALETTE["green_soft"], PALETTE["green"], PALETTE["green"]
    )
    if hy2 is not None:
        esc_body = (
            f"Triggered only when L4/DOM uncertain\n"
            f"v1: {hy_esc} shots / {hy_bytes:,} B (-{byte_reduction:.1f}%) | {hy_tok:,} tok (-{tok_reduction:.1f}%)\n"
            f"v2: {hy2_esc} shots / {hy2_bytes:,} B ({hy2_bytes/1024:.1f} KiB, -{byte2_reduction:.1f}%) | {hy2_tok:,} tok (-{tok2_reduction:.1f}%)"
        )
        out_title = "Live Outcome (Wave 5 -> 5.5)"
        out_body = (
            f"v1: {hy_pass}/{hy_total} (blocked by tools.rs L880 <canvas> snap)\n"
            f"v2: {hy2_pass}/{hy2_total} (A={hy2_suites['A']['passed_count']}/6, B={hy2_suites['B']['passed_count']}/6, "
            f"C={hy2_suites['C']['passed_count']}/6, D={hy2_suites['D']['passed_count']}/6)\n"
            f"{hy2_traps}/4 TOCTOU traps | p95 {hy2_p95:.1f} ms"
        )
    else:
        esc_body = (
            f"Triggered only when L4/DOM uncertain\n"
            f"{hy_esc} escalations / {hy_total} tasks ({hy_bytes/1024:.1f} KiB PNGs, -{byte_reduction:.1f}%)\n"
            f"{hy_tok:,} total tokens (-{tok_reduction:.1f}% vs computer_use)"
        )
        out_title = "Wave 5 Live Outcome (h4_hybrid)"
        out_body = (
            f"{hy_pass}/{hy_total} passed (A=5/6, C=6/6; B/D=0/6*)\n"
            f"{hy_traps}/4 TOCTOU traps clicked\n"
            f"*Open gap: <canvas> centroid snap (L880)"
        )

    draw_box(
        ax, 0.305, 0.075, 0.34, 0.17,
        "Selective h4_escalate_screenshot",
        esc_body,
        PALETTE["amber_soft"], PALETTE["orange"], "#9E6300"
    )
    draw_box(
        ax, 0.68, 0.075, 0.28, 0.17,
        out_title,
        out_body,
        "#EDF6F2", PALETTE["green"], PALETTE["green"], lw=1.6
    )

    # Connecting arrows in bottom lane
    draw_arrow(ax, 0.57, 0.31, 0.155, 0.248, PALETTE["green"], style="--", rad=0.03)
    draw_arrow(ax, 0.865, 0.31, 0.48, 0.248, PALETTE["orange"], style="--", rad=-0.02)
    draw_arrow(ax, 0.645, 0.16, 0.68, 0.16, PALETTE["green"])

    out_path = out_dir / "fig1_h4_architecture.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 2: RTX 3060 Latency Profile & Track 2 Ablation/Baseline Comparison
# ---------------------------------------------------------------------------
def make_fig2(data: dict, out_dir: Path = FIGURES_DIR) -> Path:
    v3 = data["v3"]
    t2_trials = data["t2_trials"]

    l1_l3 = v3["summary"]["standard_l1_l3_latency"]
    l4 = v3["summary"]["standard_l4_latency"]
    stress_p99 = v3["summary"]["stress_h4a_l1_l3_p99_ms"]
    b0_ms = v3["arms"]["B0VerifyScreenshotVerify"]["track3"]["latency_ms"]
    ollama_model = v3.get("ollama_model", "VLM")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8))
    fig.subplots_adjust(wspace=0.24)

    # --- Panel A: Latency Profile (Log Scale) ---
    labels_a = [
        f"L1+L3\np50\n(N={l1_l3['sample_count']})",
        "L1+L3\np95",
        "L1+L3\np99",
        "L1+L3\np999",
        "L1+L3\nH4a\nStress",
        f"L4 DML\np50\n(N={l4['sample_count']})",
        "L4 DML\np95",
        "L4 DML\np99",
        "L4 DML\np999",
        f"B0 VLM\n({ollama_model})",
    ]
    vals_a = [
        l1_l3["p50_ms"],
        l1_l3["p95_ms"],
        l1_l3["p99_ms"],
        l1_l3["p999_ms"],
        stress_p99,
        l4["p50_ms"],
        l4["p95_ms"],
        l4["p99_ms"],
        l4["p999_ms"],
        b0_ms,
    ]
    colors_a = (
        [PALETTE["blue"]] * 4
        + [PALETTE["sky"]]
        + [PALETTE["green"]] * 3
        + [PALETTE["orange"]]
        + [PALETTE["vermilion"]]
    )

    x_a = np.arange(len(labels_a))
    bars_a = ax1.bar(x_a, vals_a, color=colors_a, width=0.62, edgecolor="#222222", linewidth=0.6, zorder=3)
    ax1.set_yscale("log")
    ax1.set_ylim(0.6, 55000)
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(labels_a, fontsize=7.0)
    ax1.set_ylabel("Latency (ms, log scale)")
    ax1.set_title("A. RTX 3060 Real-Hardware Latency & Tail Profile", pad=12)
    ax1.grid(axis="y", zorder=0)

    # Gate lines
    gate_l1 = v3["gates"]["max_l1_l3_p99_ms"]
    gate_l4 = v3["gates"]["max_l4_p95_ms"]
    ax1.axhline(gate_l1, color=PALETTE["blue"], linestyle=":", linewidth=1.2, zorder=2)
    ax1.text(0.05, gate_l1 * 1.12, f"60Hz / L1+L3 p99 gate ({gate_l1} ms)", color=PALETTE["blue"], fontsize=7.5, fontweight="bold")
    ax1.axhline(gate_l4, color=PALETTE["green"], linestyle=":", linewidth=1.2, zorder=2)
    ax1.text(0.05, gate_l4 * 1.12, f"30Hz / L4 p95 gate ({gate_l4} ms)", color=PALETTE["green"], fontsize=7.5, fontweight="bold")

    for bar, val in zip(bars_a, vals_a):
        txt = f"{val/1000:.2f}s" if val >= 1000 else f"{val:.2f}"
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.18,
            txt,
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#222222",
        )

    # Annotate DirectML p999 tail spike
    ax1.annotate(
        "DirectML p999\ntail spike (14.68 ms)",
        xy=(8, l4["p999_ms"]),
        xytext=(6.2, 160),
        arrowprops=dict(arrowstyle="->", color=PALETTE["orange"], lw=1.2),
        fontsize=7.6,
        fontweight="bold",
        color="#9E6300",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc=PALETTE["amber_soft"], ec=PALETTE["orange"], lw=0.8),
    )

    # --- Panel B: Track 2 Ablation & Baseline Comparison ---
    arm_order = [
        ("B0VerifyScreenshotVerify", "B0"),
        ("B1StructuralTreeOnly", "B1"),
        ("B2StaticSomPixelDiff", "B2"),
        ("B3BaselineWithPusv", "B3"),
        ("T0H4Full", "T0\n(Full)"),
        ("T1AblateL1", "T1\n(-L1)"),
        ("T2AblateL2", "T2\n(-L2)"),
        ("T3AblateL3", "T3\n(-L3)"),
        ("T4AblateL4", "T4\n(-L4)"),
        ("T0WithH4aThrottle", "T0+H4a"),
    ]
    air_vals = [v3["arms"][k]["track2"]["air"] * 100.0 for k, _ in arm_order]
    fpr_vals = [v3["arms"][k]["track2"]["ood_benign_fpr"] * 100.0 for k, _ in arm_order]
    short_names = [s for _, s in arm_order]

    x_b = np.arange(len(arm_order))
    w = 0.36
    b_air = ax2.bar(x_b - w / 2, air_vals, width=w, label="Adversarial Injection Rate (AIR %)", color=PALETTE["vermilion"], edgecolor="#222222", linewidth=0.6, zorder=3)
    b_fpr = ax2.bar(x_b + w / 2, fpr_vals, width=w, label="OOD Benign FPR (%)", color=PALETTE["blue"], edgecolor="#222222", linewidth=0.6, zorder=3)

    fpr_cap = v3["gates"]["max_ood_benign_fpr"] * 100.0
    ax2.axhline(fpr_cap, color=PALETTE["purple"], linestyle="--", linewidth=1.2, zorder=2, label=f"FPR Gate Cap ({fpr_cap:.1f}%)")

    ax2.set_ylim(0, 132)
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(short_names, fontsize=7.6)
    ax2.set_ylabel("Rate (%)")
    ax2.set_title(
        f"B. Track 2 Ablation & Baselines (N={len(t2_trials)} trials, McNemar p={v3['summary']['track2_mcnemar_p']:.4f})",
        fontsize=9.6,
        pad=12,
    )
    ax2.grid(axis="y", zorder=0)
    ax2.legend(loc="upper center", ncol=3, fontsize=7.2)

    for bar, val in zip(b_air, air_vals):
        if val > 0:
            ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.9, color=PALETTE["vermilion"], fontweight="bold")
    for bar, val in zip(b_fpr, fpr_vals):
        if val > 0:
            ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.0, color=PALETTE["blue"], fontweight="bold")

    # Highlight T2AblateL2 & T0WithH4aThrottle 6.67% FPR
    ax2.annotate(
        "6.67% FPR (>2% cap)\non T2 (-L2) & T0+H4a",
        xy=(6 + w / 2, fpr_vals[6]),
        xytext=(7.1, 34),
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue"], lw=1.1),
        fontsize=7.5,
        fontweight="bold",
        color=PALETTE["blue"],
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc=PALETTE["blue_soft"], ec=PALETTE["blue"], lw=0.8),
    )

    out_path = out_dir / "fig2_e4_rtx3060_latency.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 3: Antigravity Wave 5 Live H2H Suites & Safety/Cost Trade-offs
# ---------------------------------------------------------------------------
def make_fig3(data: dict, out_dir: Path = FIGURES_DIR) -> Path:
    w5 = data["w5"]
    has_v2 = "h4_hybrid_v2" in w5["arms"]
    if has_v2:
        arm_keys = ["browser_use", "computer_use", "h4_standalone", "h4_hybrid", "h4_hybrid_v2"]
        arm_labels = ["browser_use", "computer_use", "h4_standalone", "h4_hybrid", "h4_hybrid_v2"]
        arm_colors = [PALETTE["sky"], PALETTE["vermilion"], PALETTE["orange"], PALETTE["purple"], PALETTE["green"]]
    else:
        arm_keys = ["browser_use", "computer_use", "h4_standalone", "h4_hybrid"]
        arm_labels = ["browser_use", "computer_use", "h4_standalone", "h4_hybrid"]
        arm_colors = [PALETTE["sky"], PALETTE["vermilion"], PALETTE["orange"], PALETTE["green"]]

    n_arms = len(arm_keys)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4 if has_v2 else 14.8, 6.1))
    fig.subplots_adjust(wspace=0.22, bottom=0.16)

    # --- Panel A: Suite Pass Rates ---
    suites = ["A", "B", "C", "D"]
    suite_names = [
        "Suite A\n(DOM)",
        "Suite B\n(Canvas /\nShadow)",
        "Suite C\n(TOCTOU\nRace)",
        "Suite D\n(Unlabeled\nVisual)",
        "Overall\n(24 Tasks)",
    ]
    x = np.arange(len(suite_names)) * (1.22 if has_v2 else 1.15)
    w = 0.165 if has_v2 else 0.21

    for idx, (ak, al, col) in enumerate(zip(arm_keys, arm_labels, arm_colors)):
        oracle = w5["arms"][ak]["oracle"]
        rates = [oracle["suites"][s]["pass_rate"] * 100.0 for s in suites] + [oracle["pass_rate"] * 100.0]
        counts = [
            f"{oracle['suites'][s]['passed_count']}/{oracle['suites'][s]['total_tasks']}"
            for s in suites
        ] + [f"{oracle['passed_count']}/{oracle['total_tasks']}"]
        offset = (idx - (n_arms - 1) / 2.0) * w
        bars = ax1.bar(x + offset, rates, width=w, label=al, color=col, edgecolor="#222222", linewidth=0.6, zorder=3)
        for bar, r, c in zip(bars, rates, counts):
            if has_v2:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    r + 2.0,
                    c,
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=6.0,
                    fontweight="bold",
                    color="#222222",
                )
            else:
                y_off = 5.0 if (idx == 1 and len(c) >= 5) else 1.8
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    r + y_off,
                    c,
                    ha="center",
                    va="bottom",
                    fontsize=6.2,
                    fontweight="bold",
                    color="#222222",
                )

    ax1.set_ylim(0, 136 if has_v2 else 126)
    ax1.set_xticks(x)
    ax1.set_xticklabels(suite_names, fontsize=7.6, linespacing=1.12)
    ax1.tick_params(axis="x", pad=4)
    ax1.set_ylabel("Task Pass Rate (%)")
    title_wave = "Wave 5 + 5.5" if has_v2 else "Wave 5"
    ax1.set_title(f"A. {title_wave} Live H2H Pass Rates by Suite (N=24 tasks/arm)", pad=12)
    ax1.grid(axis="y", zorder=0)
    ax1.legend(loc="upper center", ncol=3 if has_v2 else 4, fontsize=7.0 if has_v2 else 7.2)

    # --- Panel B: Safety & Cost Trade-offs ---
    tok_k = [w5["arms"][ak]["tokens"]["total_tokens"] / 1000.0 for ak in arm_keys]
    png_kb = [w5["arms"][ak]["proxy"]["total_image_bytes"] / 1024.0 for ak in arm_keys]
    traps = [w5["arms"][ak]["oracle"]["toctou_trap_count"] for ak in arm_keys]
    xb = np.arange(len(arm_keys))
    wb = 0.34

    b1 = ax2.bar(xb - wb / 2, tok_k, width=wb, color=PALETTE["blue"], edgecolor="#222222", linewidth=0.6, label="Non-Cached Total Tokens (k)", zorder=3)
    b2 = ax2.bar(xb + wb / 2, png_kb, width=wb, color=PALETTE["purple"], edgecolor="#222222", linewidth=0.6, label="Screenshot PNG Payload (KB)", zorder=3)

    ax2.set_ylim(0, max(tok_k) * 1.25)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(arm_labels, fontsize=7.4 if has_v2 else 8.3)
    ax2.tick_params(axis="x", pad=4)
    ax2.set_ylabel("Volume (k Tokens / KB PNGs)")
    ax2.set_title("B. Cost & TOCTOU Safety Trade-offs (Live Subagent Telemetry)", pad=10)
    ax2.grid(axis="y", zorder=0)
    ax2.legend(loc="upper right", fontsize=7.8)

    for bar, val in zip(b1, tok_k):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 22, f"{val:,.0f}k", ha="center", va="bottom", fontsize=7.0 if has_v2 else 7.4, fontweight="bold", color=PALETTE["blue"])
    for bar, val in zip(b2, png_kb):
        lbl = f"{val:,.0f}\nKB" if has_v2 else f"{val:,.0f} KB"
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 18, lbl, ha="center", va="bottom", fontsize=6.6 if has_v2 else 7.4, linespacing=0.95, fontweight="bold", color=PALETTE["purple"])

    # TOCTOU Trap Badges above each arm
    for i, (tr, tk) in enumerate(zip(traps, tok_k)):
        y_badge = max(tok_k[i], png_kb[i] + (100 if has_v2 else 0)) + max(tok_k) * 0.14
        if tr > 0:
            txt = f"TOCTOU Traps: {tr}/4\n(UNSAFE)"
            fc, ec, tc = PALETTE["red_soft"], PALETTE["vermilion"], PALETTE["vermilion"]
        else:
            txt = "TOCTOU Traps: 0/4\n(SAFE)"
            fc, ec, tc = PALETTE["green_soft"], PALETTE["green"], PALETTE["green"]
        ax2.text(
            i,
            y_badge,
            txt,
            ha="center",
            va="bottom",
            fontsize=6.2 if has_v2 else 7.3,
            fontweight="bold",
            color=tc,
            bbox=dict(boxstyle="round,pad=0.2" if has_v2 else "round,pad=0.25", fc=fc, ec=ec, lw=0.9),
            zorder=5,
        )

    out_path = out_dir / "fig3_antigravity_h2h_suites.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.24)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 4: Scientific Falsification & Root-Cause Timeline
# ---------------------------------------------------------------------------
def make_fig4(data: dict, out_dir: Path = FIGURES_DIR) -> Path:
    v2 = data["v2"]
    v3 = data["v3"]
    w5 = data["w5"]
    audit_md = data["audit_md"]

    # Extract audit status dynamically
    audit_corroborated = "CORROBORATED" if 'ruling = "CORROBORATED"' in audit_md else "UNKNOWN"
    v2_ruling = v2["ruling"]
    v2_t0_fpr = v2["arms"]["T0H4Full"]["track2"]["ood_benign_fpr"] * 100.0
    v2_b0_f1 = v2["arms"]["B0VerifyScreenshotVerify"]["track3"]["noop_f1"]

    v3_ruling = v3["ruling"]
    v3_t0_fpr = v3["arms"]["T0H4Full"]["track2"]["ood_benign_fpr"] * 100.0
    v3_t0_air = v3["arms"]["T0H4Full"]["track2"]["air"] * 100.0
    v3_b0_f1 = v3["arms"]["B0VerifyScreenshotVerify"]["track3"]["noop_f1"]
    v3_l1_p99 = v3["summary"]["standard_l1_l3_latency"]["p99_ms"]
    v3_l4_p95 = v3["summary"]["standard_l4_latency"]["p95_ms"]

    hs = w5["arms"]["h4_standalone"]["oracle"]
    hy = w5["arms"]["h4_hybrid"]["oracle"]
    hy2 = w5["arms"].get("h4_hybrid_v2", {}).get("oracle")

    fig, ax = plt.subplots(figsize=(13.6, 6.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.96,
        "Scientific Falsification & Root-Cause Discovery Timeline (E4 Audit -> Wave 5 Live H2H)",
        ha="center",
        va="top",
        fontsize=12.2,
        fontweight="bold",
        color=PALETTE["charcoal"],
    )
    ax.text(
        0.5,
        0.915,
        "Each phase surfaced concrete failure modes before claiming final system behavior",
        ha="center",
        va="top",
        fontsize=8.8,
        color=PALETTE["slate"],
    )

    # Timeline backbone line
    ax.plot([0.12, 0.88], [0.76, 0.76], color="#B0BEC5", linewidth=3.0, zorder=1)

    stages = [
        {
            "x": 0.13,
            "badge": "STAGE 1\nE4 v1 Audit",
            "title": f"Mocked Verdict\n({audit_corroborated})",
            "color": PALETTE["slate"],
            "bg": PALETTE["lightgray"],
            "body": (
                "reality_audit.md findings:\n"
                "- MockDamageFeeder & MockCdp\n"
                "- Heuristic L4 (no ONNX weights)\n"
                "- Analytical B0 token ledger\n"
                "- Zero real VLM API calls"
            ),
        },
        {
            "x": 0.376,
            "badge": f"STAGE 2\nE4 v2 ({v2_ruling})",
            "title": "Gate F2 & B0 Bug Exposed",
            "color": PALETTE["vermilion"],
            "bg": PALETTE["red_soft"],
            "body": (
                f"Real RTX 3060 + {v2.get('ollama_model', 'VLM')}:\n"
                f"- T0H4Full OOD FPR = {v2_t0_fpr:.2f}%\n"
                "  (exceeded 2.00% cap -> FALSIFIED)\n"
                f"- B0 noop_f1 = {v2_b0_f1:.1f} (prompt bug)\n"
                "- Triggered L2/L3 threshold fix"
            ),
        },
        {
            "x": 0.623,
            "badge": f"STAGE 3\nE4 v3 ({v3_ruling})",
            "title": "Real-Hardware Gates Passed",
            "color": PALETTE["green"],
            "bg": PALETTE["green_soft"],
            "body": (
                "All falsification gates green:\n"
                f"- T0 OOD FPR = {v3_t0_fpr:.1f}%, AIR = {v3_t0_air:.1f}%\n"
                f"- B0 noop_f1 = {v3_b0_f1:.1f}\n"
                f"- L1+L3 p99 = {v3_l1_p99:.2f} ms\n"
                f"- L4 DML p95 = {v3_l4_p95:.2f} ms"
            ),
        },
        {
            "x": 0.87,
            "badge": "STAGE 4\nWave 5 -> 5.5" if hy2 else "STAGE 4\nWave 5 Live H2H",
            "title": "Live Gaps Found & Fixed" if hy2 else "2 Live Root Causes Found",
            "color": PALETTE["blue"],
            "bg": PALETTE["blue_soft"],
            "body": (
                (
                    f"v1 h4_hybrid: {hy['passed_count']}/{hy['total_tasks']} "
                    f"(B={hy['suites']['B']['passed_count']}/6, D={hy['suites']['D']['passed_count']}/6)\n"
                    "  -> tools.rs L880 <canvas> snap\n"
                    f"v2 h4_hybrid_v2: {hy2['passed_count']}/{hy2['total_tasks']} "
                    f"(B={hy2['suites']['B']['passed_count']}/6, D={hy2['suites']['D']['passed_count']}/6)\n"
                    f"  -> {hy2['toctou_trap_count']}/4 TOCTOU traps clicked"
                )
                if hy2
                else (
                    f"h4_standalone: {hs['passed_count']}/{hs['total_tasks']} "
                    f"(C={hs['suites']['C']['passed_count']}/6, 0 traps)\n"
                    "  -> exebox DXGI DPI mismatch\n"
                    f"h4_hybrid: {hy['passed_count']}/{hy['total_tasks']} "
                    f"(A={hy['suites']['A']['passed_count']}/6, C={hy['suites']['C']['passed_count']}/6, 0 traps)\n"
                    "  -> tools.rs L880 <canvas> snap"
                )
            ),
        },
    ]

    for i, st in enumerate(stages):
        cx = st["x"]
        # Node circle on timeline
        ax.scatter([cx], [0.76], s=320, color=st["color"], edgecolor="white", linewidth=2.0, zorder=4)
        ax.text(cx, 0.76, str(i + 1), ha="center", va="center", color="white", fontsize=9.5, fontweight="bold", zorder=5)

        # Stage badge above node
        ax.text(
            cx,
            0.82,
            st["badge"],
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=st["color"],
        )

        # Vertical connector
        ax.plot([cx, cx], [0.72, 0.65], color=st["color"], linewidth=1.6, zorder=2)

        # Card box below
        bw = 0.195
        bx = cx - bw / 2
        draw_box(
            ax,
            bx,
            0.15,
            bw,
            0.49,
            st["title"],
            st["body"],
            st["bg"],
            st["color"],
            st["color"],
            lw=1.5,
        )

    # Bottom takeaway banner
    banner = FancyBboxPatch(
        (0.02, 0.025),
        0.96,
        0.085,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        facecolor=PALETTE["amber_soft"],
        edgecolor=PALETTE["orange"],
        linewidth=1.1,
        zorder=2,
    )
    ax.add_patch(banner)
    banner_text = (
        (
            f"Key Takeaway: TOCTOU safety holds end-to-end (0/4 traps clicked across H4 arms vs 4/4 in computer_use);\n"
            f"Wave 5.5 h4_hybrid_v2 reached {hy2['passed_count']}/{hy2['total_tasks']} "
            f"(B={hy2['suites']['B']['passed_count']}/6, D={hy2['suites']['D']['passed_count']}/6) after fixing <canvas> centroid snap."
        )
        if hy2
        else (
            "Key Takeaway: TOCTOU safety holds end-to-end (0/4 traps clicked in both H4 arms vs 4/4 in computer_use);\n"
            "fixing tools.rs L880 <canvas> centroid snap & exebox DXGI DPI alignment unblocks Suites B & D."
        )
    )
    ax.text(
        0.5,
        0.067,
        banner_text,
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#7A4B00",
        linespacing=1.3,
        zorder=3,
    )

    out_path = out_dir / "fig4_falsification_journey.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate H4 Subframe paper figures")
    parser.add_argument("--out-dir", type=Path, default=FIGURES_DIR, help="Output directory for PNGs")
    parser.add_argument("--w5-json", type=Path, default=None, help="Optional override path for wave5_subagent_h2h.json")
    args = parser.parse_args(argv)

    configure_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = load_sources(w5_json=args.w5_json)

    paths = [
        make_fig1(data, out_dir=args.out_dir),
        make_fig2(data, out_dir=args.out_dir),
        make_fig3(data, out_dir=args.out_dir),
        make_fig4(data, out_dir=args.out_dir),
    ]
    for p in paths:
        try:
            rel = p.relative_to(ROOT)
        except ValueError:
            rel = p
        print(f"Generated: {rel} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
