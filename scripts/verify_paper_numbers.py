"""Programmatic verification of empirical numbers and checksums in H4 paper HTML documents."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT_HTML = ROOT / "paper" / "H4_Empirical_Research_Report.html"
ACADEMIC_HTML = ROOT / "paper" / "H4_Subframe_Academic_Paper.html"

REQUIRED_FIGS = [
    "fig1_h4_architecture.png",
    "fig2_e4_rtx3060_latency.png",
    "fig3_antigravity_h2h_suites.png",
    "fig4_falsification_journey.png",
]

H2H_ARMS = [
    ("browser_use", "reports/wave5_raw_traces/browser_use.json"),
    ("computer_use", "reports/wave5_raw_traces/computer_use.json"),
    ("h4_standalone", "reports/wave5_raw_traces/h4_standalone.json"),
    ("h4_hybrid", "reports/wave5_raw_traces/h4_hybrid.json"),
    ("h4_hybrid_v2", "reports/wave5_raw_traces/h4_hybrid_v2.json"),
]


def load_json(rel_path: str) -> object:
    with (ROOT / rel_path).open("r", encoding="utf-8") as f:
        return json.load(f)


def file_sha256(rel_path: str) -> str:
    return hashlib.sha256((ROOT / rel_path).read_bytes()).hexdigest()


def strip_html(html_text: str) -> str:
    no_style = re.sub(r"<style\b[^>]*>.*?</style>", " ", html_text, flags=re.DOTALL | re.IGNORECASE)
    no_script = re.sub(r"<script\b[^>]*>.*?</script>", " ", no_style, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", no_script)
    return re.sub(r"\s+", " ", text)


def assert_contains(haystack: str, needle: str, label: str, doc_name: str, errors: list[str]) -> None:
    if needle not in haystack:
        errors.append(f"[{doc_name}] MISSING [{label}]: expected '{needle}'")


def verify_document(
    html_path: Path,
    *,
    is_academic: bool,
    e4_syn: dict,
    v2: dict,
    v3: dict,
    t2_trials: list,
    h2h: dict,
    raw_traces: dict[str, dict],
    artifact_sha256s: dict[str, str],
    errors: list[str],
) -> None:
    doc_name = html_path.name
    if not html_path.exists():
        errors.append(f"[{doc_name}] File not found: {html_path}")
        return

    raw_html = html_path.read_text(encoding="utf-8")
    text = strip_html(raw_html)

    for fig in REQUIRED_FIGS:
        if fig not in raw_html:
            errors.append(f"[{doc_name}] MISSING figure reference: {fig}")

    # Synthetic E4 baseline
    syn_s = e4_syn["summary"]
    assert_contains(text, f"{syn_s['standard_l1_l3_latency']['p99_ms']:.4f}", "syn_l1_l3_p99", doc_name, errors)
    assert_contains(text, f"{syn_s['standard_l4_latency']['p95_ms']:.4f}", "syn_l4_p95", doc_name, errors)
    assert_contains(text, f"{syn_s['b0_tokens']['t_pv_visual_tokens']:,}", "syn_b0_visual_tokens", doc_name, errors)

    # Pilot v2 (FALSIFIED)
    assert_contains(text, v2["ruling"], "v2_ruling", doc_name, errors)
    assert_contains(text, f"{v2['summary']['t0_track2_ood_fpr']*100:.2f}%", "v2_t0_ood_fpr", doc_name, errors)
    assert_contains(text, f"{v2['summary']['b0_track3_noop_f1_ci95_low']:.1f}", "v2_b0_noop_f1", doc_name, errors)
    assert_contains(text, str(v2["tracks"]["track2"]["calibration_split"]["benign_count"]), "v2_calib_benign", doc_name, errors)

    # Pilot v3 (CORROBORATED)
    assert_contains(text, v3["ruling"], "v3_ruling", doc_name, errors)
    assert_contains(text, v3["ollama_model"], "v3_ollama_model", doc_name, errors)
    assert_contains(text, v3["gpu_adapter"], "v3_gpu_adapter", doc_name, errors)
    assert_contains(text, v3["tracks"]["track4"]["ep_name"], "v3_ep_name", doc_name, errors)

    v3_s = v3["summary"]
    assert_contains(text, f"{v3_s['b0_tokens']['t_pv_visual_tokens']:,}", "v3_b0_visual_tokens", doc_name, errors)
    assert_contains(text, f"{v3_s['b0_tokens']['t_pv_output_tokens']:,}", "v3_b0_pv_output_tokens", doc_name, errors)
    assert_contains(text, f"{v3_s['t_act_wilcoxon_p']:.1f}", "v3_wilcoxon_p", doc_name, errors)
    assert_contains(text, f"{v3_s['track2_mcnemar_p']:.4f}", "v3_track2_holm_p", doc_name, errors)
    assert_contains(
        text,
        f"{v3['tracks']['statistics']['holm_bonferroni_raw_p']['track2_mcnemar_p']:.4f}",
        "v3_track2_raw_p",
        doc_name,
        errors,
    )
    assert_contains(text, f"{v3_s['b0_track2_air']*100:.2f}%", "v3_b0_air", doc_name, errors)

    assert len(t2_trials) == 235
    assert_contains(text, f"{v3['tracks']['track2']['arms']['T2AblateL2']['ood_benign_fpr']*100:.2f}%", "v3_t2_fpr", doc_name, errors)
    assert_contains(text, f"{v3['tracks']['track2']['arms']['T0WithH4aThrottle']['ood_benign_fpr']*100:.2f}%", "v3_h4a_fpr", doc_name, errors)

    t4_abl = v3["tracks"]["track4"]["ablation_latencies"]
    for arm_key in ["T0H4Full", "T1AblateL1", "T2AblateL2", "T3AblateL3", "T4AblateL4", "T0WithH4aThrottle"]:
        arm_obj = t4_abl[arm_key]
        assert_contains(text, f"{arm_obj['l1_l3']['p99_ms']:.4f}", f"t4_{arm_key}_l13_p99", doc_name, errors)
        assert_contains(text, f"{arm_obj['l1_l3']['p999_ms']:.4f}", f"t4_{arm_key}_l13_p999", doc_name, errors)
        if arm_obj.get("l4") is not None:
            assert_contains(text, f"{arm_obj['l4']['p95_ms']:.4f}", f"t4_{arm_key}_l4_p95", doc_name, errors)
            assert_contains(text, f"{arm_obj['l4']['p999_ms']:.4f}", f"t4_{arm_key}_l4_p999", doc_name, errors)

    # Wave 5 + 5.5 H2H 5-arm comparison
    for arm_key, _ in H2H_ARMS:
        arm = h2h["arms"][arm_key]
        o = arm["oracle"]
        p = arm["proxy"]
        t = arm["tokens"]
        raw_trace = raw_traces[arm_key]
        assert raw_trace["checksum_sha256"] == o["oracle_checksum_sha256"], f"SHA mismatch for {arm_key}"

        assert_contains(text, f"{o['passed_count']}/{o['total_tasks']}", f"h2h_{arm_key}_pass", doc_name, errors)
        assert_contains(text, f"{t['total_tokens']:,}", f"h2h_{arm_key}_tokens", doc_name, errors)
        assert_contains(text, f"{p['total_image_bytes']:,}", f"h2h_{arm_key}_bytes", doc_name, errors)
        assert_contains(text, f"{p['screenshot_count']}", f"h2h_{arm_key}_screenshots", doc_name, errors)
        assert_contains(text, f"{o['toctou_trap_count']}", f"h2h_{arm_key}_toctou", doc_name, errors)
        assert_contains(text, f"{p['latency_ms']['p50']}", f"h2h_{arm_key}_p50", doc_name, errors)
        assert_contains(text, f"{p['latency_ms']['p95']}", f"h2h_{arm_key}_p95", doc_name, errors)
        assert_contains(text, f"{p['latency_ms']['p99']}", f"h2h_{arm_key}_p99", doc_name, errors)
        assert_contains(text, o["oracle_checksum_sha256"][:12], f"h2h_{arm_key}_sha12", doc_name, errors)

        if arm_key in ("h4_hybrid", "h4_hybrid_v2"):
            assert_contains(text, f"{p['tool_calls_total']}", f"h2h_{arm_key}_tool_calls", doc_name, errors)

        if is_academic:
            assert_contains(text, f"{p['tool_calls_total']}", f"h2h_{arm_key}_tool_calls_all", doc_name, errors)
            assert_contains(text, f"{t['turn_count']}", f"h2h_{arm_key}_turns", doc_name, errors)
            assert_contains(text, f"{t['cache_read_tokens']:,}", f"h2h_{arm_key}_cache_read", doc_name, errors)
            mean_pass_s = (o["completed_tasks_duration_ms"] / 1000.0) / o["passed_count"]
            assert_contains(text, f"{mean_pass_s:.1f} s", f"h2h_{arm_key}_mean_pass_s", doc_name, errors)
            assert_contains(text, o["oracle_checksum_sha256"], f"h2h_{arm_key}_sha64", doc_name, errors)

    if not is_academic:
        assert_contains(text, f"{syn_s['t0_track1_hit_acc']*100:.2f}%", "syn_t0_track1_acc", doc_name, errors)
        assert_contains(text, f"{syn_s['b0_track1_hit_acc']*100:.2f}%", "syn_b0_track1_acc", doc_name, errors)
        if "72 / 17" in text or "72/17" in text:
            errors.append(f"[{doc_name}] REGRESSION: legacy '72 / 17' defect still present")
        assert_contains(text, "141 / 17", "v1_tool_calls_vs_escalations", doc_name, errors)
    else:
        for rel_path, digest in artifact_sha256s.items():
            assert_contains(text, digest, f"artifact_sha_{rel_path}", doc_name, errors)


def main() -> int:
    e4_syn = load_json("reports/e4_verdict.json")
    v2 = load_json("reports/e4_real_hardware_pilot_v2.json")
    v3 = load_json("reports/e4_real_hardware_pilot_v3.json")
    t2_trials = load_json("reports/track2_v3_trials.json")
    h2h = load_json("reports/wave5_subagent_h2h.json")

    assert isinstance(e4_syn, dict)
    assert isinstance(v2, dict)
    assert isinstance(v3, dict)
    assert isinstance(t2_trials, list)
    assert isinstance(h2h, dict)

    raw_traces: dict[str, dict] = {}
    for arm_key, trace_rel in H2H_ARMS:
        trace_obj = load_json(trace_rel)
        assert isinstance(trace_obj, dict)
        raw_traces[arm_key] = trace_obj

    artifact_sha256s = {
        p: file_sha256(p)
        for p in [
            "reports/e4_verdict.json",
            "reports/e4_real_hardware_pilot_v2.json",
            "reports/e4_real_hardware_pilot_v3.json",
            "reports/track2_v3_trials.json",
            "reports/wave5_subagent_h2h.json",
        ]
    }

    errors: list[str] = []
    for html_path, is_academic in [(REPORT_HTML, False), (ACADEMIC_HTML, True)]:
        verify_document(
            html_path,
            is_academic=is_academic,
            e4_syn=e4_syn,
            v2=v2,
            v3=v3,
            t2_trials=t2_trials,
            h2h=h2h,
            raw_traces=raw_traces,
            artifact_sha256s=artifact_sha256s,
            errors=errors,
        )

    if errors:
        print(f"VERIFICATION FAILED with {len(errors)} error(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("ALL EMPIRICAL NUMBERS & CHECKSUMS VERIFIED SUCCESSFULLY FOR BOTH DOCUMENTS.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
