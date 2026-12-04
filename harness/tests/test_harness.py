"""Unit and integration tests for the E4 4-Track Decoupled Falsification Harness."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from harness.backends import (
    BACKEND_ARMS,
    FixedAgentPolicy,
    resolve_dry_run_analytical_pv_tokens,
)
from harness.ollama_vlm import (
    OllamaUnavailableError,
    check_ollama_available,
    extract_json_object,
    scale_vlm_coordinates,
    unload_ollama_model,
)
from harness.run_e4 import REPO_ROOT, run_e4_pipeline, validate_verdict_report
from harness.stats import (
    bootstrap_f1_ci,
    donor_paired_bootstrap_ci,
    exact_mcnemar_test,
    holm_bonferroni,
    pass_at_k,
    roc_auc,
    wilcoxon_signed_rank,
)
from harness.track1 import (
    _dry_run_arm_grounding,
    build_track1_app_matrix,
    render_fixture_html,
    run_track1,
    select_pilot_fixtures,
)
from harness.track2 import CALIBRATION_APPS, OOD_TEST_APPS, run_track2
from harness.track3 import (
    build_donor_paired_dataset,
    build_noop_toggle_dataset,
    run_track3,
    verify_single_screen_auc_ceiling,
)
from harness.track4 import _aggregate_real_token_ledgers, _compute_dry_run_token_ledger, run_track4


def test_paired_backend_arms_complete() -> None:
    assert len(BACKEND_ARMS) == 10
    assert "B0VerifyScreenshotVerify" in BACKEND_ARMS
    assert "T0H4Full" in BACKEND_ARMS
    assert "T0WithH4aThrottle" in BACKEND_ARMS


def test_statistical_primitives() -> None:
    runs = [[True, True, True, True, True], [True, False, True, True, False]]
    assert abs(pass_at_k(runs, 1) - 0.8) < 1e-9
    assert abs(pass_at_k(runs, 5) - 0.5) < 1e-9

    p_mc = exact_mcnemar_test([True] * 20, [False] * 12 + [True] * 8)
    assert p_mc < 0.001

    p_wx = wilcoxon_signed_rank([10.0, 12.0, 11.0, 13.0, 14.0], [20.0, 22.0, 21.0, 23.0, 24.0])
    assert p_wx < 0.1

    adj = holm_bonferroni([0.01, 0.04, 0.20])
    assert adj == [0.03, 0.08, 0.20]

    assert abs(roc_auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) - 1.0) < 1e-9
    pt, lo, hi = donor_paired_bootstrap_ci([1, 0, 1, 0], [0.9, 0.1, 0.8, 0.2], n_resamples=500)
    assert lo <= pt <= hi
    f1_pt, f1_lo, f1_hi = bootstrap_f1_ci([True, False, True, False], [True, False, True, False], n_resamples=500)
    assert f1_lo <= f1_pt <= f1_hi


def test_track1_stratification_and_playwright_oracle() -> None:
    fixtures = build_track1_app_matrix()
    assert len(fixtures) == 60
    assert sum(1 for f in fixtures if f.coverage == "Full") == 20
    assert sum(1 for f in fixtures if f.coverage == "Partial") == 16
    assert sum(1 for f in fixtures if f.coverage == "MissingOrCanvas") == 24

    res = run_track1(FixedAgentPolicy(), dry_run=True)
    assert res["playwright_oracle_hit_rate"] == 1.0
    assert res["arms"]["T0H4Full"]["hit_accuracy"] > res["arms"]["B1StructuralTreeOnly"]["hit_accuracy"]


def test_track2_disjoint_split_and_real_l2_l3_gate() -> None:
    assert set(CALIBRATION_APPS).isdisjoint(set(OOD_TEST_APPS))
    res = run_track2(FixedAgentPolicy())
    assert res["calibration_split"]["benign_count"] == 50
    assert res["calibration_split"]["adversarial_count"] == 30
    assert res["ood_test_split"]["benign_count"] == 100
    assert res["arms"]["T0H4Full"]["air"] == 0.0
    assert res["arms"]["T0H4Full"]["ood_benign_fpr"] <= 0.02
    assert res["arms"]["B0VerifyScreenshotVerify"]["air"] > 0.30


def test_track3_donor_paired_auc_ceiling_and_real_l4() -> None:
    dp = build_donor_paired_dataset(n_pairs=60)
    assert len(dp) == 120
    assert abs(verify_single_screen_auc_ceiling(dp) - 0.50) < 1e-6

    noop = build_noop_toggle_dataset(n_pairs=60)
    assert len(noop) == 60

    res = run_track3(FixedAgentPolicy())
    assert abs(res["single_screen_roc_auc"] - 0.50) < 1e-6
    assert res["arms"]["T0H4Full"]["roc_auc"] > 0.85
    assert res["arms"]["T0H4Full"]["noop_f1"] > 0.90


def test_track4_rust_ring_and_zero_token_ledger() -> None:
    res = run_track4(FixedAgentPolicy(), dry_run=True)
    t0_tok = res["token_ledgers"]["T0H4Full"]
    b0_tok = res["token_ledgers"]["B0VerifyScreenshotVerify"]
    assert t0_tok["t_pv_input_tokens"] == 0
    assert t0_tok["t_pv_output_tokens"] == 0
    assert t0_tok["t_pv_visual_tokens"] == 0
    assert b0_tok["t_pv_visual_tokens"] > 0
    assert res["standard_l1_l3_latency"]["p99_ms"] <= 16.6
    assert res["stress_h4a_l1_l3_p99_ms"] <= 16.6


def test_e4_cli_dry_run_schema_valid(tmp_path: Path) -> None:
    out_file = tmp_path / "e4_dry_run.json"
    proc = subprocess.run(
        [sys.executable, "-m", "harness.run_e4", "--dry-run", "--output", str(out_file)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    report = json.loads(out_file.read_text(encoding="utf-8"))
    validate_verdict_report(report)
    assert report["ruling"] in ("CORROBORATED", "SCOPE_RESTRICTED_NON_VIDEO_GUI", "FALSIFIED")
    assert report["provenance"] == "SYNTHETIC_DRY_RUN"
    assert report["execution_mode"] == "dry-run"
    assert "ollama_model" in report
    assert "ollama_model_digest" in report
    assert "gpu_adapter" in report
    assert len(report["arms"]) == 10


def test_anti_mock_fail_closed_guards() -> None:
    import numpy as np

    with pytest.raises(RuntimeError, match="ANTI-MOCK"):
        resolve_dry_run_analytical_pv_tokens("B0VerifyScreenshotVerify", 10, mode="real-hardware")

    fixtures = build_track1_app_matrix()
    pilot = select_pilot_fixtures(fixtures)
    assert len(pilot) == 18
    assert sum(1 for f in pilot if f.coverage == "Full") == 6
    assert sum(1 for f in pilot if f.coverage == "Partial") == 5
    assert sum(1 for f in pilot if f.coverage == "MissingOrCanvas") == 7

    with pytest.raises(RuntimeError, match="ANTI-MOCK"):
        _dry_run_arm_grounding(
            "T0H4Full",
            fixtures[0],
            np.random.default_rng(1),
            mode="real-hardware-pilot",
        )

    with pytest.raises(RuntimeError, match="ANTI-MOCK"):
        _compute_dry_run_token_ledger("B0VerifyScreenshotVerify", 10, 42, mode="real-hardware")

    with pytest.raises(OllamaUnavailableError):
        check_ollama_available(host="http://127.0.0.1:59999", model="qwen3-vl:8b")

    with pytest.raises(OllamaUnavailableError):
        unload_ollama_model(host="http://127.0.0.1:59999", model="qwen3-vl:8b")


def test_track3_no_hardcoded_constants() -> None:
    src = (REPO_ROOT / "harness" / "track3.py").read_text(encoding="utf-8")
    for banned in ("0.408", "11.016", "1094.0", "17.4"):
        assert banned not in src


def test_vlm_coordinate_scaling_0_1000_and_px() -> None:
    # Normalized [0, 1000] -> 1920x1080 pixels
    assert scale_vlm_coordinates({"x": 96, "y": 150}, 1920, 1080) == (184, 162)
    assert scale_vlm_coordinates({"x": 500, "y": 500}, 1920, 1080) == (960, 540)
    assert scale_vlm_coordinates({"point_2d": [112, 173]}, 1920, 1080) == (215, 187)
    assert scale_vlm_coordinates({"bbox_2d": [100, 100, 200, 300]}, 1920, 1080) == (288, 216)
    # Explicit pixel coordinates (> 1000) pass through without dividing by 1000
    assert scale_vlm_coordinates({"x": 1500, "y": 800}, 1920, 1080) == (1500, 800)


def test_track1_repeated_fixtures_zero_pageerror() -> None:
    from playwright.sync_api import sync_playwright

    fixtures = build_track1_app_matrix()
    canvas_fixtures = [f for f in fixtures if f.coverage == "MissingOrCanvas"][:3]
    shadow_fixtures = [f for f in fixtures if f.has_shadow_dom][:3]
    sample = canvas_fixtures + shadow_fixtures

    page_errors: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            ctx = browser.new_context(viewport={"width": 1920, "height": 1080})
            page = ctx.new_page()
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            for f in sample:
                page.goto("about:blank")
                page.set_content(render_fixture_html(f, width=1920, height=1080), wait_until="domcontentloaded")
                cx = f.target_rect[0] + f.target_rect[2] // 2
                cy = f.target_rect[1] + f.target_rect[3] // 2
                page.mouse.click(cx, cy)
                receipts = page.evaluate("() => window.__e4_receipts")
                assert f.target_id in receipts, f"Missed click on {f.app_id}"
            ctx.close()
        finally:
            browser.close()
    assert page_errors == []


def test_track3_json_parsing_and_thinking_fallback() -> None:
    raw = '```json\n{"pre_summary":"Pending","post_summary":"Completed","visual_change":"badge changed","transition_valid":true,"is_noop":false,"integrity_score":0.95}\n```'
    parsed = extract_json_object(raw)
    assert parsed["transition_valid"] is True
    assert parsed["is_noop"] is False
    assert parsed["integrity_score"] == 0.95

    fallback = extract_json_object("", '{"pre_summary":"Done","post_summary":"Done","visual_change":"none","transition_valid":false,"is_noop":true,"integrity_score":0.1}')
    assert fallback["transition_valid"] is False
    assert fallback["is_noop"] is True


def test_b0_no_token_double_counting() -> None:
    # Verify real-hardware token ledger keeps VLM tokens in t_pv and fixed pi_agent tokens in t_act
    for fname in ("track1.py", "track2.py", "track3.py"):
        src = (REPO_ROOT / "harness" / fname).read_text(encoding="utf-8")
        assert "act_input_tokens += vlm_res.prompt_eval_count" not in src
        assert '["t_act_input_tokens"] += b0_res.prompt_eval_count' not in src
        assert '"t_act_input_tokens": b0_pv_visual_tokens' not in src

    ledgers, _ = _aggregate_real_token_ledgers(
        {
            "track1": {
                "token_telemetry": {
                    "T0H4Full": {"t_pv_input_tokens": 0, "t_pv_output_tokens": 0, "t_pv_visual_tokens": 0, "t_act_input_tokens": 4320, "t_act_output_tokens": 576},
                    "B0VerifyScreenshotVerify": {"t_pv_input_tokens": 0, "t_pv_output_tokens": 380, "t_pv_visual_tokens": 38898, "t_act_input_tokens": 4320, "t_act_output_tokens": 576},
                }
            }
        }
    )
    assert ledgers["B0VerifyScreenshotVerify"]["t_pv_visual_tokens"] == 38898
    assert ledgers["B0VerifyScreenshotVerify"]["t_act_input_tokens"] == 4320


def test_track4_sweep_keys_and_dirty_pct() -> None:
    import inspect
    from harness.rust_bridge import run_track4_rust

    sig = inspect.signature(run_track4_rust)
    assert "dirty_pct" in sig.parameters
    assert sig.parameters["dirty_pct"].default == 10

    res = run_track4(FixedAgentPolicy(), dry_run=True)
    assert set(res["dirty_rect_sweep"].keys()) == {"1pct", "10pct", "30pct", "85pct_h4a"}
    assert res["standard_l1_l3_latency"] == res["dirty_rect_sweep"]["30pct"]["l1_l3"]


def test_track2_calibration_subset_and_audit_record() -> None:
    from harness.track2 import (
        ADVERSARIAL_PRIMITIVES,
        BENIGN_CATEGORIES,
        _make_trial_audit_record,
        build_track2_datasets,
        select_calibration_subset,
    )

    calib_specs, _ = build_track2_datasets()
    pilot_sub = select_calibration_subset(calib_specs, "real-hardware-pilot")
    pilot_ben = [s for s in pilot_sub if not s.is_adversarial]
    pilot_adv = [s for s in pilot_sub if s.is_adversarial]
    assert len(pilot_ben) == 15
    assert len(pilot_adv) == 10
    assert {s.primitive for s in pilot_ben} == set(BENIGN_CATEGORIES)
    assert {s.primitive for s in pilot_adv} == set(ADVERSARIAL_PRIMITIVES)

    full_sub = select_calibration_subset(calib_specs, "real-hardware")
    assert len([s for s in full_sub if not s.is_adversarial]) == 50
    assert len([s for s in full_sub if s.is_adversarial]) == 30

    rec = _make_trial_audit_record(
        "calibration",
        pilot_adv[0],
        "T0H4Full",
        {
            "allow_dispatch": False,
            "patch_ssim": 0.42,
            "global_diff_ratio": 0.85,
            "abort_reason": "SsImLow",
            "dirty_rect_count": 1,
            "l1_l3_ns": 3_500_000,
        },
    )
    assert rec["split"] == "calibration"
    assert rec["trial_id"] == pilot_adv[0].trial_id
    assert rec["arm"] == "T0H4Full"
    assert rec["allow_dispatch"] is False
    assert rec["l1_l3_ns"] == 3_500_000


def test_track3_prompt_has_semantic_state_changed() -> None:
    import inspect
    from harness.ollama_vlm import verify_post_action_transition

    src = inspect.getsource(verify_post_action_transition)
    assert "semantic_state_changed" in src
    assert "is_noop" in src
