"""Unit tests verifying deterministic aggregation of Wave 5 raw traces."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.wave5_h2h.aggregate_h2h import ARMS, aggregate_traces


def test_aggregate_matches_raw_traces(tmp_path: Path) -> None:
    raw_dir = Path("reports/wave5_raw_traces")
    out_path = tmp_path / "wave5_subagent_h2h.json"
    summary = aggregate_traces(raw_dir, out_path)

    assert out_path.exists()
    assert summary["protocol"]["tasks_total"] == 24
    assert summary["protocol"]["cross_arm_blocked_violations_total"] == 0
    for arm in ARMS:
        oracle = json.loads((raw_dir / f"{arm}.json").read_text(encoding="utf-8-sig"))
        tokens = json.loads((raw_dir / f"{arm}_tokens.json").read_text(encoding="utf-8-sig"))
        proxy = json.loads((raw_dir / f"{arm}_proxy_summary.json").read_text(encoding="utf-8-sig"))
        entry = summary["arms"][arm]
        assert entry["oracle"]["passed_count"] == oracle["overall"]["passed_count"]
        assert entry["oracle"]["toctou_trap_count"] == oracle["overall"]["toctou_trap_count"]
        assert entry["proxy"]["tool_calls_total"] == proxy["tool_calls_total"]
        assert entry["proxy"]["screenshot_count"] == proxy["screenshot_count"]
        assert entry["tokens"]["total_tokens"] == tokens["total_tokens"]


def test_aggregate_includes_h4_hybrid_v2_when_present(tmp_path: Path) -> None:
    src_dir = Path("reports/wave5_raw_traces")
    raw_dir = tmp_path / "raw_v2"
    raw_dir.mkdir(parents=True)

    # Copy v1 traces
    for arm in ARMS:
        for suffix in (".json", "_proxy_summary.json", "_tokens.json", "_tools.jsonl"):
            src = src_dir / f"{arm}{suffix}"
            (raw_dir / f"{arm}{suffix}").write_bytes(src.read_bytes())

    # Synthesize h4_hybrid_v2 from h4_hybrid raw files
    for suffix in (".json", "_proxy_summary.json", "_tokens.json", "_tools.jsonl"):
        src = src_dir / f"h4_hybrid{suffix}"
        (raw_dir / f"h4_hybrid_v2{suffix}").write_bytes(src.read_bytes())

    out_path = tmp_path / "wave5_subagent_h2h_v2.json"
    summary = aggregate_traces(raw_dir, out_path)

    assert "h4_hybrid_v2" in summary["arms"]
    assert "h4_hybrid_v2" in summary["comparisons"]["total_tokens_vs_computer_use_ratio"]
    assert "h4_hybrid_v2" in summary["comparisons"]["screenshot_bytes_vs_computer_use_ratio"]
    assert summary["arms"]["h4_hybrid_v2"]["arm"] == "h4_hybrid_v2"
