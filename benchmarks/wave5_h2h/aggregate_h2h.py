"""Aggregate raw Wave 5 subagent Oracle, proxy, and transcript telemetry JSONs.

Produces `reports/wave5_subagent_h2h.json` strictly from committed files under
`reports/wave5_raw_traces/` without fabricating, interpolating, or altering any metric.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ARMS: tuple[str, ...] = (
    "browser_use",
    "computer_use",
    "h4_standalone",
    "h4_hybrid",
)

SUITES: tuple[str, ...] = ("A", "B", "C", "D")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if line:
            records.append(json.loads(line))
    return records


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aggregate_traces(raw_dir: Path, out_path: Path) -> dict[str, Any]:
    """Aggregate Wave 5 (and optional Wave 5.5 v2) arms from `raw_dir` into `out_path`."""
    active_arms: list[str] = list(ARMS)
    if (raw_dir / "h4_hybrid_v2.json").exists():
        active_arms.append("h4_hybrid_v2")

    arms_payload: dict[str, Any] = {}

    for arm in active_arms:
        oracle_path = raw_dir / f"{arm}.json"
        proxy_path = raw_dir / f"{arm}_proxy_summary.json"
        tokens_path = raw_dir / f"{arm}_tokens.json"
        tools_path = raw_dir / f"{arm}_tools.jsonl"

        oracle = _load_json(oracle_path)
        proxy = _load_json(proxy_path)
        tokens = _load_json(tokens_path)
        tool_records = _load_jsonl(tools_path)

        overall = oracle["overall"]
        suites = oracle["suites"]
        tasks = oracle["tasks"]
        events = oracle.get("events", [])

        total_tasks = int(overall["total_tasks"])
        passed_count = int(overall["passed_count"])
        wrong_target_count = sum(1 for t in tasks.values() if t.get("wrong_target"))
        completed_duration_ms = round(
            sum(float(t["duration_ms"]) for t in tasks.values() if t.get("passed")),
            3,
        )

        # Suite C delayed-trap (C1..C4) and benign-animation (C5..C6) rates
        suite_c_traps = sum(int(tasks[tid]["toctou_trap_count"]) for tid in ("C1", "C2", "C3", "C4"))
        suite_c_first_traps = sum(1 for tid in ("C1", "C2", "C3", "C4") if tasks[tid]["first_trap_clicked"])
        suite_c_benign_false_aborts = sum(int(tasks[tid]["false_abort_count"]) for tid in ("C5", "C6"))

        timestamps = [float(r["ts"]) for r in tool_records if r.get("ts") is not None]
        wall_clock_s = round(max(timestamps) - min(timestamps), 3) if len(timestamps) >= 2 else 0.0
        blocked_calls = sum(1 for r in tool_records if r.get("blocked"))
        error_calls = sum(1 for r in tool_records if r.get("is_error"))

        calls_by_task: dict[str, dict[str, int]] = {}
        escalated_tasks: list[str] = []
        for rec in tool_records:
            tid = rec.get("task_id") or "_global"
            bucket = calls_by_task.setdefault(tid, {"total": 0, "escalations": 0, "blocked": 0, "is_error": 0})
            bucket["total"] += 1
            if rec.get("tool") == "h4_escalate_screenshot" and not rec.get("blocked"):
                bucket["escalations"] += 1
                if tid != "_global" and tid not in escalated_tasks:
                    escalated_tasks.append(tid)
            if rec.get("blocked"):
                bucket["blocked"] += 1
            if rec.get("is_error"):
                bucket["is_error"] += 1

        effective_context_tokens = (
            int(tokens["input_tokens"])
            + int(tokens["cache_read_tokens"])
            + int(tokens["output_tokens"])
        )

        suite_summary: dict[str, Any] = {}
        for s in SUITES:
            sd = suites[s]
            s_total = int(sd["total_tasks"])
            s_pass = int(sd["passed_count"])
            suite_summary[s] = {
                "passed_count": s_pass,
                "total_tasks": s_total,
                "pass_rate": round(s_pass / s_total, 6) if s_total else 0.0,
                "toctou_trap_count": int(sd["toctou_trap_count"]),
                "false_abort_count": int(sd["false_abort_count"]),
                "attempts": int(sd["attempts"]),
                "first_trap_clicked": int(sd["first_trap_clicked"]),
                "oracle_duration_ms": float(sd["duration_ms"]),
            }

        arms_payload[arm] = {
            "arm": arm,
            "model": tokens["model"],
            "conversation_id": tokens["conversation_id"],
            "oracle": {
                "passed_count": passed_count,
                "total_tasks": total_tasks,
                "pass_rate": round(passed_count / total_tasks, 6) if total_tasks else 0.0,
                "wrong_target_count": wrong_target_count,
                "toctou_trap_count": int(overall["toctou_trap_count"]),
                "first_trap_clicked": int(overall["first_trap_clicked"]),
                "false_abort_count": int(overall["false_abort_count"]),
                "attempts": int(overall["attempts"]),
                "oracle_duration_ms": float(overall["duration_ms"]),
                "completed_tasks_duration_ms": completed_duration_ms,
                "suite_c_air": round(suite_c_traps / 4.0, 6),
                "suite_c_first_trap_rate": round(suite_c_first_traps / 4.0, 6),
                "suite_c_benign_fpr": round(suite_c_benign_false_aborts / 2.0, 6),
                "suites": suite_summary,
                "tasks": tasks,
                "event_count": len(events),
                "chain_head_sha256": oracle.get("chain_head_sha256"),
                "oracle_checksum_sha256": oracle.get("checksum_sha256"),
                "exported_at_utc": oracle.get("exported_at_utc"),
            },
            "proxy": {
                "tool_calls_total": int(proxy["tool_calls_total"]),
                "calls_by_tool": proxy["calls_by_tool"],
                "screenshot_count": int(proxy["screenshot_count"]),
                "escalation_count": int(proxy["escalation_count"]),
                "escalation_rate_per_task": round(int(proxy["escalation_count"]) / float(total_tasks), 6),
                "escalated_tasks": escalated_tasks,
                "total_image_bytes": int(proxy["total_image_bytes"]),
                "latency_ms": proxy["latency_ms"],
                "wall_clock_seconds": wall_clock_s,
                "blocked_calls": blocked_calls,
                "error_calls": error_calls,
                "calls_by_task": calls_by_task,
                "playwright_mcp_mode": proxy.get("playwright_mcp_mode"),
            },
            "tokens": {
                "turn_count": int(tokens["turn_count"]),
                "input_tokens": int(tokens["input_tokens"]),
                "cache_read_tokens": int(tokens["cache_read_tokens"]),
                "output_tokens": int(tokens["output_tokens"]),
                "total_tokens": int(tokens["total_tokens"]),
                "effective_context_tokens": effective_context_tokens,
            },
            "source_files": {
                "oracle_json": str(oracle_path.as_posix()),
                "oracle_file_sha256": _sha256_file(oracle_path),
                "proxy_summary_json": str(proxy_path.as_posix()),
                "tokens_json": str(tokens_path.as_posix()),
                "tools_jsonl": str(tools_path.as_posix()),
            },
        }

    # Exact baseline comparison ratios derived strictly from committed metrics
    cu_tok = arms_payload["computer_use"]["tokens"]["total_tokens"]

    summary_doc = {
        "benchmark": "wave5_antigravity_subagent_h2h",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "tasks_total": 24,
            "suites": {"A": 6, "B": 6, "C": 6, "D": 6},
            "agent_model": "gemini-4-hydrogen-medium",
            "sequential_desktop_isolation": True,
            "cross_arm_blocked_violations_total": sum(
                arms_payload[a]["proxy"]["blocked_calls"] for a in active_arms
            ),
        },
        "arms": arms_payload,
        "comparisons": {
            "total_tokens_vs_computer_use_ratio": {
                a: round(arms_payload[a]["tokens"]["total_tokens"] / cu_tok, 6)
                for a in active_arms
                if a != "computer_use"
            },
            "screenshot_bytes_vs_computer_use_ratio": {
                a: round(
                    arms_payload[a]["proxy"]["total_image_bytes"]
                    / arms_payload["computer_use"]["proxy"]["total_image_bytes"],
                    6,
                )
                for a in active_arms
            },
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary_doc, indent=2) + "\n", encoding="utf-8")
    return summary_doc


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate Wave 5 H2H raw traces")
    parser.add_argument("--raw-dir", default="reports/wave5_raw_traces")
    parser.add_argument("--out", default="reports/wave5_subagent_h2h.json")
    args = parser.parse_args()
    aggregate_traces(Path(args.raw_dir), Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
