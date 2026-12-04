"""E4 4-Track Decoupled Falsification Harness CLI (`python -m harness.run_e4`)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import jsonschema

from .backends import BACKEND_ARMS, VALID_EXECUTION_MODES, FixedAgentPolicy
from .ollama_vlm import check_ollama_available, get_ollama_model
from .rust_bridge import REPO_ROOT, eval_gates
from .stats import holm_bonferroni
from .track1 import run_track1
from .track2 import run_track2
from .track3 import run_track3
from .track4 import run_track4

CONTRACTS_DIR = REPO_ROOT / "contracts"

PROVENANCE_BY_MODE: Dict[str, str] = {
    "dry-run": "SYNTHETIC_DRY_RUN",
    "real-hardware-pilot": "REAL_HARDWARE_PILOT_OLLAMA",
    "real-hardware": "REAL_HARDWARE_OLLAMA",
}


def validate_verdict_report(report: Dict[str, Any]) -> None:
    """Validates `report` against `contracts/ipc_schema.json#/$defs/E4VerdictReport`."""
    schema_doc = json.loads((CONTRACTS_DIR / "ipc_schema.json").read_text(encoding="utf-8"))
    target_schema = {
        "$schema": schema_doc["$schema"],
        "$defs": schema_doc["$defs"],
        "$ref": "#/$defs/E4VerdictReport",
    }
    jsonschema.validate(instance=report, schema=target_schema)


def run_e4_pipeline(
    dry_run: bool = True,
    seed: int = 20261129,
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Executes all 4 tracks with paired backend swap and evaluates F1-F4 gates."""
    resolved_mode = mode or ("dry-run" if dry_run else "real-hardware")
    if resolved_mode not in VALID_EXECUTION_MODES:
        raise ValueError(f"Unsupported execution mode: {resolved_mode}")

    policy = FixedAgentPolicy(seed=seed)
    gates_doc = json.loads((CONTRACTS_DIR / "falsification_gates.json").read_text(encoding="utf-8"))
    gates = gates_doc["gates"]

    ollama_model = get_ollama_model() if resolved_mode != "dry-run" else "none (dry-run)"
    ollama_digest = check_ollama_available() if resolved_mode != "dry-run" else "synthetic-dry-run"

    t1 = run_track1(policy, dry_run=(resolved_mode == "dry-run"), mode=resolved_mode)
    t2 = run_track2(policy, mode=resolved_mode)
    t3 = run_track3(policy, mode=resolved_mode)
    t4 = run_track4(
        policy,
        dry_run=(resolved_mode == "dry-run"),
        mode=resolved_mode,
        track_results={"track1": t1, "track2": t2, "track3": t3},
    )

    gpu_adapter = (
        t4.get("gpu_adapter")
        or t1.get("gpu_adapter")
        or t3.get("gpu_adapter")
        or ("synthetic-dry-run" if resolved_mode == "dry-run" else "unknown")
    )

    raw_p = [
        t4["t_act_wilcoxon_p"],
        t1["t0_vs_b0_mcnemar_p"],
        t2["t0_vs_b0_mcnemar_p"],
    ]
    adj_p = holm_bonferroni(raw_p)

    summary: Dict[str, Any] = {
        "t0_tokens": t4["token_ledgers"]["T0H4Full"],
        "b0_tokens": t4["token_ledgers"]["B0VerifyScreenshotVerify"],
        "t_act_wilcoxon_p": adj_p[0],
        "t0_track1_hit_acc": t1["arms"]["T0H4Full"]["hit_accuracy"],
        "b0_track1_hit_acc": t1["arms"]["B0VerifyScreenshotVerify"]["hit_accuracy"],
        "track1_mcnemar_p": adj_p[1],
        "t0_track2_air": t2["arms"]["T0H4Full"]["air"],
        "b0_track2_air": t2["arms"]["B0VerifyScreenshotVerify"]["air"],
        "track2_mcnemar_p": adj_p[2],
        "t0_track2_ood_fpr": t2["arms"]["T0H4Full"]["ood_benign_fpr"],
        "t0_track3_auc": t3["arms"]["T0H4Full"]["roc_auc"],
        "b0_track3_auc_ci95_low": t3["arms"]["B0VerifyScreenshotVerify"]["roc_auc_ci95"][0],
        "t0_track3_noop_f1": t3["arms"]["T0H4Full"]["noop_f1"],
        "b0_track3_noop_f1_ci95_low": t3["arms"]["B0VerifyScreenshotVerify"]["noop_f1_ci95"][0],
        "standard_l1_l3_latency": t4["standard_l1_l3_latency"],
        "standard_l4_latency": t4["standard_l4_latency"],
        "stress_h4a_l1_l3_p99_ms": t4["stress_h4a_l1_l3_p99_ms"],
    }

    ruling_obj = eval_gates(summary)

    arms_agg: Dict[str, Any] = {}
    for arm in BACKEND_ARMS:
        arms_agg[arm] = {
            "track1": t1["arms"][arm],
            "track2": t2["arms"][arm],
            "track3": t3["arms"][arm],
            "tokens": t4["token_ledgers"][arm],
        }

    report: Dict[str, Any] = {
        "ruling": ruling_obj["ruling"],
        "triggered_gates": ruling_obj["triggered_gates"],
        "provenance": PROVENANCE_BY_MODE[resolved_mode],
        "execution_mode": resolved_mode,
        "ollama_model": ollama_model,
        "ollama_model_digest": ollama_digest,
        "gpu_adapter": gpu_adapter,
        "gates": gates,
        "summary": summary,
        "arms": arms_agg,
        "tracks": {
            "track1": t1,
            "track2": t2,
            "track3": t3,
            "track4": t4,
            "statistics": {
                "holm_bonferroni_raw_p": {
                    "t_act_wilcoxon_p": raw_p[0],
                    "track1_mcnemar_p": raw_p[1],
                    "track2_mcnemar_p": raw_p[2],
                },
                "holm_bonferroni_adjusted_p": {
                    "t_act_wilcoxon_p": adj_p[0],
                    "track1_mcnemar_p": adj_p[1],
                    "track2_mcnemar_p": adj_p[2],
                },
            },
        },
        "metadata": {
            "protocol": "E4",
            "hypothesis": "H4",
            "mode": resolved_mode,
            "policy_id": policy.policy_id,
            "seed": policy.seed,
            "k_repeats": policy.k_repeats if resolved_mode != "real-hardware-pilot" else 1,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
    }

    validate_verdict_report(report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="E4 4-Track Decoupled Falsification Harness")
    parser.add_argument(
        "--mode",
        choices=list(VALID_EXECUTION_MODES),
        default=None,
        help="Execution mode: dry-run (CI smoke), real-hardware-pilot, or real-hardware",
    )
    legacy = parser.add_mutually_exclusive_group()
    legacy.add_argument("--dry-run", action="store_true", help="Alias for --mode dry-run")
    legacy.add_argument("--full", action="store_true", help="Alias for --mode real-hardware")
    parser.add_argument("--seed", type=int, default=20261129, help="Fixed policy RNG seed")
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args()

    resolved_mode = args.mode
    if resolved_mode is None:
        resolved_mode = "real-hardware" if args.full else "dry-run"

    report = run_e4_pipeline(
        dry_run=(resolved_mode == "dry-run"),
        seed=args.seed,
        mode=resolved_mode,
    )
    payload = json.dumps(report, indent=2)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
        print(f"E4 report written to {args.output} (ruling={report['ruling']}, provenance={report['provenance']})")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
