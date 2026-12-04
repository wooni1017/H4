#!/usr/bin/env python3
"""
Phase 0 Executable Dependency & Contract Checker (`contracts/check_deps.py`).

Validates:
1. `contracts/types.rs` unit tests + `contracts/ipc_schema.json` + `contracts/falsification_gates.json` parity.
2. Workspace compilation & unit-test contracts across `crates/l1_tap`, `crates/l2_l3_gate`, `crates/l4_vision`.
3. Cross-crate trait implementation presence (`CompositorTap`, `StateCacheAndGate`, `LocalVisionFallback`).
4. Zero-token static audit: forbids any cloud LLM/VLM SDK dependencies or endpoints inside `crates/`.
5. Hot-path hygiene audit: forbids stdout/stderr/file-I/O inside timed hot-path modules.
6. Harness contract check (Track 1-4, B0-B3, T0-T4) when `--stage harness` or `--all` is run on Wave 2.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACTS_DIR = REPO_ROOT / "contracts"
CRATES_DIR = REPO_ROOT / "crates"
HARNESS_DIR = REPO_ROOT / "harness"

FORBIDDEN_CRATE_DEPS = [
    "openai",
    "anthropic",
    "async-openai",
    "gemini",
    "google-generativeai",
    "google-genai",
    "vertexai",
    "aws-sdk-bedrock",
    "bedrock",
    "cohere",
    "mistral",
    "litellm",
    "langchain",
    "llamaindex",
    "together",
    "groq",
    "huggingface-hub",
    "ollama",
]

FORBIDDEN_URL_PATTERNS = [
    r"api\.openai\.com",
    r"api\.anthropic\.com",
    r"generativelanguage\.googleapis\.com",
    r"aiplatform\.googleapis\.com",
    r"bedrock-runtime",
    r":11434/api/",
]

FORBIDDEN_L2_L3_PATTERNS = [
    r"som_overlay",
    r"set_of_mark_overlay",
]

EXPECTED_STRUCTS = [
    "RectI32",
    "AccessibilityCoverage",
    "PaintOrderNode",
    "DirtyRectEvent",
    "LatencySample",
    "StateFingerprint4",
    "CacheDecision",
    "PreActionGateConfig",
    "ActionIntent",
    "AbortReason",
    "PreActionVerdict",
    "ThrottleMode",
    "LocalUiDetection",
    "LocalVisionPatch",
    "PostActionTransitionVerdict",
    "BackendArm",
    "TokenLedger",
    "TailLatencyStats",
    "FalsificationGates",
    "E4EvaluationSummary",
    "HypothesisRuling",
    "E4VerdictReport",
]

STAGE_TRAITS: Dict[str, Tuple[str, str, str]] = {
    "l1": ("l1_tap", "crates/l1_tap", "CompositorTap"),
    "l2_l3": ("l2_l3_gate", "crates/l2_l3_gate", "StateCacheAndGate"),
    "l4": ("l4_vision", "crates/l4_vision", "LocalVisionFallback"),
}


def cargo_env() -> Dict[str, str]:
    env = os.environ.copy()
    if sys.platform.startswith("win"):
        # Ensure GNU ld.exe never chokes on non-ASCII user directory paths.
        env.setdefault("CARGO_TARGET_DIR", "C:/cargo_target/h4-ui-fabric")
        gnu_sysroot = "C:/rustup/toolchains/stable-x86_64-pc-windows-gnu"
        if Path(gnu_sysroot).exists():
            existing = env.get("RUSTFLAGS", "").strip()
            flag = f"--sysroot {gnu_sysroot} -C link-arg=-lshell32 -C link-arg=-lole32"
            if "--sysroot" not in existing:
                env["RUSTFLAGS"] = f"{existing} {flag}".strip()
    return env


def run_cmd(cmd: List[str], cwd: Path | None = None) -> Tuple[int, str, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd or REPO_ROOT),
        env=cargo_env(),
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout, proc.stderr


def check_contracts_parity() -> List[str]:
    errors: List[str] = []
    types_rs = (CONTRACTS_DIR / "types.rs").read_text(encoding="utf-8")
    schema_path = CONTRACTS_DIR / "ipc_schema.json"
    gates_path = CONTRACTS_DIR / "falsification_gates.json"

    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"Failed to parse {schema_path}: {exc}"]

    try:
        import jsonschema  # type: ignore

        jsonschema.Draft202012Validator.check_schema(schema)
    except ImportError:
        pass
    except Exception as exc:
        errors.append(f"Invalid JSON Schema in ipc_schema.json: {exc}")

    defs = schema.get("$defs", {})
    for name in EXPECTED_STRUCTS:
        if name not in defs:
            errors.append(f"ipc_schema.json missing $defs.{name}")
        if name != "E4VerdictReport":
            if f"pub struct {name}" not in types_rs and f"pub enum {name}" not in types_rs:
                errors.append(f"contracts/types.rs missing type {name}")

    # Verify struct field parity between Rust source and ipc_schema.json
    rust_struct_fields = {
        "DirtyRectEvent": [
            "frame_id", "monotonic_ns", "viewport_width", "viewport_height",
            "dpi_scale_pct", "dirty_rects", "coverage", "mutated_nodes",
        ],
        "LatencySample": [
            "frame_id", "t_capture_ns", "t_l1_done_ns", "t_l2_l3_done_ns",
            "t_l4_done_ns", "dirty_area_bps", "flags", "_reserved",
        ],
        "StateFingerprint4": ["h_dom", "h_text", "h_frame", "crop_phash"],
        "PreActionVerdict": [
            "allow_dispatch", "snapped_cx", "snapped_cy", "snapped_node_id",
            "patch_ssim", "global_diff_ratio", "gate_latency_ns", "abort_reason",
        ],
        "LocalVisionPatch": [
            "frame_id", "source_dirty_rect", "throttle_mode", "detections", "inference_ns",
        ],
        "TokenLedger": [
            "t_pv_input_tokens", "t_pv_output_tokens", "t_pv_visual_tokens",
            "t_act_input_tokens", "t_act_output_tokens",
        ],
    }
    for sname, fields in rust_struct_fields.items():
        props = defs.get(sname, {}).get("properties", {})
        for field in fields:
            if field not in props:
                errors.append(f"ipc_schema.json $defs.{sname} missing field '{field}'")

    # Verify falsification_gates.json parity with contracts/types.rs constants
    try:
        gates_doc = json.loads(gates_path.read_text(encoding="utf-8"))
        gates = gates_doc.get("gates", {})
        expected_gates = {
            "max_t_pv_tokens": 0,
            "max_ood_benign_fpr": 0.02,
            "max_l1_l3_p99_ms": 16.6,
            "max_l4_p95_ms": 33.3,
            "max_consecutive_miss_burst_exclusive": 5,
            "alpha": 0.05,
        }
        for k, v in expected_gates.items():
            if gates.get(k) != v:
                errors.append(
                    f"falsification_gates.json gates.{k}={gates.get(k)!r}, expected {v!r}"
                )
    except Exception as exc:
        errors.append(f"Failed to validate falsification_gates.json: {exc}")

    # Run contracts unit tests via cargo
    rc, out, err = run_cmd(["cargo", "test", "-p", "contracts"])
    if rc != 0:
        errors.append(f"`cargo test -p contracts` failed (rc={rc}):\n{out}\n{err}")

    return errors


def is_crate_stub(crate_dir: Path) -> bool:
    rs_files = list((crate_dir / "src").rglob("*.rs")) if (crate_dir / "src").exists() else []
    if len(rs_files) != 1:
        return False
    lines = [
        ln.strip()
        for ln in rs_files[0].read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("//")
    ]
    return len(lines) == 0


def audit_zero_tokens_and_hot_path() -> List[str]:
    errors: List[str] = []
    if not CRATES_DIR.exists():
        return ["Missing crates/ directory"]

    for cargo_toml in CRATES_DIR.glob("*/Cargo.toml"):
        text = cargo_toml.read_text(encoding="utf-8").lower()
        for banned in FORBIDDEN_CRATE_DEPS:
            if re.search(rf'(?m)^\s*{re.escape(banned)}\s*=', text):
                errors.append(
                    f"F1 ZERO-TOKEN VIOLATION: banned LLM/VLM dependency '{banned}' in {cargo_toml}"
                )

    for rs_file in CRATES_DIR.rglob("*.rs"):
        rel = rs_file.relative_to(REPO_ROOT).as_posix()
        content = rs_file.read_text(encoding="utf-8")
        # Ignore lines inside #[cfg(test)] blocks for print checks, but check URLs everywhere
        for pat in FORBIDDEN_URL_PATTERNS:
            if re.search(pat, content, flags=re.IGNORECASE):
                errors.append(f"F1 ZERO-TOKEN VIOLATION: LLM endpoint pattern '{pat}' in {rel}")

        if "l2_l3_gate" in rel:
            for pat in FORBIDDEN_L2_L3_PATTERNS:
                if re.search(pat, content, flags=re.IGNORECASE):
                    errors.append(f"H4 VIOLATION: forbidden SoM overlay pattern '{pat}' in {rel}")

        # Split non-test code before `#[cfg(test)]` to verify zero stdout/disk I/O in production hot paths
        prod_code = content.split("#[cfg(test)]", 1)[0]
        if any(tag in rel for tag in ("l1_tap", "l2_l3_gate")):
            for io_pat in (r"\bprintln!\s*\(", r"\beprintln!\s*\(", r"\bdbg!\s*\(", r"std::io::stdout", r"std::fs::"):
                if re.search(io_pat, prod_code):
                    errors.append(
                        f"HOT-PATH HYGIENE VIOLATION: '{io_pat}' found in non-test hot-path file {rel}"
                    )

    return errors


def check_crate_stage(stage: str, require_implemented: bool = True) -> List[str]:
    errors: List[str] = []
    pkg_name, rel_dir, trait_name = STAGE_TRAITS[stage]
    crate_dir = REPO_ROOT / rel_dir

    cargo_toml = crate_dir / "Cargo.toml"
    if not cargo_toml.exists():
        return [f"Missing {cargo_toml}"]

    if "contracts" not in cargo_toml.read_text(encoding="utf-8"):
        errors.append(f"{cargo_toml} must depend on `contracts`")

    if is_crate_stub(crate_dir):
        if require_implemented:
            errors.append(f"{rel_dir} is still a Phase 0 stub; missing `impl {trait_name}`")
        return errors

    rs_sources = "\n".join(
        p.read_text(encoding="utf-8") for p in (crate_dir / "src").rglob("*.rs")
    )
    if not re.search(rf"impl(?:\s*<[^>]*>)?\s+(?:contracts::)?{trait_name}\s+for\b", rs_sources):
        errors.append(f"{rel_dir} does not implement `contracts::{trait_name}`")

    rc, out, err = run_cmd(["cargo", "test", "-p", pkg_name])
    if rc != 0:
        errors.append(f"`cargo test -p {pkg_name}` failed (rc={rc}):\n{out}\n{err}")

    return errors


def check_harness(require_implemented: bool = False) -> List[str]:
    errors: List[str] = []
    if not HARNESS_DIR.exists():
        return ["Missing harness/ directory"]
    py_files = list(HARNESS_DIR.rglob("*.py"))
    if not py_files:
        if require_implemented:
            errors.append("harness/ contains no Python implementation files")
        return errors

    # Verify syntax compilation of all harness Python files
    for py_file in py_files:
        rc, _, err = run_cmd([sys.executable, "-m", "py_compile", str(py_file)])
        if rc != 0:
            errors.append(f"Syntax error in {py_file}: {err}")

    return errors


def check_anti_mock() -> List[str]:
    """Static Wave 3 anti-mock verification across crates/, scripts/, and harness/."""
    errors: List[str] = []

    l4_toml = CRATES_DIR / "l4_vision" / "Cargo.toml"
    if not l4_toml.exists() or "ort" not in l4_toml.read_text(encoding="utf-8"):
        errors.append("WAVE3 ANTI-MOCK: crates/l4_vision/Cargo.toml must depend on `ort`")

    l4_sources = "\n".join(
        p.read_text(encoding="utf-8") for p in (CRATES_DIR / "l4_vision" / "src").rglob("*.rs")
    )
    if "struct OnnxRuntimeSession" not in l4_sources or not re.search(
        r"impl\s+(?:[\w:]+::)?OnnxVisionSession\s+for\s+OnnxRuntimeSession\b", l4_sources
    ):
        errors.append(
            "WAVE3 ANTI-MOCK: crates/l4_vision must implement `OnnxRuntimeSession` for `OnnxVisionSession`"
        )

    fetch_script = REPO_ROOT / "scripts" / "fetch_models.py"
    if not fetch_script.exists():
        errors.append("WAVE3 ANTI-MOCK: missing scripts/fetch_models.py")
    else:
        rc, _, err = run_cmd([sys.executable, "-m", "py_compile", str(fetch_script)])
        if rc != 0:
            errors.append(f"WAVE3 ANTI-MOCK: syntax error in scripts/fetch_models.py: {err}")

    ollama_client = HARNESS_DIR / "ollama_vlm.py"
    if not ollama_client.exists():
        errors.append("WAVE3 ANTI-MOCK: missing harness/ollama_vlm.py")
    else:
        otxt = ollama_client.read_text(encoding="utf-8")
        if "unload_ollama_model" not in otxt or "/api/chat" not in otxt or "keep_alive" not in otxt:
            errors.append(
                "WAVE3 ANTI-MOCK: harness/ollama_vlm.py missing /api/chat or unload_ollama_model (keep_alive: 0)"
            )

    runner_main = HARNESS_DIR / "rust_runner" / "src" / "main.rs"
    if not runner_main.exists():
        errors.append("WAVE3 ANTI-MOCK: missing harness/rust_runner/src/main.rs")
    else:
        rtxt = runner_main.read_text(encoding="utf-8")
        for sym in ("DxgiOutputDuplicationTap", "TcpWebSocketCdpTransport", "OnnxRuntimeSession"):
            if sym not in rtxt:
                errors.append(
                    f"WAVE3 ANTI-MOCK: harness/rust_runner/src/main.rs does not wire `{sym}`"
                )

    track3_py = HARNESS_DIR / "track3.py"
    if track3_py.exists():
        t3_non_test = track3_py.read_text(encoding="utf-8")
        for banned in ("11.016", "0.408", "1094.0"):
            if banned in t3_non_test:
                errors.append(
                    f"WAVE3 ANTI-MOCK: hardcoded constant '{banned}' still present in harness/track3.py"
                )

    track1_py = HARNESS_DIR / "track1.py"
    if track1_py.exists():
        t1_txt = track1_py.read_text(encoding="utf-8")
        if "real_hardware" not in t1_txt and "real-hardware" not in t1_txt:
            errors.append("WAVE3 ANTI-MOCK: harness/track1.py missing real-hardware execution path")

    backends_py = HARNESS_DIR / "backends.py"
    if backends_py.exists():
        b_txt = backends_py.read_text(encoding="utf-8")
        if "real" in b_txt and "720 * 2040" in b_txt and "real_hardware" not in b_txt:
            errors.append("WAVE3 ANTI-MOCK: analytical token formula 720 * 2040 in unguarded backends.py")

    track2_py = HARNESS_DIR / "track2.py"
    if track2_py.exists():
        t2_txt = track2_py.read_text(encoding="utf-8")
        # Detect the old benign FPR denominator bug dividing by malicious/total instead of benign_count
        if re.search(r"benign_false_positives\s*/\s*max\(\s*1\s*,\s*(?:len\(|total_)", t2_txt):
            errors.append("WAVE3 ANTI-MOCK: Track 2 benign FPR denominator bug still present")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="H4/E4 Executable Dependency & Contract Checker")
    parser.add_argument("--self-test", action="store_true", help="Verify Phase 0 contracts & schema")
    parser.add_argument(
        "--stage",
        choices=["l1", "l2_l3", "l4", "harness"],
        help="Validate a specific swarm stage",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Validate all contracts, zero-token invariants, implemented crates, and workspace tests",
    )
    parser.add_argument(
        "--strict-all",
        action="store_true",
        help="Require all Wave 1 crates and Wave 2 harness to be non-stub and passing",
    )
    parser.add_argument(
        "--anti-mock",
        action="store_true",
        help="Verify Wave 3 real-hardware wiring and fail-closed anti-mock invariants",
    )
    args = parser.parse_args()

    if not (args.self_test or args.stage or args.all or args.strict_all or args.anti_mock):
        args.all = True

    all_errors: List[str] = []
    all_errors.extend(check_contracts_parity())
    all_errors.extend(audit_zero_tokens_and_hot_path())

    if args.stage in STAGE_TRAITS:
        all_errors.extend(check_crate_stage(args.stage, require_implemented=True))
    elif args.stage == "harness":
        all_errors.extend(check_harness(require_implemented=True))

    if args.all or args.strict_all:
        for st in ("l1", "l2_l3", "l4"):
            all_errors.extend(check_crate_stage(st, require_implemented=args.strict_all))
        all_errors.extend(check_harness(require_implemented=args.strict_all))
        rc, out, err = run_cmd(["cargo", "test", "--workspace"])
        if rc != 0:
            all_errors.append(f"`cargo test --workspace` failed (rc={rc}):\n{out}\n{err}")

    if args.anti_mock:
        all_errors.extend(check_anti_mock())

    if all_errors:
        print("CHECK_DEPS FAILED:")
        for e in all_errors:
            print(f"  - {e}")
        return 1

    mode = (
        "anti-mock"
        if args.anti_mock
        else "strict-all"
        if args.strict_all
        else args.stage
        if args.stage
        else "all"
        if args.all
        else "self-test"
    )
    print(f"CHECK_DEPS PASSED ({mode})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
