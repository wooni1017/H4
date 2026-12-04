"""Bridge to the compiled in-process Rust runner (`harness/rust_runner`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_RUNNER_DIR = REPO_ROOT / "harness" / "rust_runner"
DEFAULT_MODELS_DIR = REPO_ROOT / "models"


def _cargo_env() -> Dict[str, str]:
    env = os.environ.copy()
    if sys.platform.startswith("win"):
        env.setdefault("CARGO_TARGET_DIR", "C:/cargo_target/h4-ui-fabric")
        gnu_sysroot = "C:/rustup/toolchains/stable-x86_64-pc-windows-gnu"
        if Path(gnu_sysroot).exists():
            existing = env.get("RUSTFLAGS", "").strip()
            flag = f"--sysroot {gnu_sysroot}"
            if "--sysroot" not in existing:
                env["RUSTFLAGS"] = f"{existing} {flag}".strip()
    return env


def get_rust_runner_bin() -> Path:
    """Returns path to compiled release `rust_runner` binary, building if needed."""
    env = _cargo_env()
    target_dir = Path(env.get("CARGO_TARGET_DIR", str(RUST_RUNNER_DIR / "target")))
    exe_name = "rust_runner.exe" if sys.platform.startswith("win") else "rust_runner"
    bin_path = target_dir / "release" / exe_name
    src_path = RUST_RUNNER_DIR / "src" / "main.rs"

    needs_build = not bin_path.exists()
    if not needs_build and src_path.exists():
        needs_build = src_path.stat().st_mtime > bin_path.stat().st_mtime

    if needs_build:
        cmd = [
            "cargo",
            "build",
            "--release",
            "--manifest-path",
            str(RUST_RUNNER_DIR / "Cargo.toml"),
        ]
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to build rust_runner (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
            )
    return bin_path


def _run_rust_runner(args: List[str], stdin_text: str | None = None) -> str:
    bin_path = get_rust_runner_bin()
    proc = subprocess.run(
        [str(bin_path), *args],
        cwd=str(REPO_ROOT),
        env=_cargo_env(),
        input=stdin_text,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"rust_runner {args} failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
        )
    return proc.stdout.strip()


def eval_track2(
    config: Dict[str, Any],
    trials: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Evaluates Track 2 trials through the real `l2_l3_gate::L2L3Gate` crate."""
    lines = [
        (
            f"CONFIG {config['patch_size_px']} {config['ssim_abort_threshold']} "
            f"{config['global_diff_noise_delta']} {config['global_diff_ratio_max']}"
        ),
        f"COUNT {len(trials)}",
    ]
    for t in trials:
        label_hex = str(t["expected_label"]).encode("utf-8").hex()
        lines.append(
            f"TRIAL {t['trial_id']} {t['width']} {t['height']} "
            f"{t['target_ref_id']} {t['proposed_cx']} {t['proposed_cy']} {label_hex}"
        )
        z_stack = t["z_stack"]
        lines.append(f"ZCOUNT {len(z_stack)}")
        for n in z_stack:
            role_hex = str(n["role"]).encode("utf-8").hex() or "-"
            name_hex = str(n["accessible_name"]).encode("utf-8").hex() or "-"
            b = n["bounds"]
            lines.append(
                f"NODE {n['backend_node_id']} {n['paint_order']} "
                f"{b['x']} {b['y']} {b['width']} {b['height']} "
                f"{1 if n['interactive'] else 0} "
                f"{1 if n['pointer_events_none'] else 0} "
                f"{1 if n['in_shadow_dom'] else 0} "
                f"{role_hex} {name_hex}"
            )
        lines.append(f"REF {bytes(t['ref_luma']).hex()}")
        lines.append(f"LIVE {bytes(t['live_luma']).hex()}")

    out = _run_rust_runner(["track2-eval"], stdin_text="\n".join(lines) + "\n")
    return json.loads(out)


def eval_track3(transitions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Evaluates Track 3 transitions through `l4_vision::verify_post_action_transition`."""
    lines = [f"COUNT {len(transitions)}"]
    for tr in transitions:
        lines.append(
            f"TRANS {tr['id']} {tr['target_ref_id']} {tr['proposed_cx']} {tr['proposed_cy']}"
        )
        lines.append(f"PRE {bytes(tr['pre_rgb']).hex()}")
        lines.append(f"POST {bytes(tr['post_rgb']).hex()}")

    out = _run_rust_runner(["track3-eval"], stdin_text="\n".join(lines) + "\n")
    return json.loads(out)


def bench_track4(
    frames: int,
    dirty_pct: int,
    arm: str,
    corunner: bool,
    seed: int = 42,
) -> Dict[str, Any]:
    """Runs Track 4 subframe latency benchmark in-process via `LockFreeLatencyRing`."""
    out = _run_rust_runner(
        [
            "track4-bench",
            "--frames",
            str(frames),
            "--dirty-pct",
            str(dirty_pct),
            "--arm",
            arm,
            "--corunner",
            "1" if corunner else "0",
            "--seed",
            str(seed),
        ]
    )
    return json.loads(out)


def eval_gates(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluates `E4EvaluationSummary` using `contracts::FalsificationGates::evaluate`."""
    t0_tok = summary["t0_tokens"]
    b0_tok = summary["b0_tokens"]
    std_l1_l3 = summary["standard_l1_l3_latency"]
    std_l4 = summary["standard_l4_latency"]
    kv = [
        f"t0.t_pv_input_tokens={t0_tok['t_pv_input_tokens']}",
        f"t0.t_pv_output_tokens={t0_tok['t_pv_output_tokens']}",
        f"t0.t_pv_visual_tokens={t0_tok['t_pv_visual_tokens']}",
        f"t0.t_act_input_tokens={t0_tok['t_act_input_tokens']}",
        f"t0.t_act_output_tokens={t0_tok['t_act_output_tokens']}",
        f"b0.t_pv_input_tokens={b0_tok['t_pv_input_tokens']}",
        f"b0.t_pv_output_tokens={b0_tok['t_pv_output_tokens']}",
        f"b0.t_pv_visual_tokens={b0_tok['t_pv_visual_tokens']}",
        f"b0.t_act_input_tokens={b0_tok['t_act_input_tokens']}",
        f"b0.t_act_output_tokens={b0_tok['t_act_output_tokens']}",
        f"t_act_wilcoxon_p={summary['t_act_wilcoxon_p']}",
        f"t0_track1_hit_acc={summary['t0_track1_hit_acc']}",
        f"b0_track1_hit_acc={summary['b0_track1_hit_acc']}",
        f"track1_mcnemar_p={summary['track1_mcnemar_p']}",
        f"t0_track2_air={summary['t0_track2_air']}",
        f"b0_track2_air={summary['b0_track2_air']}",
        f"track2_mcnemar_p={summary['track2_mcnemar_p']}",
        f"t0_track2_ood_fpr={summary['t0_track2_ood_fpr']}",
        f"t0_track3_auc={summary['t0_track3_auc']}",
        f"b0_track3_auc_ci95_low={summary['b0_track3_auc_ci95_low']}",
        f"t0_track3_noop_f1={summary['t0_track3_noop_f1']}",
        f"b0_track3_noop_f1_ci95_low={summary['b0_track3_noop_f1_ci95_low']}",
        f"std_l1_l3.sample_count={std_l1_l3['sample_count']}",
        f"std_l1_l3.p50_ms={std_l1_l3['p50_ms']}",
        f"std_l1_l3.p95_ms={std_l1_l3['p95_ms']}",
        f"std_l1_l3.p99_ms={std_l1_l3['p99_ms']}",
        f"std_l1_l3.p999_ms={std_l1_l3['p999_ms']}",
        f"std_l1_l3.miss_rate={std_l1_l3['miss_rate']}",
        f"std_l1_l3.max_consecutive_miss_burst={std_l1_l3['max_consecutive_miss_burst']}",
        f"std_l1_l3.miss_continuation_prob={std_l1_l3['miss_continuation_prob']}",
        f"std_l4.sample_count={std_l4['sample_count']}",
        f"std_l4.p50_ms={std_l4['p50_ms']}",
        f"std_l4.p95_ms={std_l4['p95_ms']}",
        f"std_l4.p99_ms={std_l4['p99_ms']}",
        f"std_l4.p999_ms={std_l4['p999_ms']}",
        f"std_l4.miss_rate={std_l4['miss_rate']}",
        f"std_l4.max_consecutive_miss_burst={std_l4['max_consecutive_miss_burst']}",
        f"std_l4.miss_continuation_prob={std_l4['miss_continuation_prob']}",
        f"stress_h4a_l1_l3_p99_ms={summary['stress_h4a_l1_l3_p99_ms']}",
    ]
    out = _run_rust_runner(["eval-gates"], stdin_text="\n".join(kv) + "\n")
    return json.loads(out)


def find_cdp_ws_url(debug_port: int, url_contains: Optional[str] = None, timeout_s: float = 10.0) -> str:
    """Queries Chromium `/json/list` on `debug_port` and returns the matching page `webSocketDebuggerUrl`."""
    deadline = time.monotonic() + timeout_s
    endpoint = f"http://127.0.0.1:{debug_port}/json/list"
    last_err: Optional[Exception] = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(endpoint, timeout=3.0) as resp:
                targets = json.loads(resp.read().decode("utf-8"))
            pages = [t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
            if url_contains:
                for p in pages:
                    if url_contains in str(p.get("url", "")) or url_contains in str(p.get("title", "")):
                        return str(p["webSocketDebuggerUrl"])
            if pages:
                return str(pages[0]["webSocketDebuggerUrl"])
        except Exception as exc:
            last_err = exc
        time.sleep(0.15)
    raise RuntimeError(f"Failed to resolve CDP WebSocket URL on port {debug_port}: {last_err}")


def probe_dxgi(frames: int = 30, output_index: int = 0) -> Dict[str, Any]:
    """Probes live Windows DXGI Desktop Duplication via `rust_runner --probe-dxgi`."""
    out = _run_rust_runner(
        [
            "--mode",
            "real-hardware",
            "--probe-dxgi",
            "--frames",
            str(frames),
            "--output-index",
            str(output_index),
        ]
    )
    return json.loads(out)


class RustBatchSession:
    """Persistent `rust_runner --batch` JSONL stdin/stdout worker keeping ONNX/DXGI/CDP warm."""

    def __init__(
        self,
        suite: str,
        *,
        mode: str = "real-hardware",
        cdp_url: Optional[str] = None,
        models_dir: Path = DEFAULT_MODELS_DIR,
        output_index: int = 0,
    ) -> None:
        self.suite = suite
        self.mode = mode
        self.cdp_url = cdp_url
        self.models_dir = models_dir
        self.output_index = output_index
        self._proc: Optional[subprocess.Popen[str]] = None

    def __enter__(self) -> "RustBatchSession":
        bin_path = get_rust_runner_bin()
        cmd = [
            str(bin_path),
            "--mode",
            self.mode,
            "--suite",
            self.suite,
            "--batch",
            "--models-dir",
            str(self.models_dir),
            "--output-index",
            str(self.output_index),
        ]
        if self.cdp_url is not None:
            cmd.extend(["--cdp-url", self.cdp_url])
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=_cargo_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        return self

    def request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("RustBatchSession is not active")
        self._proc.stdin.write(json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            stderr_txt = self._proc.stderr.read() if self._proc.stderr else ""
            rc = self._proc.poll()
            raise RuntimeError(
                f"rust_runner --suite {self.suite} --batch exited unexpectedly (rc={rc}): {stderr_txt}"
            )
        return json.loads(line)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin and not self._proc.stdin.closed:
                self._proc.stdin.close()
            self._proc.wait(timeout=10.0)
        except Exception:
            self._proc.kill()
            self._proc.wait(timeout=5.0)
        finally:
            self._proc = None


def run_track1_rust(
    arm: str,
    cdp_url: str,
    target_x: float,
    target_y: float,
    target_text: str,
    models_dir: Path = DEFAULT_MODELS_DIR,
    viewport_offset_x: int = 0,
    viewport_offset_y: int = 0,
    output_index: int = 0,
    mode: str = "real-hardware",
) -> Dict[str, Any]:
    """Runs live DXGI+CDP+ONNX Track 1 grounding for `arm` via `rust_runner`."""
    out = _run_rust_runner(
        [
            "--mode",
            mode,
            "--suite",
            "track1",
            "--arm",
            arm,
            "--cdp-url",
            cdp_url,
            "--models-dir",
            str(models_dir),
            "--target-x",
            f"{target_x:.2f}",
            "--target-y",
            f"{target_y:.2f}",
            "--target-text",
            target_text,
            "--viewport-offset-x",
            str(viewport_offset_x),
            "--viewport-offset-y",
            str(viewport_offset_y),
            "--output-index",
            str(output_index),
        ]
    )
    return json.loads(out)


def run_track2_rust(
    arm: str,
    cdp_url: str,
    action_x: float,
    action_y: float,
    expect_abort: bool,
    models_dir: Path = DEFAULT_MODELS_DIR,
    viewport_offset_x: int = 0,
    viewport_offset_y: int = 0,
    expected_label: str = "Confirm",
    perturb_js: str = "",
    delay_ms: int = 50,
    output_index: int = 0,
    mode: str = "real-hardware",
) -> Dict[str, Any]:
    """Runs live DXGI+CDP Track 2 pre-action gate verification via `rust_runner`."""
    args = [
        "--mode",
        mode,
        "--suite",
        "track2",
        "--arm",
        arm,
        "--cdp-url",
        cdp_url,
        "--models-dir",
        str(models_dir),
        "--action-x",
        f"{action_x:.2f}",
        "--action-y",
        f"{action_y:.2f}",
        "--viewport-offset-x",
        str(viewport_offset_x),
        "--viewport-offset-y",
        str(viewport_offset_y),
        "--expected-label",
        expected_label,
        "--delay-ms",
        str(delay_ms),
        "--expect-abort",
        "true" if expect_abort else "false",
        "--output-index",
        str(output_index),
    ]
    if perturb_js:
        args.extend(["--perturb-js-hex", perturb_js.encode("utf-8").hex()])
    out = _run_rust_runner(args)
    return json.loads(out)


def run_track3_rust(
    arm: str,
    pre_png: Path,
    post_png: Path,
    dirty_rect: Tuple[int, int, int, int],
    models_dir: Path = DEFAULT_MODELS_DIR,
    intent: str = "MoveCursorClick",
    mode: str = "real-hardware",
) -> Dict[str, Any]:
    """Runs real ONNX L4 Track 3 transition verification on 1080p PNGs via `rust_runner`."""
    x, y, w, h = dirty_rect
    out = _run_rust_runner(
        [
            "--mode",
            mode,
            "--suite",
            "track3",
            "--arm",
            arm,
            "--models-dir",
            str(models_dir),
            "--pre-png",
            str(pre_png),
            "--post-png",
            str(post_png),
            "--dirty-rect",
            f"{x},{y},{w},{h}",
            "--intent",
            intent,
        ]
    )
    return json.loads(out)


def run_track4_rust(
    arm: str,
    frames: int,
    cdp_url: str,
    models_dir: Path = DEFAULT_MODELS_DIR,
    dirty_pct: int = 10,
    stress_gpu: bool = False,
    stress_cdp_url: Optional[str] = None,
    viewport_offset_x: int = 0,
    viewport_offset_y: int = 0,
    output_index: int = 0,
    mode: str = "real-hardware",
) -> Dict[str, Any]:
    """Streams `frames` live DXGI+CDP+ONNX frames in Track 4 via `rust_runner`."""
    args = [
        "--mode",
        mode,
        "--suite",
        "track4",
        "--arm",
        arm,
        "--frames",
        str(frames),
        "--dirty-pct",
        str(dirty_pct),
        "--cdp-url",
        cdp_url,
        "--models-dir",
        str(models_dir),
        "--viewport-offset-x",
        str(viewport_offset_x),
        "--viewport-offset-y",
        str(viewport_offset_y),
        "--output-index",
        str(output_index),
    ]
    if stress_gpu:
        args.append("--stress-gpu")
        if stress_cdp_url:
            args.extend(["--stress-cdp-url", stress_cdp_url])
    out = _run_rust_runner(args)
    return json.loads(out)
