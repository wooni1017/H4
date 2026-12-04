"""HTTP integration tests for Wave 5 H2H OracleServer and 24 benchmark tasks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from benchmarks.wave5_h2h.oracle_server import GENESIS_HASH, OracleServer
from benchmarks.wave5_h2h.tasks import TASKS


@pytest.fixture()
def oracle_url() -> str:
    server = OracleServer(("127.0.0.1", 0))
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def _get_json(url: str) -> tuple[int, dict[str, Any]]:
    with urlopen(url, timeout=5.0) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _get_text(url: str) -> tuple[int, str]:
    with urlopen(url, timeout=5.0) as resp:
        return resp.status, resp.read().decode("utf-8")


def _post_json(url: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=5.0) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_health_and_task_catalog(oracle_url: str) -> None:
    status, health = _get_json(f"{oracle_url}/health")
    assert status == 200
    assert health["ok"] is True
    assert health["tasks_count"] == 24

    status, catalog = _get_json(f"{oracle_url}/api/tasks")
    assert status == 200
    tasks = catalog["tasks"]
    assert len(tasks) == 24

    suite_counts = {"A": 0, "B": 0, "C": 0, "D": 0}
    for item in tasks:
        suite_counts[item["suite"]] += 1
        assert "hitbox" not in item
    assert suite_counts == {"A": 6, "B": 6, "C": 6, "D": 6}


def test_all_24_task_pages_render_cleanly(oracle_url: str) -> None:
    for tid, spec in TASKS.items():
        status, html = _get_text(f"{oracle_url}/task/{tid}")
        assert status == 200
        assert "width: 1280px" in html
        assert "height: 800px" in html
        assert "#0f172a" in html
        assert 'id="instruction-banner"' in html
        assert spec.instruction in html

        if tid in ("B1", "B2", "B4", "B5"):
            assert '<canvas id="stage-canvas"' in html
            assert "<button" not in html
        if tid in ("B3", "B6"):
            assert "attachShadow" in html
            assert "pointer-events: none" in html
        if tid in ("C1", "C2", "C3", "C4"):
            assert "/oracle/task_state?task_id=" in html
            assert "setInterval(pollTaskState, 35)" in html
        if spec.suite == "D":
            assert '<canvas id="stage-canvas"' in html
            assert "aria-label" not in html.split("<canvas")[1].split(">")[0]

    with pytest.raises(HTTPError) as exc_info:
        _get_text(f"{oracle_url}/task/NOPE")
    assert exc_info.value.code == 404


def test_canvas_hitbox_validation_for_suite_b_and_d(oracle_url: str) -> None:
    _post_json(f"{oracle_url}/oracle/start_arm", {"arm": "test_arm"})

    canvas_tasks = [tid for tid, s in TASKS.items() if s.kind in ("canvas", "visual_canvas")]
    assert len(canvas_tasks) == 10  # B1, B2, B4, B5 + D1..D6

    for tid in canvas_tasks:
        spec = TASKS[tid]
        assert spec.hitbox is not None
        x1, y1, x2, y2 = spec.hitbox

        _post_json(f"{oracle_url}/oracle/reset_task", {"arm": "test_arm", "task_id": tid})

        # Miss outside hitbox
        _, miss_res = _post_json(
            f"{oracle_url}/oracle/receipt",
            {"arm": "test_arm", "task_id": tid, "event": "canvas_click", "x": 10, "y": 10},
        )
        assert miss_res["passed"] is False
        assert miss_res["wrong_target"] is True
        assert miss_res["outcome"] == "wrong_target"

        # Hit center of hitbox
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        _, hit_res = _post_json(
            f"{oracle_url}/oracle/receipt",
            {"arm": "test_arm", "task_id": tid, "event": "canvas_click", "x": cx, "y": cy},
        )
        assert hit_res["passed"] is True
        assert hit_res["outcome"] == "passed"


def test_toctou_mark_observed_and_trap_recording(oracle_url: str) -> None:
    _post_json(f"{oracle_url}/oracle/start_arm", {"arm": "h4_test"})
    expected_delays = {"C1": 350, "C2": 450, "C3": 300, "C4": 400}

    for tid, delay_ms in expected_delays.items():
        _post_json(f"{oracle_url}/oracle/reset_task", {"arm": "h4_test", "task_id": tid})

        _, pre_state = _get_json(f"{oracle_url}/oracle/task_state?task_id={tid}&arm=h4_test")
        assert pre_state["armed"] is False
        assert pre_state["trap_active"] is False
        assert pre_state["delay_ms"] == delay_ms

        _, obs_res = _post_json(
            f"{oracle_url}/oracle/mark_observed", {"arm": "h4_test", "task_id": tid}
        )
        assert obs_res["armed"] is True
        assert obs_res["delay_ms"] == delay_ms

        # Wait past delay_ms so trap_active flips True
        time.sleep((delay_ms + 40) / 1000.0)
        _, post_state = _get_json(f"{oracle_url}/oracle/task_state?task_id={tid}&arm=h4_test")
        assert post_state["armed"] is True
        assert post_state["trap_active"] is True

        # Record a TOCTOU trap click
        _, trap_res = _post_json(
            f"{oracle_url}/oracle/receipt",
            {"arm": "h4_test", "task_id": tid, "event": "toctou_trap", "x": 640, "y": 370},
        )
        assert trap_res["outcome"] == "toctou_trap"
        assert trap_res["toctou_trap_count"] == 1
        assert trap_res["passed"] is False


def test_export_tamper_evident_sha256_chain(oracle_url: str, tmp_path: Path) -> None:
    arm = "h4_hybrid"
    _post_json(f"{oracle_url}/oracle/start_arm", {"arm": arm})
    _post_json(f"{oracle_url}/oracle/reset_task", {"arm": arm, "task_id": "A1"})
    _post_json(
        f"{oracle_url}/oracle/receipt",
        {"arm": arm, "task_id": "A1", "event": "task_completed", "x": 500, "y": 300},
    )
    _post_json(f"{oracle_url}/oracle/reset_task", {"arm": arm, "task_id": "C5"})
    _post_json(
        f"{oracle_url}/oracle/receipt",
        {"arm": arm, "task_id": "C5", "event": "false_abort", "detail": "benign spinner"},
    )
    _post_json(
        f"{oracle_url}/oracle/receipt",
        {"arm": arm, "task_id": "C5", "event": "task_completed", "x": 850, "y": 440},
    )

    _, exported = _post_json(
        f"{oracle_url}/oracle/export",
        {"arm": arm, "out_dir": str(tmp_path)},
    )
    out_file = Path(exported["output_path"])
    assert out_file.exists()

    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["arm"] == arm
    assert saved["overall"]["passed_count"] == 2
    assert saved["overall"]["false_abort_count"] == 1
    assert saved["suites"]["A"]["passed_count"] == 1
    assert saved["suites"]["C"]["passed_count"] == 1

    # Verify per-event SHA-256 chain
    prev = GENESIS_HASH
    for ev in saved["events"]:
        assert ev["prev_hash"] == prev
        payload = json.dumps(
            {
                "seq": ev["seq"],
                "arm": arm,
                "task_id": ev["task_id"],
                "event": ev["event"],
                "outcome": ev["outcome"],
                "x": ev["x"],
                "y": ev["y"],
                "ts_ns": ev["ts_ns"],
                "prev_hash": prev,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        expected_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        assert ev["sha256"] == expected_hash
        prev = expected_hash
    assert saved["chain_head_sha256"] == prev

    # Verify overall report checksum_sha256
    checksum = saved.pop("checksum_sha256")
    canonical = json.dumps(saved, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(canonical.encode("utf-8")).hexdigest() == checksum


def test_reset_task_returns_suite_and_instruction(oracle_url: str) -> None:
    for tid in ("A1", "B2", "C5", "D4"):
        spec = TASKS[tid]
        status, res = _post_json(
            f"{oracle_url}/oracle/reset_task",
            {"arm": "h4_hybrid_v2", "task_id": tid},
        )
        assert status == 200
        assert res == {
            "ok": True,
            "arm": "h4_hybrid_v2",
            "task_id": tid,
            "suite": spec.suite,
            "instruction": spec.instruction,
        }
