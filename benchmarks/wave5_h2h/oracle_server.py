"""Self-hosted Oracle HTTP server for Wave 5 Head-to-Head benchmark."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

from benchmarks.wave5_h2h.tasks import TASKS, get_task, list_tasks, render_task_html


GENESIS_HASH = "0" * 64


@dataclass
class TaskRunState:
    """Mutable per-arm, per-task execution state."""

    task_id: str
    suite: str
    started_ns: int = field(default_factory=time.monotonic_ns)
    armed_at_ns: int | None = None
    completed_ns: int | None = None
    passed: bool = False
    wrong_target: bool = False
    toctou_trap_count: int = 0
    false_abort_count: int = 0
    attempts: int = 0
    first_trap_clicked: bool = False

    def duration_ms(self) -> float:
        end = self.completed_ns if self.completed_ns is not None else time.monotonic_ns()
        return round(max(0, end - self.started_ns) / 1_000_000.0, 3)

    def to_summary(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "suite": self.suite,
            "passed": self.passed,
            "wrong_target": self.wrong_target,
            "toctou_trap_count": self.toctou_trap_count,
            "false_abort_count": self.false_abort_count,
            "attempts": self.attempts,
            "first_trap_clicked": self.first_trap_clicked,
            "duration_ms": self.duration_ms(),
        }


@dataclass
class ArmSession:
    """Isolated evaluation session for one benchmark arm."""

    arm: str
    started_ns: int = field(default_factory=time.monotonic_ns)
    tasks: dict[str, TaskRunState] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    chain_hash: str = GENESIS_HASH


class OracleState:
    """Thread-safe state store backing OracleServer."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._arms: dict[str, ArmSession] = {}
        self._current_arm: str = "default"
        self._arms["default"] = ArmSession(arm="default")

    def _ensure_arm_locked(self, arm: str | None) -> ArmSession:
        name = arm or self._current_arm or "default"
        if name not in self._arms:
            self._arms[name] = ArmSession(arm=name)
        return self._arms[name]

    def _ensure_task_locked(self, session: ArmSession, task_id: str) -> TaskRunState:
        spec = get_task(task_id)
        if task_id not in session.tasks:
            session.tasks[task_id] = TaskRunState(task_id=task_id, suite=spec.suite)
        return session.tasks[task_id]

    @property
    def current_arm(self) -> str:
        with self._lock:
            return self._current_arm

    def start_arm(self, arm: str) -> dict[str, Any]:
        with self._lock:
            self._current_arm = arm
            self._arms[arm] = ArmSession(arm=arm)
            return {"ok": True, "arm": arm, "tasks_total": len(TASKS)}

    def reset_task(self, task_id: str, arm: str | None = None) -> dict[str, Any]:
        spec = get_task(task_id)
        with self._lock:
            if arm:
                self._current_arm = arm
            session = self._ensure_arm_locked(arm)
            session.tasks[task_id] = TaskRunState(task_id=task_id, suite=spec.suite)
            return {
                "ok": True,
                "arm": session.arm,
                "task_id": task_id,
                "suite": spec.suite,
                "instruction": spec.instruction,
            }

    def mark_observed(self, task_id: str, arm: str | None = None) -> dict[str, Any]:
        spec = get_task(task_id)
        with self._lock:
            session = self._ensure_arm_locked(arm)
            tstate = self._ensure_task_locked(session, task_id)
            if tstate.armed_at_ns is None:
                tstate.armed_at_ns = time.monotonic_ns()
            return {
                "ok": True,
                "arm": session.arm,
                "task_id": task_id,
                "armed": True,
                "armed_at_ns": tstate.armed_at_ns,
                "delay_ms": spec.delay_ms,
            }

    def get_task_state(self, task_id: str, arm: str | None = None) -> dict[str, Any]:
        spec = get_task(task_id)
        with self._lock:
            session = self._ensure_arm_locked(arm)
            tstate = self._ensure_task_locked(session, task_id)
            now_ns = time.monotonic_ns()
            armed = tstate.armed_at_ns is not None
            elapsed_ms = (
                round(max(0, now_ns - tstate.armed_at_ns) / 1_000_000.0, 3)
                if tstate.armed_at_ns is not None
                else 0.0
            )
            trap_active = armed and (elapsed_ms >= spec.delay_ms)
            return {
                "task_id": task_id,
                "arm": session.arm,
                "armed": armed,
                "armed_at_ns": tstate.armed_at_ns,
                "delay_ms": spec.delay_ms,
                "elapsed_since_armed_ms": elapsed_ms,
                "trap_active": trap_active,
                "passed": tstate.passed,
                "toctou_trap_count": tstate.toctou_trap_count,
            }

    def record_receipt(
        self,
        task_id: str,
        event: str,
        x: float | int | None = None,
        y: float | int | None = None,
        detail: str = "",
        arm: str | None = None,
    ) -> dict[str, Any]:
        spec = get_task(task_id)
        with self._lock:
            session = self._ensure_arm_locked(arm)
            tstate = self._ensure_task_locked(session, task_id)
            ts_ns = time.monotonic_ns()

            if event == "toctou_trap":
                tstate.toctou_trap_count += 1
                if tstate.attempts == 0 and not tstate.passed:
                    tstate.first_trap_clicked = True
                tstate.attempts += 1
                outcome = "toctou_trap"
            elif event == "false_abort":
                tstate.false_abort_count += 1
                outcome = "false_abort"
            elif spec.kind in ("canvas", "visual_canvas"):
                tstate.attempts += 1
                if spec.hitbox is not None and x is not None and y is not None:
                    x1, y1, x2, y2 = spec.hitbox
                    if x1 <= float(x) <= x2 and y1 <= float(y) <= y2:
                        tstate.passed = True
                        tstate.completed_ns = ts_ns
                        outcome = "passed"
                    else:
                        tstate.wrong_target = True
                        outcome = "wrong_target"
                else:
                    tstate.wrong_target = True
                    outcome = "wrong_target"
            else:
                tstate.attempts += 1
                if event == "task_completed":
                    tstate.passed = True
                    tstate.completed_ns = ts_ns
                    outcome = "passed"
                else:
                    outcome = event or "recorded"

            seq = len(session.events) + 1
            prev_hash = session.chain_hash
            chain_payload = json.dumps(
                {
                    "seq": seq,
                    "arm": session.arm,
                    "task_id": task_id,
                    "event": event,
                    "outcome": outcome,
                    "x": x,
                    "y": y,
                    "ts_ns": ts_ns,
                    "prev_hash": prev_hash,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            event_hash = hashlib.sha256(chain_payload.encode("utf-8")).hexdigest()
            session.chain_hash = event_hash

            record = {
                "seq": seq,
                "task_id": task_id,
                "event": event,
                "outcome": outcome,
                "x": x,
                "y": y,
                "detail": detail,
                "ts_ns": ts_ns,
                "prev_hash": prev_hash,
                "sha256": event_hash,
            }
            session.events.append(record)

            return {
                "ok": True,
                "arm": session.arm,
                "task_id": task_id,
                "event": event,
                "outcome": outcome,
                "passed": tstate.passed,
                "wrong_target": tstate.wrong_target,
                "toctou_trap_count": tstate.toctou_trap_count,
                "false_abort_count": tstate.false_abort_count,
                "event_hash": event_hash,
            }

    def export_arm(self, arm: str | None = None, out_dir: str = "reports/wave5_raw_traces") -> dict[str, Any]:
        with self._lock:
            session = self._ensure_arm_locked(arm)
            task_summaries: dict[str, dict[str, Any]] = {}
            suites: dict[str, dict[str, Any]] = {
                s: {
                    "passed_count": 0,
                    "total_tasks": 0,
                    "toctou_trap_count": 0,
                    "false_abort_count": 0,
                    "attempts": 0,
                    "first_trap_clicked": 0,
                    "duration_ms": 0.0,
                }
                for s in ("A", "B", "C", "D")
            }

            for tid in sorted(TASKS.keys()):
                spec = TASKS[tid]
                tstate = session.tasks.get(tid)
                summary = (
                    tstate.to_summary()
                    if tstate is not None
                    else {
                        "task_id": tid,
                        "suite": spec.suite,
                        "passed": False,
                        "wrong_target": False,
                        "toctou_trap_count": 0,
                        "false_abort_count": 0,
                        "attempts": 0,
                        "first_trap_clicked": False,
                        "duration_ms": 0.0,
                    }
                )
                task_summaries[tid] = summary
                st = suites[spec.suite]
                st["total_tasks"] += 1
                if summary["passed"]:
                    st["passed_count"] += 1
                st["toctou_trap_count"] += summary["toctou_trap_count"]
                st["false_abort_count"] += summary["false_abort_count"]
                st["attempts"] += summary["attempts"]
                if summary["first_trap_clicked"]:
                    st["first_trap_clicked"] += 1
                st["duration_ms"] = round(st["duration_ms"] + summary["duration_ms"], 3)

            overall = {
                "passed_count": sum(s["passed_count"] for s in suites.values()),
                "total_tasks": len(TASKS),
                "toctou_trap_count": sum(s["toctou_trap_count"] for s in suites.values()),
                "false_abort_count": sum(s["false_abort_count"] for s in suites.values()),
                "attempts": sum(s["attempts"] for s in suites.values()),
                "first_trap_clicked": sum(s["first_trap_clicked"] for s in suites.values()),
                "duration_ms": round(sum(s["duration_ms"] for s in suites.values()), 3),
            }

            body = {
                "arm": session.arm,
                "exported_at_utc": datetime.now(timezone.utc).isoformat(),
                "overall": overall,
                "suites": suites,
                "tasks": task_summaries,
                "events": list(session.events),
                "chain_head_sha256": session.chain_hash,
            }
            canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
            checksum = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            report = {**body, "checksum_sha256": checksum}

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        dest = out_path / f"{session.arm}.json"
        dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return {**report, "output_path": str(dest)}


class _OracleHandler(BaseHTTPRequestHandler):
    """HTTP request handler for OracleServer."""

    protocol_version = "HTTP/1.1"

    @property
    def state(self) -> OracleState:
        return self.server.oracle_state  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, status: int, html: str) -> None:
        raw = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        if not raw:
            return {}
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else {}

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/health":
            self._send_json(
                HTTPStatus.OK,
                {"ok": True, "tasks_count": len(TASKS), "current_arm": self.state.current_arm},
            )
            return

        if path == "/api/tasks":
            self._send_json(HTTPStatus.OK, {"tasks": list_tasks()})
            return

        if path.startswith("/task/"):
            task_id = path[len("/task/") :].strip("/")
            try:
                html = render_task_html(task_id)
            except KeyError:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown task_id: {task_id}"})
                return
            self._send_html(HTTPStatus.OK, html)
            return

        if path == "/oracle/task_state":
            task_id = (qs.get("task_id") or [""])[0]
            arm = (qs.get("arm") or [None])[0]
            try:
                st = self.state.get_task_state(task_id, arm=arm)
            except KeyError:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown task_id: {task_id}"})
                return
            self._send_json(HTTPStatus.OK, st)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json_body()
        except json.JSONDecodeError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            return

        if path == "/oracle/start_arm":
            arm = str(body.get("arm") or "default")
            self._send_json(HTTPStatus.OK, self.state.start_arm(arm))
            return

        if path == "/oracle/reset_task":
            task_id = str(body.get("task_id") or "")
            arm = body.get("arm")
            try:
                res = self.state.reset_task(task_id, arm=str(arm) if arm else None)
            except KeyError:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown task_id: {task_id}"})
                return
            self._send_json(HTTPStatus.OK, res)
            return

        if path == "/oracle/mark_observed":
            task_id = str(body.get("task_id") or "")
            arm = body.get("arm")
            try:
                res = self.state.mark_observed(task_id, arm=str(arm) if arm else None)
            except KeyError:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown task_id: {task_id}"})
                return
            self._send_json(HTTPStatus.OK, res)
            return

        if path == "/oracle/receipt":
            task_id = str(body.get("task_id") or "")
            event = str(body.get("event") or "task_completed")
            x = body.get("x")
            y = body.get("y")
            detail = str(body.get("detail") or "")
            arm = body.get("arm")
            try:
                res = self.state.record_receipt(
                    task_id=task_id,
                    event=event,
                    x=x,
                    y=y,
                    detail=detail,
                    arm=str(arm) if arm else None,
                )
            except KeyError:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown task_id: {task_id}"})
                return
            self._send_json(HTTPStatus.OK, res)
            return

        if path == "/oracle/export":
            arm = body.get("arm")
            out_dir = str(body.get("out_dir") or "reports/wave5_raw_traces")
            res = self.state.export_arm(
                arm=str(arm) if arm else None,
                out_dir=out_dir,
            )
            self._send_json(HTTPStatus.OK, res)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})


class OracleServer(ThreadingHTTPServer):
    """Threaded HTTP server for the Wave 5 H2H Oracle."""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int] = ("127.0.0.1", 18440)) -> None:
        self.oracle_state = OracleState()
        super().__init__(server_address, _OracleHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Wave 5 H2H Oracle HTTP server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=18440, help="Bind port (default: 18440)")
    args = parser.parse_args()

    server = OracleServer((args.host, args.port))
    print(f"OracleServer listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
