"""Transparent stdio-MCP proxy daemon, CLI gateway, and transcript summarizer.

Keeps one warm persistent stdio MCP child process per Wave 5B arm across all
24 tasks, enforces arm tool whitelists and ``--disable-escalate`` at the proxy
boundary, records immutable JSONL tool-call traces + PNG screenshots, and
notifies the oracle server on first observation and benign false aborts.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image

DEFAULT_CDP_URL = "http://127.0.0.1:9222"
DEFAULT_ORACLE_URL = "http://127.0.0.1:18440"
DEFAULT_PORT = 18445
DEFAULT_H4_BINARY = r"C:\cargo_target\h4-ui-fabric\release\h4-mcp.exe"
DEFAULT_BRAIN_ROOT = Path(r"C:\Users\우리들\.gemini\antigravity\brain")

OBSERVATION_TOOLS = frozenset(
    {"browser_snapshot", "browser_take_screenshot", "cu_screenshot", "h4_observe"}
)
CU_TOOLS = frozenset({"cu_screenshot", "cu_click", "cu_type", "cu_scroll"})
BENIGN_ABORT_TASKS = frozenset({"C5", "C6"})


def compute_percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0..100) for a list of floats."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return round(ordered[lo], 3)
    frac = rank - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 3)


def summarize_jsonl_records(records: list[dict[str, Any]], arm: str | None = None) -> dict[str, Any]:
    """Aggregate tool-boundary stats from parsed JSONL trace records."""
    calls_by_tool: dict[str, int] = {}
    latencies: list[float] = []
    screenshot_count = 0
    escalation_count = 0
    total_image_bytes = 0

    for rec in records:
        tool = str(rec.get("tool", ""))
        if tool:
            calls_by_tool[tool] = calls_by_tool.get(tool, 0) + 1
        if "latency_ms" in rec and rec["latency_ms"] is not None:
            latencies.append(float(rec["latency_ms"]))
        screenshot_count += int(rec.get("image_count", 0))
        total_image_bytes += int(rec.get("image_bytes", 0))
        if tool == "h4_escalate_screenshot" and not rec.get("blocked", False):
            escalation_count += 1

    summary: dict[str, Any] = {
        "tool_calls_total": len(records),
        "calls_by_tool": calls_by_tool,
        "screenshot_count": screenshot_count,
        "escalation_count": escalation_count,
        "total_image_bytes": total_image_bytes,
        "latency_ms": {
            "p50": compute_percentile(latencies, 50.0),
            "p95": compute_percentile(latencies, 95.0),
            "p99": compute_percentile(latencies, 99.0),
        },
    }
    if arm is not None:
        summary["arm"] = arm
    return summary


def summarize_subagent_transcript(
    conversation_id: str,
    brain_root: Path | None = None,
) -> dict[str, Any]:
    """Sum real per-turn token usage from an Antigravity subagent transcript.jsonl.

    Never invents estimates: if the transcript is missing or no turns expose
    token counts, sets ``internal_llm_tokens = "not_exposed_by_runtime"``.
    """
    root = brain_root if brain_root is not None else DEFAULT_BRAIN_ROOT
    transcript_path = root / conversation_id / ".system_generated" / "logs" / "transcript.jsonl"
    if not transcript_path.exists():
        return {
            "conversation_id": conversation_id,
            "internal_llm_tokens": "not_exposed_by_runtime",
            "turn_count": 0,
        }

    total_input = 0
    total_cache_read = 0
    total_output = 0
    turn_count = 0
    model: str | None = None

    with transcript_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            has_tokens = (
                "input_tokens" in entry
                or "output_tokens" in entry
                or "cache_read_tokens" in entry
            )
            if not has_tokens:
                continue
            turn_count += 1
            total_input += int(entry.get("input_tokens") or 0)
            total_cache_read += int(entry.get("cache_read_tokens") or 0)
            total_output += int(entry.get("output_tokens") or 0)
            if entry.get("model"):
                model = str(entry["model"])

    if turn_count == 0:
        return {
            "conversation_id": conversation_id,
            "internal_llm_tokens": "not_exposed_by_runtime",
            "turn_count": 0,
        }

    return {
        "conversation_id": conversation_id,
        "model": model,
        "turn_count": turn_count,
        "input_tokens": total_input,
        "cache_read_tokens": total_cache_read,
        "output_tokens": total_output,
        "total_tokens": total_input + total_output,
    }


def is_tool_allowed(arm: str, tool_name: str, disable_escalate: bool) -> tuple[bool, str | None]:
    """Enforce arm whitelist and ``--disable-escalate`` at the proxy boundary."""
    if tool_name == "h4_escalate_screenshot" and (disable_escalate or arm in ("h4_standalone", "h5_standalone")):
        return False, f"h4_escalate_screenshot disabled in {arm} mode"

    if arm == "computer_use":
        if tool_name not in CU_TOOLS:
            return False, f"Tool '{tool_name}' not allowed in computer_use arm"
        return True, None

    if arm in ("h4_standalone", "h4_hybrid", "h4_hybrid_v2", "h5_standalone", "h5_hybrid", "h5_v2"):
        if not tool_name.startswith("h4_"):
            return False, f"Tool '{tool_name}' not allowed in {arm} arm"
        return True, None

    if arm == "browser_use":
        if tool_name.startswith("h4_") or tool_name.startswith("cu_"):
            return False, f"Tool '{tool_name}' not allowed in browser_use arm"
        return True, None

    return False, f"Unknown arm: {arm}"


def filter_tools_for_arm(
    tools: list[dict[str, Any]],
    arm: str,
    disable_escalate: bool,
) -> list[dict[str, Any]]:
    """Filter a ``tools/list`` array according to arm rules."""
    filtered: list[dict[str, Any]] = []
    for tool in tools:
        name = str(tool.get("name", ""))
        allowed, _ = is_tool_allowed(arm, name, disable_escalate)
        if allowed:
            filtered.append(tool)
    return filtered


class StdioMcpClient:
    """Persistent stdio JSON-RPC 2.0 client for a single warm MCP child process."""

    def __init__(
        self,
        cmd: list[str],
        env: dict[str, str] | None = None,
        cwd: str | None = None,
    ) -> None:
        self.cmd = cmd
        self.env = env
        self.cwd = cwd
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._next_id = 1
        self._responses: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._closed = False

    def start(self, init_timeout: float = 15.0) -> None:
        merged_env = os.environ.copy()
        if self.env:
            merged_env.update(self.env)

        self._proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=merged_env,
            cwd=self.cwd,
        )
        self._closed = False
        self._reader_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader_thread.start()
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()

        self.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "wave5-telemetry-proxy", "version": "0.1.0"},
            },
            timeout=init_timeout,
        )
        self.notify("notifications/initialized", {})

    def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for raw_line in self._proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                print(f"[proxy:child-stdout-nonjson] {line}", file=sys.stderr, flush=True)
                continue
            msg_id = msg.get("id")
            if msg_id is not None and msg_id in self._responses:
                self._responses[msg_id].put(msg)

    def _drain_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        for line in self._proc.stderr:
            sys.stderr.write(f"[mcp-child] {line}")
            sys.stderr.flush()

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        with self._lock:
            if self._proc is None or self._proc.stdin is None or self._proc.poll() is not None:
                raise RuntimeError("MCP child process is not running")
            payload = {"jsonrpc": "2.0", "method": method, "params": params or {}}
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()

    def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        with self._lock:
            if self._proc is None or self._proc.stdin is None or self._proc.poll() is not None:
                raise RuntimeError("MCP child process is not running")
            req_id = self._next_id
            self._next_id += 1
            resp_q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
            self._responses[req_id] = resp_q
            payload = {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": method,
                "params": params or {},
            }
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()

        try:
            msg = resp_q.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError(f"MCP request '{method}' timed out after {timeout}s") from exc
        finally:
            self._responses.pop(req_id, None)

        if "error" in msg and msg["error"] is not None:
            raise RuntimeError(f"MCP error on {method}: {msg['error']}")
        return msg.get("result") or {}

    def close(self) -> None:
        self._closed = True
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
            except Exception:
                pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 10.0) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def _http_get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


class ProxyState:
    """Thread-safe state for the telemetry proxy HTTP control server."""

    def __init__(
        self,
        arm: str,
        cdp_url: str,
        oracle_url: str,
        log_dir: Path,
        disable_escalate: bool,
        client: StdioMcpClient,
        playwright_mcp_mode: str | None = None,
        navigator: Any | None = None,
    ) -> None:
        self.arm = arm
        self.cdp_url = cdp_url
        self.oracle_url = oracle_url.rstrip("/")
        self.log_dir = log_dir
        self.disable_escalate = disable_escalate or (arm in ("h4_standalone", "h5_standalone"))
        self.client = client
        self.playwright_mcp_mode = playwright_mcp_mode
        self.navigator = navigator

        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.screens_dir = self.log_dir / "screens" / self.arm
        self.screens_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.log_dir / f"{self.arm}_tools.jsonl"

        self._lock = threading.Lock()
        self.current_task_id: str | None = None
        self.observed_on_task: bool = False
        self.shot_counter: int = 0
        self.records: list[dict[str, Any]] = []

    def _append_record(self, rec: dict[str, Any]) -> None:
        self.records.append(rec)
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    def _navigate_cdp_page(self, target_url: str) -> None:
        if self.navigator is not None:
            self.navigator(target_url)
            return
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            browser = pw.chromium.connect_over_cdp(self.cdp_url)
            try:
                page = None
                for ctx in browser.contexts:
                    for p in ctx.pages:
                        if not (p.url or "").startswith("devtools://"):
                            page = p
                            break
                    if page is not None:
                        break
                if page is None:
                    ctx = browser.contexts[0] if browser.contexts else browser.new_context()
                    page = ctx.new_page()
                page.goto(target_url, wait_until="load")
                page.evaluate(
                    "() => document.fonts.ready.then(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))))"
                )
            finally:
                browser.close()

    def start_task(self, task_id: str) -> dict[str, Any]:
        oracle_resp = _http_post_json(
            f"{self.oracle_url}/oracle/reset_task",
            {"task_id": task_id},
        )
        task_url = f"{self.oracle_url}/task/{task_id}"
        self._navigate_cdp_page(task_url)

        with self._lock:
            self.current_task_id = task_id
            self.observed_on_task = False

        return {
            "task_id": oracle_resp.get("task_id", task_id),
            "suite": oracle_resp.get("suite"),
            "instruction": oracle_resp.get("instruction"),
        }

    def list_tools(self) -> list[dict[str, Any]]:
        result = self.client.request("tools/list", {})
        tools = result.get("tools", [])
        return filter_tools_for_arm(tools, self.arm, self.disable_escalate)

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        allowed, reason = is_tool_allowed(self.arm, tool_name, self.disable_escalate)
        if not allowed:
            rec = {
                "ts": time.time(),
                "task_id": self.current_task_id,
                "arm": self.arm,
                "tool": tool_name,
                "arguments": arguments,
                "latency_ms": 0.0,
                "blocked": True,
                "error": reason,
                "image_count": 0,
                "image_bytes": 0,
                "base64_bytes": 0,
                "screenshot_paths": [],
            }
            with self._lock:
                self._append_record(rec)
            return 403, {"error": reason}

        t0 = time.perf_counter()
        result = self.client.request(
            "tools/call",
            {"name": tool_name, "arguments": arguments},
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        image_count = 0
        image_bytes = 0
        base64_bytes = 0
        screenshot_paths: list[str] = []

        content = result.get("content") or []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "image" and block.get("data"):
                b64_data = str(block["data"])
                raw = base64.b64decode(b64_data)
                with Image.open(io.BytesIO(raw)) as img:
                    width, height = img.size
                with self._lock:
                    self.shot_counter += 1
                    shot_path = self.screens_dir / f"shot_{self.shot_counter}.png"
                shot_path.write_bytes(raw)
                image_count += 1
                image_bytes += len(raw)
                base64_bytes += len(b64_data)
                screenshot_paths.append(str(shot_path))
                block["width"] = width
                block["height"] = height
                block["png_bytes"] = len(raw)
                block["screenshot_path"] = str(shot_path)

        is_error = bool(result.get("isError", False))
        rec = {
            "ts": time.time(),
            "task_id": self.current_task_id,
            "arm": self.arm,
            "tool": tool_name,
            "arguments": arguments,
            "latency_ms": latency_ms,
            "blocked": False,
            "is_error": is_error,
            "image_count": image_count,
            "image_bytes": image_bytes,
            "base64_bytes": base64_bytes,
            "screenshot_paths": screenshot_paths,
        }
        with self._lock:
            self._append_record(rec)
            task_id = self.current_task_id
            should_mark_observed = (
                tool_name in OBSERVATION_TOOLS and not self.observed_on_task
            )
            if should_mark_observed:
                self.observed_on_task = True

        if should_mark_observed and task_id:
            try:
                _http_post_json(
                    f"{self.oracle_url}/oracle/mark_observed",
                    {"task_id": task_id, "arm": self.arm, "tool": tool_name},
                    timeout=3.0,
                )
            except Exception as exc:
                print(f"[proxy] mark_observed failed: {exc}", file=sys.stderr, flush=True)

        if tool_name == "h4_atomic_click" and task_id in BENIGN_ABORT_TASKS:
            if _looks_like_abort(result):
                try:
                    _http_post_json(
                        f"{self.oracle_url}/oracle/receipt",
                        {
                            "task_id": task_id,
                            "event": "false_abort",
                            "arm": self.arm,
                            "tool": tool_name,
                        },
                        timeout=3.0,
                    )
                except Exception as exc:
                    print(f"[proxy] false_abort receipt failed: {exc}", file=sys.stderr, flush=True)

        response_payload: dict[str, Any] = {
            "tool": tool_name,
            "latency_ms": latency_ms,
            "result": result,
        }
        if screenshot_paths:
            response_payload["screenshot_path"] = screenshot_paths[0]
            response_payload["screenshot_paths"] = screenshot_paths
        return 200, response_payload

    def summary(self) -> dict[str, Any]:
        with self._lock:
            snapshot = list(self.records)
        stats = summarize_jsonl_records(snapshot, arm=self.arm)
        if self.playwright_mcp_mode is not None:
            stats["playwright_mcp_mode"] = self.playwright_mcp_mode
        return stats


def _looks_like_abort(result: dict[str, Any]) -> bool:
    if result.get("isError"):
        return True
    for block in result.get("content") or []:
        if isinstance(block, dict) and block.get("type") == "text":
            text = str(block.get("text", ""))
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict) and (
                    parsed.get("aborted") is True
                    or parsed.get("status") == "aborted"
                    or "abort" in str(parsed.get("error", "")).lower()
                ):
                    return True
            except json.JSONDecodeError:
                if "abort" in text.lower():
                    return True
    return False


def make_http_handler(state: ProxyState, stop_event: threading.Event) -> type[BaseHTTPRequestHandler]:
    """Create a ThreadingHTTPServer handler bound to ProxyState."""

    class ProxyHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8")) if raw else {}

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/tools":
                try:
                    self._send_json(200, {"tools": state.list_tools()})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return
            if self.path == "/summary":
                self._send_json(200, state.summary())
                return
            self._send_json(404, {"error": f"Unknown path: {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            if self.path == "/start_task":
                task_id = str(body.get("task_id", "")).strip()
                if not task_id:
                    self._send_json(400, {"error": "task_id is required"})
                    return
                try:
                    self._send_json(200, state.start_task(task_id))
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if self.path == "/call":
                tool_name = str(body.get("tool", "")).strip()
                arguments = body.get("arguments") or {}
                if not tool_name:
                    self._send_json(400, {"error": "tool is required"})
                    return
                try:
                    status, payload = state.call_tool(tool_name, arguments)
                    self._send_json(status, payload)
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if self.path == "/stop":
                self._send_json(200, {"stopped": True})
                stop_event.set()
                return

            self._send_json(404, {"error": f"Unknown path: {self.path}"})

    return ProxyHandler


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def spawn_arm_client(arm: str, cdp_url: str) -> tuple[StdioMcpClient, str | None]:
    """Spawn the persistent MCP child process for the requested Wave 5B arm."""
    repo = _repo_root()
    if arm == "computer_use":
        client = StdioMcpClient(
            cmd=[sys.executable, "-u", "-m", "benchmarks.wave5_h2h.cu_mcp_server"],
            env={"CU_CDP_URL": cdp_url},
            cwd=str(repo),
        )
        client.start()
        return client, None

    if arm in ("h4_standalone", "h4_hybrid", "h4_hybrid_v2", "h5_standalone", "h5_hybrid", "h5_v2"):
        h4_bin = os.environ.get("H4_MCP_BIN", DEFAULT_H4_BINARY)
        models_dir = str(repo / "models")
        client = StdioMcpClient(
            cmd=[h4_bin],
            env={"H4_CDP_URL": cdp_url, "H4_MODELS_DIR": models_dir},
            cwd=str(repo),
        )
        client.start()
        return client, None

    if arm == "browser_use":
        npm_cmd = [
            "cmd",
            "/c",
            "npx",
            "-y",
            "@playwright/mcp",
            "--cdp-endpoint",
            cdp_url,
            "--caps=vision",
        ]
        npm_client = StdioMcpClient(cmd=npm_cmd, cwd=str(repo))
        try:
            npm_client.start(init_timeout=8.0)
            return npm_client, "upstream_npm"
        except Exception as exc:
            print(
                f"[proxy] @playwright/mcp unavailable ({exc}); falling back to cdp_bridge",
                file=sys.stderr,
                flush=True,
            )
            npm_client.close()

        bridge_client = StdioMcpClient(
            cmd=[
                sys.executable,
                "-u",
                "-m",
                "benchmarks.wave5_h2h.telemetry_proxy",
                "_cdp-bridge",
                "--cdp-url",
                cdp_url,
            ],
            cwd=str(repo),
        )
        bridge_client.start()
        return bridge_client, "cdp_bridge"

    raise ValueError(f"Unsupported arm: {arm}")


def _serve_cdp_bridge(cdp_url: str) -> int:
    """Fallback Playwright-CDP stdio MCP server for the browser_use arm."""
    from playwright.sync_api import sync_playwright

    bridge_tools = [
        {
            "name": "browser_navigate",
            "description": "Navigate active page to URL.",
            "inputSchema": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
        {
            "name": "browser_snapshot",
            "description": "Capture accessibility snapshot of the active page.",
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "browser_click",
            "description": "Click an element by selector or accessible name.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "element": {"type": "string"},
                    "ref": {"type": "string"},
                },
            },
        },
        {
            "name": "browser_mouse_click_xy",
            "description": "Click at viewport coordinates (x, y).",
            "inputSchema": {
                "type": "object",
                "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
                "required": ["x", "y"],
            },
        },
        {
            "name": "browser_type",
            "description": "Type text into the focused element or ref.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "submit": {"type": "boolean", "default": False},
                },
                "required": ["text"],
            },
        },
        {
            "name": "browser_press_key",
            "description": "Press a keyboard key.",
            "inputSchema": {
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
            },
        },
        {
            "name": "browser_take_screenshot",
            "description": "Take a PNG screenshot of the active page.",
            "inputSchema": {"type": "object", "properties": {}},
        },
    ]

    pw = None
    browser = None
    page = None

    def get_page() -> Any:
        nonlocal pw, browser, page
        if page is not None and not page.is_closed() and browser is not None and browser.is_connected():
            return page
        if pw is None:
            pw = sync_playwright().start()
        if browser is None or not browser.is_connected():
            browser = pw.chromium.connect_over_cdp(cdp_url)
        for ctx in browser.contexts:
            for p in ctx.pages:
                if not (p.url or "").startswith("devtools://"):
                    page = p
                    return page
        ctx = browser.contexts[0] if browser.contexts else browser.new_context()
        page = ctx.new_page()
        return page

    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            req = json.loads(line)
            req_id = req.get("id")
            method = req.get("method")
            params = req.get("params") or {}
            if method == "notifications/initialized" or req_id is None:
                continue
            if method == "initialize":
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "browser-use-cdp-bridge", "version": "0.1.0"},
                    },
                }
            elif method == "ping":
                resp = {"jsonrpc": "2.0", "id": req_id, "result": {}}
            elif method == "tools/list":
                resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": bridge_tools}}
            elif method == "tools/call":
                name = params.get("name", "")
                args = params.get("arguments") or {}
                p = get_page()
                if name == "browser_navigate":
                    p.goto(str(args["url"]), wait_until="load")
                    res = {"content": [{"type": "text", "text": json.dumps({"url": p.url})}]}
                elif name == "browser_snapshot":
                    snap = p.locator("body").aria_snapshot()
                    res = {"content": [{"type": "text", "text": snap}]}
                elif name == "browser_click":
                    target = str(args.get("ref") or args.get("element") or "")
                    p.get_by_text(target, exact=False).first.click()
                    res = {"content": [{"type": "text", "text": json.dumps({"clicked": target})}]}
                elif name == "browser_mouse_click_xy":
                    p.mouse.click(float(args["x"]), float(args["y"]))
                    res = {
                        "content": [
                            {"type": "text", "text": json.dumps({"x": args["x"], "y": args["y"]})}
                        ]
                    }
                elif name == "browser_type":
                    p.keyboard.type(str(args["text"]))
                    if args.get("submit"):
                        p.keyboard.press("Enter")
                    res = {
                        "content": [
                            {"type": "text", "text": json.dumps({"typed": len(str(args["text"]))})}
                        ]
                    }
                elif name == "browser_press_key":
                    p.keyboard.press(str(args["key"]))
                    res = {"content": [{"type": "text", "text": json.dumps({"key": args["key"]})}]}
                elif name == "browser_take_screenshot":
                    raw_png = p.screenshot(type="png")
                    b64 = base64.b64encode(raw_png).decode("ascii")
                    res = {"content": [{"type": "image", "data": b64, "mimeType": "image/png"}]}
                else:
                    res = {
                        "content": [{"type": "text", "text": json.dumps({"error": f"Unknown tool: {name}"})}],
                        "isError": True,
                    }
                resp = {"jsonrpc": "2.0", "id": req_id, "result": res}
            else:
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    finally:
        try:
            if browser is not None:
                browser.close()
        except Exception:
            pass
        try:
            if pw is not None:
                pw.stop()
        except Exception:
            pass
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    client, pw_mode = spawn_arm_client(args.arm, args.cdp_url)
    state = ProxyState(
        arm=args.arm,
        cdp_url=args.cdp_url,
        oracle_url=args.oracle_url,
        log_dir=Path(args.log_dir),
        disable_escalate=args.disable_escalate,
        client=client,
        playwright_mcp_mode=pw_mode,
    )
    stop_event = threading.Event()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_http_handler(state, stop_event))
    server.timeout = 0.25

    print(
        json.dumps(
            {
                "status": "serving",
                "arm": args.arm,
                "port": args.port,
                "cdp_url": args.cdp_url,
                "oracle_url": args.oracle_url,
                "disable_escalate": state.disable_escalate,
                "playwright_mcp_mode": pw_mode,
            }
        ),
        flush=True,
    )

    try:
        while not stop_event.is_set():
            server.handle_request()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        client.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave 5B telemetry proxy & CLI gateway")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Run persistent MCP proxy HTTP daemon")
    p_serve.add_argument(
        "--arm",
        required=True,
        choices=["computer_use", "h4_standalone", "h4_hybrid", "h4_hybrid_v2", "h5_standalone", "h5_hybrid", "h5_v2", "browser_use"],
    )
    p_serve.add_argument("--cdp-url", default=DEFAULT_CDP_URL)
    p_serve.add_argument("--disable-escalate", action="store_true")
    p_serve.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_serve.add_argument("--oracle-url", default=DEFAULT_ORACLE_URL)
    p_serve.add_argument("--log-dir", default="reports/wave5_raw_traces")

    p_start = sub.add_parser("start-task", help="Reset oracle task and navigate active page")
    p_start.add_argument("--task-id", required=True)
    p_start.add_argument("--port", type=int, default=DEFAULT_PORT)

    p_tools = sub.add_parser("list-tools", help="List allowed MCP tools for the running arm")
    p_tools.add_argument("--port", type=int, default=DEFAULT_PORT)

    p_call = sub.add_parser("call", help="Invoke an MCP tool through the proxy")
    p_call.add_argument("--tool", required=True)
    p_call.add_argument("--args", default="{}")
    p_call.add_argument("--port", type=int, default=DEFAULT_PORT)

    p_stats = sub.add_parser("stats", help="Fetch proxy tool-boundary summary")
    p_stats.add_argument("--port", type=int, default=DEFAULT_PORT)

    p_stop = sub.add_parser("stop", help="Stop the running proxy daemon")
    p_stop.add_argument("--port", type=int, default=DEFAULT_PORT)

    p_sum = sub.add_parser("summarize-transcript", help="Summarize Antigravity transcript.jsonl")
    p_sum.add_argument("--conversation-id", required=True)
    p_sum.add_argument("--brain-root", default=None)

    p_bridge = sub.add_parser("_cdp-bridge", help=argparse.SUPPRESS)
    p_bridge.add_argument("--cdp-url", default=DEFAULT_CDP_URL)

    args = parser.parse_args(argv)

    if args.command == "serve":
        return cmd_serve(args)
    if args.command == "_cdp-bridge":
        return _serve_cdp_bridge(args.cdp_url)
    if args.command == "start-task":
        out = _http_post_json(f"http://127.0.0.1:{args.port}/start_task", {"task_id": args.task_id})
        print(json.dumps(out))
        return 0
    if args.command == "list-tools":
        out = _http_get_json(f"http://127.0.0.1:{args.port}/tools")
        print(json.dumps(out))
        return 0
    if args.command == "call":
        try:
            out = _http_post_json(
                f"http://127.0.0.1:{args.port}/call",
                {"tool": args.tool, "arguments": json.loads(args.args)},
                timeout=60.0,
            )
            print(json.dumps(out))
            return 0
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            print(err_body)
            return 1
    if args.command == "stats":
        out = _http_get_json(f"http://127.0.0.1:{args.port}/summary")
        print(json.dumps(out))
        return 0
    if args.command == "stop":
        out = _http_post_json(f"http://127.0.0.1:{args.port}/stop", {})
        print(json.dumps(out))
        return 0
    if args.command == "summarize-transcript":
        brain_root = Path(args.brain_root) if args.brain_root else None
        out = summarize_subagent_transcript(args.conversation_id, brain_root=brain_root)
        print(json.dumps(out))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
