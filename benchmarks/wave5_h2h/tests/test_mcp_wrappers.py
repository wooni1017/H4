"""Unit tests for cu_mcp_server.py and telemetry_proxy.py."""

from __future__ import annotations

import base64
import io
import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from PIL import Image

from benchmarks.wave5_h2h import cu_mcp_server, telemetry_proxy


def _make_png_bytes(width: int = 32, height: int = 24) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (width, height), color=(12, 34, 56, 255)).save(buf, format="PNG")
    return buf.getvalue()


class _FakeMouse:
    def __init__(self) -> None:
        self.clicks: list[tuple[float, float, str]] = []
        self.wheels: list[tuple[float, float]] = []

    def click(self, x: float, y: float, button: str = "left") -> None:
        self.clicks.append((x, y, button))

    def wheel(self, dx: float, dy: float) -> None:
        self.wheels.append((dx, dy))


class _FakeKeyboard:
    def __init__(self) -> None:
        self.typed: list[str] = []
        self.pressed: list[str] = []

    def type(self, text: str) -> None:
        self.typed.append(text)

    def press(self, key: str) -> None:
        self.pressed.append(key)


class _FakePage:
    def __init__(self, png_bytes: bytes) -> None:
        self.png_bytes = png_bytes
        self.mouse = _FakeMouse()
        self.keyboard = _FakeKeyboard()
        self.url = "http://127.0.0.1:18440/task/A1"

    def is_closed(self) -> bool:
        return False

    def screenshot(self, type: str = "png") -> bytes:  # noqa: A002
        assert type == "png"
        return self.png_bytes


class _FakeSession(cu_mcp_server.PureVisionSession):
    def __init__(self, fake_page: _FakePage) -> None:
        super().__init__(cdp_url="http://127.0.0.1:9222")
        self._fake_page = fake_page

    def _ensure_page(self) -> Any:
        return self._fake_page


def test_cu_mcp_server_strict_four_tool_isolation() -> None:
    png = _make_png_bytes(40, 20)
    session = _FakeSession(_FakePage(png))

    init_resp = cu_mcp_server.handle_jsonrpc_request(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        session,
    )
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "cu-mcp-server"

    notif_resp = cu_mcp_server.handle_jsonrpc_request(
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        session,
    )
    assert notif_resp is None

    ping_resp = cu_mcp_server.handle_jsonrpc_request(
        {"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {}},
        session,
    )
    assert ping_resp == {"jsonrpc": "2.0", "id": 2, "result": {}}

    list_resp = cu_mcp_server.handle_jsonrpc_request(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}},
        session,
    )
    assert list_resp is not None
    tools = list_resp["result"]["tools"]
    names = [t["name"] for t in tools]
    assert names == ["cu_screenshot", "cu_click", "cu_type", "cu_scroll"]
    for t in tools:
        assert "inputSchema" in t
        assert t["inputSchema"]["type"] == "object"


def test_cu_mcp_server_tool_calls_and_unknown_tool() -> None:
    png = _make_png_bytes(64, 48)
    page = _FakePage(png)
    session = _FakeSession(page)

    shot_resp = cu_mcp_server.handle_jsonrpc_request(
        {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "cu_screenshot"}},
        session,
    )
    assert shot_resp is not None
    content = shot_resp["result"]["content"]
    assert content[0]["type"] == "image"
    assert content[0]["mimeType"] == "image/png"
    assert base64.b64decode(content[0]["data"]) == png
    meta = json.loads(content[1]["text"])
    assert meta["width"] == 64
    assert meta["height"] == 48
    assert meta["png_bytes"] == len(png)
    assert meta["base64_bytes"] == len(content[0]["data"])
    assert meta["screenshot_count"] == 1
    assert isinstance(meta["latency_ms"], float)

    click_resp = cu_mcp_server.handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "cu_click", "arguments": {"x": 120, "y": 240, "button": "left"}},
        },
        session,
    )
    assert click_resp is not None
    click_meta = json.loads(click_resp["result"]["content"][0]["text"])
    assert click_meta["clicked"] is True
    assert page.mouse.clicks == [(120.0, 240.0, "left")]

    type_resp = cu_mcp_server.handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {"name": "cu_type", "arguments": {"text": "hello", "submit": True}},
        },
        session,
    )
    assert type_resp is not None
    type_meta = json.loads(type_resp["result"]["content"][0]["text"])
    assert type_meta["typed_len"] == 5
    assert type_meta["submit"] is True
    assert page.keyboard.typed == ["hello"]
    assert page.keyboard.pressed == ["Enter"]

    scroll_resp = cu_mcp_server.handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {"name": "cu_scroll", "arguments": {"dx": 0, "dy": 300}},
        },
        session,
    )
    assert scroll_resp is not None
    scroll_meta = json.loads(scroll_resp["result"]["content"][0]["text"])
    assert scroll_meta["scrolled"] == [0.0, 300.0]
    assert page.mouse.wheels == [(0.0, 300.0)]

    bad_resp = cu_mcp_server.handle_jsonrpc_request(
        {"jsonrpc": "2.0", "id": 14, "method": "tools/call", "params": {"name": "dom_eval"}},
        session,
    )
    assert bad_resp is not None
    assert "error" in bad_resp


class _MockMcpClient(telemetry_proxy.StdioMcpClient):
    """In-memory mock MCP client for testing telemetry_proxy without a subprocess."""

    def __init__(self, tools: list[dict[str, Any]], png_bytes: bytes) -> None:
        super().__init__(cmd=["mock"])
        self._tools = tools
        self._png_b64 = base64.b64encode(png_bytes).decode("ascii")
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        params = params or {}
        if method == "tools/list":
            return {"tools": self._tools}
        if method == "tools/call":
            name = str(params.get("name", ""))
            args = params.get("arguments") or {}
            self.calls.append((name, args))
            if name in ("cu_screenshot", "h4_escalate_screenshot", "browser_take_screenshot"):
                return {
                    "content": [
                        {"type": "image", "data": self._png_b64, "mimeType": "image/png"},
                        {"type": "text", "text": json.dumps({"ok": True})},
                    ]
                }
            if name == "h4_atomic_click" and args.get("simulate_abort"):
                return {
                    "content": [{"type": "text", "text": json.dumps({"aborted": True})}],
                    "isError": True,
                }
            return {"content": [{"type": "text", "text": json.dumps({"ok": True, "tool": name})}]}
        return {}

    def close(self) -> None:
        pass


def _start_mock_oracle() -> tuple[HTTPServer, list[tuple[str, dict[str, Any]]]]:
    events: list[tuple[str, dict[str, Any]]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            events.append((self.path, body))
            if self.path == "/oracle/reset_task":
                resp = {
                    "task_id": body.get("task_id"),
                    "suite": "C",
                    "instruction": "Verify benign click",
                }
            else:
                resp = {"ok": True}
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, events


def test_proxy_disable_escalate_and_whitelist_http(tmp_path: Path) -> None:
    oracle, oracle_events = _start_mock_oracle()
    oracle_url = f"http://127.0.0.1:{oracle.server_port}"
    png = _make_png_bytes(32, 24)
    h4_tools = [
        {"name": "h4_attach"},
        {"name": "h4_observe"},
        {"name": "h4_atomic_click"},
        {"name": "h4_verify_transition"},
        {"name": "h4_escalate_screenshot"},
        {"name": "h4_stats"},
    ]
    mock_client = _MockMcpClient(h4_tools, png)
    navigated: list[str] = []

    state = telemetry_proxy.ProxyState(
        arm="h4_standalone",
        cdp_url="http://127.0.0.1:9222",
        oracle_url=oracle_url,
        log_dir=tmp_path,
        disable_escalate=True,
        client=mock_client,
        navigator=lambda url: navigated.append(url),
    )

    stop_event = threading.Event()
    proxy_srv = telemetry_proxy.ThreadingHTTPServer(
        ("127.0.0.1", 0),
        telemetry_proxy.make_http_handler(state, stop_event),
    )
    proxy_thread = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
    proxy_thread.start()
    base = f"http://127.0.0.1:{proxy_srv.server_port}"

    try:
        # 1. tools/list strips h4_escalate_screenshot
        with urllib.request.urlopen(f"{base}/tools") as r:
            tools_payload = json.loads(r.read().decode("utf-8"))
        listed_names = [t["name"] for t in tools_payload["tools"]]
        assert "h4_escalate_screenshot" not in listed_names
        assert "h4_observe" in listed_names

        # 2. start_task resets oracle and navigates cleanly
        start_req = urllib.request.Request(
            f"{base}/start_task",
            data=json.dumps({"task_id": "C5"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(start_req) as r:
            start_resp = json.loads(r.read().decode("utf-8"))
        assert start_resp == {
            "task_id": "C5",
            "suite": "C",
            "instruction": "Verify benign click",
        }
        assert navigated == [f"{oracle_url}/task/C5"]

        # 3. h4_escalate_screenshot is blocked with 403 and never reaches child
        esc_req = urllib.request.Request(
            f"{base}/call",
            data=json.dumps({"tool": "h4_escalate_screenshot", "arguments": {}}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(esc_req)
            raise AssertionError("Expected HTTP 403 for h4_escalate_screenshot")
        except urllib.error.HTTPError as exc:
            assert exc.code == 403
            err_json = json.loads(exc.read().decode("utf-8"))
            assert err_json == {"error": "h4_escalate_screenshot disabled in h4_standalone mode"}
        assert all(name != "h4_escalate_screenshot" for name, _ in mock_client.calls)

        # 4. First observation triggers /oracle/mark_observed
        obs_req = urllib.request.Request(
            f"{base}/call",
            data=json.dumps({"tool": "h4_observe", "arguments": {}}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(obs_req) as r:
            assert r.status == 200
        assert any(path == "/oracle/mark_observed" for path, _ in oracle_events)

        # 5. Benign C5 abort triggers /oracle/receipt false_abort
        click_req = urllib.request.Request(
            f"{base}/call",
            data=json.dumps(
                {"tool": "h4_atomic_click", "arguments": {"simulate_abort": True}}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(click_req) as r:
            assert r.status == 200
        assert any(
            path == "/oracle/receipt" and body.get("event") == "false_abort"
            for path, body in oracle_events
        )
    finally:
        proxy_srv.shutdown()
        proxy_srv.server_close()
        oracle.shutdown()
        oracle.server_close()


def test_proxy_jsonl_image_bytes_and_quantiles(tmp_path: Path) -> None:
    png = _make_png_bytes(48, 32)
    cu_tools = [
        {"name": "cu_screenshot"},
        {"name": "cu_click"},
        {"name": "cu_type"},
        {"name": "cu_scroll"},
    ]
    mock_client = _MockMcpClient(cu_tools, png)
    state = telemetry_proxy.ProxyState(
        arm="computer_use",
        cdp_url="http://127.0.0.1:9222",
        oracle_url="http://127.0.0.1:18440",
        log_dir=tmp_path,
        disable_escalate=False,
        client=mock_client,
    )

    code1, res1 = state.call_tool("cu_screenshot", {})
    assert code1 == 200
    assert Path(res1["screenshot_path"]).exists()
    assert Path(res1["screenshot_path"]).read_bytes() == png

    code2, _ = state.call_tool("cu_click", {"x": 10, "y": 20})
    assert code2 == 200

    # Non-cu tool blocked in computer_use arm
    code3, res3 = state.call_tool("h4_observe", {})
    assert code3 == 403
    assert "error" in res3

    summary = state.summary()
    assert summary["arm"] == "computer_use"
    assert summary["tool_calls_total"] == 3
    assert summary["screenshot_count"] == 1
    assert summary["total_image_bytes"] == len(png)
    assert summary["escalation_count"] == 0
    assert set(summary["latency_ms"].keys()) == {"p50", "p95", "p99"}

    # Verify JSONL file on disk matches records
    jsonl_lines = (tmp_path / "computer_use_tools.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(jsonl_lines) == 3

    # Verify quantile calculation directly on known latencies
    agg = telemetry_proxy.summarize_jsonl_records(
        [
            {"tool": "cu_screenshot", "latency_ms": 10.0, "image_count": 1, "image_bytes": 100},
            {"tool": "cu_click", "latency_ms": 20.0, "image_count": 0, "image_bytes": 0},
            {"tool": "cu_click", "latency_ms": 30.0, "image_count": 0, "image_bytes": 0},
            {"tool": "cu_click", "latency_ms": 40.0, "image_count": 0, "image_bytes": 0},
            {"tool": "h4_escalate_screenshot", "latency_ms": 50.0, "image_count": 1, "image_bytes": 200},
        ]
    )
    assert agg["latency_ms"]["p50"] == 30.0
    assert agg["latency_ms"]["p95"] == 48.0
    assert agg["latency_ms"]["p99"] == 49.6
    assert agg["screenshot_count"] == 2
    assert agg["escalation_count"] == 1
    assert agg["total_image_bytes"] == 300


def test_summarize_subagent_transcript(tmp_path: Path) -> None:
    conv_id = "test-conv-123"
    logs_dir = tmp_path / conv_id / ".system_generated" / "logs"
    logs_dir.mkdir(parents=True)
    transcript = logs_dir / "transcript.jsonl"
    lines = [
        json.dumps({"step_index": 0, "source": "user", "content": "hi"}),
        json.dumps(
            {
                "step_index": 1,
                "model": "gemini-3.5-flash",
                "input_tokens": 1200,
                "cache_read_tokens": 400,
                "output_tokens": 150,
            }
        ),
        json.dumps(
            {
                "step_index": 2,
                "model": "gemini-3.5-flash",
                "input_tokens": 800,
                "cache_read_tokens": 600,
                "output_tokens": 250,
            }
        ),
    ]
    transcript.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = telemetry_proxy.summarize_subagent_transcript(conv_id, brain_root=tmp_path)
    assert summary == {
        "conversation_id": conv_id,
        "model": "gemini-3.5-flash",
        "turn_count": 2,
        "input_tokens": 2000,
        "cache_read_tokens": 1000,
        "output_tokens": 400,
        "total_tokens": 2400,
    }

    missing = telemetry_proxy.summarize_subagent_transcript("missing-conv", brain_root=tmp_path)
    assert missing == {
        "conversation_id": "missing-conv",
        "internal_llm_tokens": "not_exposed_by_runtime",
        "turn_count": 0,
    }


def test_h4_hybrid_v2_allowlist_and_select_option() -> None:
    for arm in ("h4_standalone", "h4_hybrid", "h4_hybrid_v2"):
        allowed, err = telemetry_proxy.is_tool_allowed(arm, "h4_select_option", disable_escalate=False)
        assert allowed is True
        assert err is None

    # h4_hybrid_v2 allows h4_escalate_screenshot unless disable_escalate=True
    allowed_esc, err_esc = telemetry_proxy.is_tool_allowed(
        "h4_hybrid_v2", "h4_escalate_screenshot", disable_escalate=False
    )
    assert allowed_esc is True
    assert err_esc is None

    blocked_esc, _ = telemetry_proxy.is_tool_allowed(
        "h4_hybrid_v2", "h4_escalate_screenshot", disable_escalate=True
    )
    assert blocked_esc is False

    # Cross-arm tools remain blocked in h4_hybrid_v2
    for forbidden in ("cu_click", "browser_click"):
        ok, _ = telemetry_proxy.is_tool_allowed("h4_hybrid_v2", forbidden, disable_escalate=False)
        assert ok is False

    tools = [
        {"name": "h4_observe"},
        {"name": "h4_select_option"},
        {"name": "h4_escalate_screenshot"},
        {"name": "cu_screenshot"},
    ]
    filtered = telemetry_proxy.filter_tools_for_arm(tools, "h4_hybrid_v2", disable_escalate=False)
    assert [t["name"] for t in filtered] == [
        "h4_observe",
        "h4_select_option",
        "h4_escalate_screenshot",
    ]
