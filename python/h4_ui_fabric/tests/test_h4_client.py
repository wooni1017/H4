"""Unit and handshake tests for h4_ui_fabric client, Playwright bridge, and browser-use toolkit."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from h4_ui_fabric import (
    H4BrowserUseToolkit,
    H4Client,
    H4McpError,
    H4PlaywrightBridge,
    discover_h4_binary,
)
from h4_ui_fabric.playwright_bridge import discover_cdp_url

EXPECTED_TOOLS = {
    "h4_attach",
    "h4_observe",
    "h4_atomic_click",
    "h4_verify_transition",
    "h4_escalate_screenshot",
    "h4_stats",
}

FAKE_PNG_BYTES = b"\x89PNG\r\n\x1a\nfake-png-payload"

FAKE_MCP_SERVER = r"""
import base64
import json
import sys
import time

initialized_notified = False
PNG_B64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake-png-payload").decode("ascii")

TOOLS = [
    {"name": "h4_attach", "description": "Attach CDP", "inputSchema": {"type": "object"}},
    {"name": "h4_observe", "description": "Observe UI", "inputSchema": {"type": "object"}},
    {"name": "h4_atomic_click", "description": "Atomic click", "inputSchema": {"type": "object"}},
    {"name": "h4_verify_transition", "description": "Verify transition", "inputSchema": {"type": "object"}},
    {"name": "h4_escalate_screenshot", "description": "Escalate screenshot", "inputSchema": {"type": "object"}},
    {"name": "h4_stats", "description": "Stats", "inputSchema": {"type": "object"}},
]

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized":
        initialized_notified = True
        continue

    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": params.get("protocolVersion"),
                "serverInfo": {"name": "fake-h4-mcp", "version": "0.1.0"},
                "capabilities": {"tools": {}},
            },
        }
    elif method == "ping":
        resp = {"jsonrpc": "2.0", "id": req_id, "result": {"ok": True, "initialized": initialized_notified}}
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    elif method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "h4_attach":
            payload = {
                "attached": True,
                "cdp_url": args.get("cdp_url"),
                "ws_url": "ws://127.0.0.1:9222/devtools/page/1",
                "models_dir": args.get("models_dir"),
                "ep_name": "CPUExecutionProvider",
                "gpu_adapter": "MockGPU",
                "viewport": {"width": 1280, "height": 720},
            }
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(payload)}]},
            }
        elif name == "h4_observe":
            payload = {
                "mode": args.get("mode", "delta"),
                "l2_decision": "miss",
                "l2_cache_hit": False,
                "fingerprint": {"h_dom": "dom1", "h_text": "txt1", "h_frame": "frm1", "phash": "ph1"},
                "elements": [{"ref_id": "el_1", "backend_node_id": 42, "role": "button", "label": "Submit", "bbox": [10, 20, 100, 40], "source": "dom", "confidence": 1.0}],
                "latency_ms": 1.2,
                "t_pv_tokens": 0,
            }
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(payload)}]},
            }
        elif name == "h4_atomic_click":
            if args.get("expected_label") == "TRIGGER_IS_ERROR":
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": "drift abort test error"}],
                    },
                }
            else:
                payload = {
                    "allow_dispatch": True,
                    "dispatched": True,
                    "aborted": False,
                    "x": 60.0,
                    "y": 40.0,
                    "snapped_node_id": 42,
                    "patch_ssim": 0.99,
                    "global_diff_ratio": 0.01,
                    "abort_reason": None,
                    "l3_latency_ms": 0.8,
                    "transition": {"transition_valid": True},
                    "t_pv_tokens": 0,
                }
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": json.dumps(payload)}]},
                }
        elif name == "h4_verify_transition":
            payload = {
                "transition_valid": True,
                "is_noop": False,
                "post_ssim": 0.72,
                "semantic_cosine_distance": 0.31,
                "integrity_score": 0.95,
                "l2_changed": True,
                "latency_ms": 1.5,
                "t_pv_tokens": 0,
            }
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(payload)}]},
            }
        elif name == "h4_escalate_screenshot":
            meta = {"reason": args.get("reason"), "roi": args.get("roi"), "escalated": True}
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {"type": "image", "data": PNG_B64, "mimeType": "image/png"},
                        {"type": "text", "text": json.dumps(meta)},
                    ]
                },
            }
        elif name == "h4_stats":
            payload = {
                "perception_tokens_used": 0,
                "escalations_count": 1,
                "observe_calls": 1,
                "click_attempts": 1,
                "clicks_dispatched": 1,
                "l2_cache_hits": 0,
                "l2_cache_misses": 1,
                "l2_hit_rate": 0.0,
                "l3_aborts_prevented": 0,
                "l1_l3_latency_ms": 2.0,
                "l4_latency_ms": 12.0,
                "ep_name": "CPUExecutionProvider",
                "gpu_adapter": "MockGPU",
            }
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(payload)}]},
            }
        elif name == "trigger_jsonrpc_error":
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params"},
            }
        elif name == "trigger_sleep":
            time.sleep(0.5)
            resp = {"jsonrpc": "2.0", "id": req_id, "result": {"content": []}}
        else:
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            }
    else:
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""


def _make_fake_client(timeout_s: float = 5.0) -> H4Client:
    return H4Client(binary_path=[sys.executable, "-c", FAKE_MCP_SERVER], timeout_s=timeout_s)


class TestH4Client:
    def test_handshake_tools_and_calls(self) -> None:
        with _make_fake_client() as client:
            assert client.initialize_result["protocolVersion"] == "2024-11-05"
            ping = client.ping()
            assert ping["ok"] is True
            assert ping["initialized"] is True

            tools = client.list_tools()
            assert {t["name"] for t in tools} == EXPECTED_TOOLS

            attached = client.attach(cdp_url="http://127.0.0.1:9222", models_dir="./models")
            assert attached["attached"] is True
            assert attached["ep_name"] == "CPUExecutionProvider"

            obs = client.observe(mode="delta", include_canvas=True)
            assert obs["t_pv_tokens"] == 0
            assert obs["elements"][0]["ref_id"] == "el_1"

            clicked = client.atomic_click(ref_id="el_1", expected_label="Submit")
            assert clicked["dispatched"] is True
            assert clicked["snapped_node_id"] == 42

            verified = client.verify_transition(before_fingerprint=obs["fingerprint"])
            assert verified["transition_valid"] is True

            shot = client.escalate_screenshot(reason="ambiguous icon", roi=[0, 0, 100, 100])
            assert shot["image_bytes"] == FAKE_PNG_BYTES
            assert shot["image_base64"] == base64.b64encode(FAKE_PNG_BYTES).decode("ascii")
            assert shot["mime_type"] == "image/png"
            assert shot["metadata"]["reason"] == "ambiguous icon"
            assert shot["metadata"]["escalated"] is True

            stats = client.stats()
            assert stats["perception_tokens_used"] == 0
            assert stats["clicks_dispatched"] == 1

    def test_error_handling_jsonrpc_and_is_error(self) -> None:
        with _make_fake_client() as client:
            with pytest.raises(H4McpError) as rpc_err:
                client.call_tool("trigger_jsonrpc_error")
            assert rpc_err.value.code == -32602
            assert "Invalid params" in str(rpc_err.value)

            with pytest.raises(H4McpError) as tool_err:
                client.atomic_click(ref_id="el_1", expected_label="TRIGGER_IS_ERROR")
            assert "drift abort test error" in str(tool_err.value)

    def test_timeout_and_unexpected_exit(self) -> None:
        with _make_fake_client(timeout_s=0.15) as client:
            with pytest.raises(H4McpError, match="Timed out"):
                client.call_tool("trigger_sleep")

        with pytest.raises(H4McpError):
            H4Client(
                binary_path=[sys.executable, "-c", "import sys; sys.stderr.write('boom\\n'); sys.exit(2)"],
                timeout_s=2.0,
            )

    def test_discover_h4_binary_precedence(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        bin_explicit = tmp_path / "explicit-h4-mcp.exe"
        bin_env = tmp_path / "env-h4-mcp.exe"
        bin_explicit.write_text("stub", encoding="utf-8")
        bin_env.write_text("stub", encoding="utf-8")

        monkeypatch.setenv("H4_MCP_BIN", str(bin_env))
        assert discover_h4_binary(bin_explicit) == bin_explicit.resolve()
        assert discover_h4_binary() == bin_env.resolve()


@pytest.mark.skipif(discover_h4_binary() is None, reason="h4-mcp binary not built")
def test_live_h4_mcp_handshake_and_tools_list() -> None:
    with H4Client(timeout_s=10.0) as client:
        assert client.initialize_result.get("protocolVersion") == "2024-11-05"
        tools = client.list_tools()
        names = {tool["name"] for tool in tools}
        assert EXPECTED_TOOLS.issubset(names)


class _StubClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.closed = False

    def attach(self, cdp_url: str = "", models_dir: str = "./models", target_url_contains: str | None = None) -> dict[str, Any]:
        self.calls.append(("attach", {"cdp_url": cdp_url, "models_dir": models_dir, "target_url_contains": target_url_contains}))
        return {"attached": True, "cdp_url": cdp_url}

    def observe(self, mode: str = "delta", include_canvas: bool = True) -> dict[str, Any]:
        self.calls.append(("observe", {"mode": mode, "include_canvas": include_canvas}))
        return {"mode": mode, "elements": []}

    def atomic_click(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("atomic_click", kwargs))
        return {"dispatched": True}

    def verify_transition(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("verify_transition", kwargs))
        return {"transition_valid": True}

    def escalate_screenshot(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("escalate_screenshot", kwargs))
        return {"image_bytes": FAKE_PNG_BYTES, "metadata": {"reason": kwargs.get("reason")}}

    def stats(self) -> dict[str, Any]:
        self.calls.append(("stats", {}))
        return {"perception_tokens_used": 0}

    def close(self) -> None:
        self.closed = True


class TestH4PlaywrightBridge:
    def test_cdp_discovery_variants(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("H4_CDP_URL", raising=False)

        assert discover_cdp_url(None, explicit_cdp_url="http://127.0.0.1:9555") == "http://127.0.0.1:9555"

        monkeypatch.setenv("H4_CDP_URL", "http://127.0.0.1:9444")
        assert discover_cdp_url(None) == "http://127.0.0.1:9444"
        monkeypatch.delenv("H4_CDP_URL", raising=False)

        page_ws = SimpleNamespace(
            context=SimpleNamespace(
                browser=SimpleNamespace(
                    _impl_obj=SimpleNamespace(
                        _connection=SimpleNamespace(
                            _transport=SimpleNamespace(_ws_endpoint="ws://127.0.0.1:9333/devtools/browser/abc")
                        )
                    )
                )
            )
        )
        assert discover_cdp_url(page_ws) == "ws://127.0.0.1:9333/devtools/browser/abc"

        page_args = SimpleNamespace(
            context=SimpleNamespace(
                browser=SimpleNamespace(
                    browser_type=SimpleNamespace(
                        _launch_options={"args": ["--headless", "--remote-debugging-port=9229"]}
                    )
                )
            )
        )
        assert discover_cdp_url(page_args) == "http://127.0.0.1:9229"

    def test_bridge_delegation_and_auto_attach(self) -> None:
        stub = _StubClient()
        page = SimpleNamespace(url="https://example.com")

        with H4PlaywrightBridge(
            page,
            client=stub,
            cdp_url="http://127.0.0.1:9222",
            models_dir="./models",
            auto_attach=True,
        ) as bridge:
            assert bridge.attach_info == {"attached": True, "cdp_url": "http://127.0.0.1:9222"}
            bridge.observe(mode="full", include_canvas=False)
            bridge.atomic_click(ref_id="btn_1", expected_label="Save")
            bridge.verify_transition(before_fingerprint={"h_dom": "x"})
            bridge.escalate_screenshot(reason="canvas chart")
            bridge.stats()

        assert stub.closed is True
        called_methods = [name for name, _ in stub.calls]
        assert called_methods == [
            "attach",
            "observe",
            "atomic_click",
            "verify_transition",
            "escalate_screenshot",
            "stats",
        ]


class TestH4BrowserUseToolkit:
    def test_specs_invoke_and_langchain_fallback(self) -> None:
        stub = _StubClient()
        toolkit = H4BrowserUseToolkit(stub)

        specs = toolkit.as_tool_specs()
        assert [s["name"] for s in specs] == [
            "h4_observe",
            "h4_atomic_click",
            "h4_verify_transition",
            "h4_escalate_screenshot",
            "h4_stats",
        ]
        for spec in specs:
            assert "description" in spec
            assert spec["args_schema"]["type"] == "object"

        assert toolkit.invoke("h4_observe", mode="full")["mode"] == "full"
        assert toolkit.invoke("h4_atomic_click", ref_id="r1")["dispatched"] is True
        assert toolkit.invoke("h4_verify_transition")["transition_valid"] is True
        assert toolkit.invoke("h4_escalate_screenshot", reason="svg")["metadata"]["reason"] == "svg"
        assert toolkit.invoke("h4_stats")["perception_tokens_used"] == 0

        with pytest.raises(ValueError, match="Unknown H4 tool"):
            toolkit.invoke("nonexistent_tool")

        lc_tools = toolkit.get_langchain_tools()
        assert len(lc_tools) == 5

    def test_register_controller_and_registry(self) -> None:
        class MockController:
            def __init__(self) -> None:
                self.registered: list[tuple[str, str]] = []

            def action(self, description: str):
                def decorator(fn):
                    self.registered.append((fn.__name__, description))
                    return fn
                return decorator

        stub = _StubClient()
        toolkit = H4BrowserUseToolkit(stub)

        ctrl = MockController()
        names = toolkit.register(ctrl)
        assert len(names) == 5
        assert [name for name, _ in ctrl.registered] == names

        registry_holder = SimpleNamespace(registry=MockController())
        names2 = toolkit.register(registry_holder)
        assert len(names2) == 5
        assert [name for name, _ in registry_holder.registry.registered] == names2

        with pytest.raises(TypeError):
            toolkit.register(object())
