"""Minimal pure-vision stdio JSON-RPC 2.0 MCP server over Playwright CDP.

Exposes strictly 4 pure-vision tools (zero DOM, zero accessibility tree,
zero evaluate/locator):
  - cu_screenshot
  - cu_click
  - cu_type
  - cu_scroll
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
from typing import Any

from PIL import Image
from playwright.sync_api import Browser, Page, Playwright, sync_playwright

PROTOCOL_VERSION = "2024-11-05"
DEFAULT_CDP_URL = "http://127.0.0.1:9222"
ORACLE_HOST_SUBSTR = "127.0.0.1:18440"

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "cu_screenshot",
        "description": "Capture a pure-vision PNG screenshot of the active browser viewport.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "cu_click",
        "description": "Click at viewport coordinates (x, y) using the mouse.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "x": {"type": "number", "description": "X coordinate in CSS pixels."},
                "y": {"type": "number", "description": "Y coordinate in CSS pixels."},
                "button": {
                    "type": "string",
                    "enum": ["left", "right", "middle"],
                    "default": "left",
                },
            },
            "required": ["x", "y"],
            "additionalProperties": False,
        },
    },
    {
        "name": "cu_type",
        "description": "Type text via keyboard events, optionally pressing Enter.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text to type."},
                "submit": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, press Enter after typing.",
                },
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "cu_scroll",
        "description": "Scroll the viewport by (dx, dy) wheel delta.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "dx": {"type": "number", "default": 0},
                "dy": {"type": "number", "default": 400},
            },
            "additionalProperties": False,
        },
    },
]


def select_target_page(browser: Browser) -> Page:
    """Pick the first non-devtools page matching 127.0.0.1:18440, else first non-devtools page."""
    non_devtools: list[Page] = []
    for ctx in browser.contexts:
        for page in ctx.pages:
            url = page.url or ""
            if url.startswith("devtools://"):
                continue
            if ORACLE_HOST_SUBSTR in url:
                return page
            non_devtools.append(page)
    if non_devtools:
        return non_devtools[0]
    if browser.contexts and browser.contexts[0].pages:
        return browser.contexts[0].pages[0]
    if browser.contexts:
        return browser.contexts[0].new_page()
    ctx = browser.new_context()
    return ctx.new_page()


class PureVisionSession:
    """Keeps a warm Playwright CDP connection and dispatches the 4 vision tools."""

    def __init__(self, cdp_url: str) -> None:
        self.cdp_url = cdp_url
        self._pw: Playwright | None = None
        self._browser: Browser | None = None
        self._page: Page | None = None
        self.screenshot_count: int = 0

    def _ensure_page(self) -> Page:
        if self._page is not None and not self._page.is_closed():
            if self._browser is not None and self._browser.is_connected():
                return self._page
        if self._pw is None:
            self._pw = sync_playwright().start()
        if self._browser is None or not self._browser.is_connected():
            self._browser = self._pw.chromium.connect_over_cdp(self.cdp_url)
        self._page = select_target_page(self._browser)
        return self._page

    def close(self) -> None:
        try:
            if self._browser is not None:
                self._browser.close()
        except Exception:
            pass
        try:
            if self._pw is not None:
                self._pw.stop()
        except Exception:
            pass
        self._browser = None
        self._page = None
        self._pw = None

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "cu_screenshot":
            return self._screenshot()
        if name == "cu_click":
            return self._click(
                x=float(arguments["x"]),
                y=float(arguments["y"]),
                button=str(arguments.get("button", "left")),
            )
        if name == "cu_type":
            return self._type(
                text=str(arguments["text"]),
                submit=bool(arguments.get("submit", False)),
            )
        if name == "cu_scroll":
            return self._scroll(
                dx=float(arguments.get("dx", 0)),
                dy=float(arguments.get("dy", 400)),
            )
        raise KeyError(f"Unknown tool: {name}")

    def _screenshot(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        page = self._ensure_page()
        raw_png = page.screenshot(type="png")
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        with Image.open(io.BytesIO(raw_png)) as img:
            width, height = img.size

        b64 = base64.b64encode(raw_png).decode("ascii")
        self.screenshot_count += 1
        meta = {
            "width": width,
            "height": height,
            "png_bytes": len(raw_png),
            "base64_bytes": len(b64),
            "latency_ms": latency_ms,
            "screenshot_count": self.screenshot_count,
        }
        return {
            "content": [
                {"type": "image", "data": b64, "mimeType": "image/png"},
                {"type": "text", "text": json.dumps(meta)},
            ]
        }

    def _click(self, x: float, y: float, button: str = "left") -> dict[str, Any]:
        t0 = time.perf_counter()
        page = self._ensure_page()
        page.mouse.click(x, y, button=button)  # type: ignore[arg-type]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        payload = {
            "clicked": True,
            "x": x,
            "y": y,
            "button": button,
            "latency_ms": latency_ms,
        }
        return {"content": [{"type": "text", "text": json.dumps(payload)}]}

    def _type(self, text: str, submit: bool = False) -> dict[str, Any]:
        t0 = time.perf_counter()
        page = self._ensure_page()
        page.keyboard.type(text)
        if submit:
            page.keyboard.press("Enter")
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        payload = {
            "typed_len": len(text),
            "submit": submit,
            "latency_ms": latency_ms,
        }
        return {"content": [{"type": "text", "text": json.dumps(payload)}]}

    def _scroll(self, dx: float = 0.0, dy: float = 400.0) -> dict[str, Any]:
        t0 = time.perf_counter()
        page = self._ensure_page()
        page.mouse.wheel(dx, dy)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        payload = {
            "scrolled": [dx, dy],
            "latency_ms": latency_ms,
        }
        return {"content": [{"type": "text", "text": json.dumps(payload)}]}


def handle_jsonrpc_request(
    req: dict[str, Any],
    session: PureVisionSession,
) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request and return response dict (or None for notifications)."""
    req_id = req.get("id")
    method = req.get("method")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None

    if req_id is None:
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "cu-mcp-server", "version": "0.1.0"},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": TOOLS_SCHEMA},
        }

    if method == "tools/call":
        tool_name = params.get("name", "")
        arguments = params.get("arguments") or {}
        try:
            result = session.call_tool(tool_name, arguments)
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except KeyError as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": str(exc)},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio(cdp_url: str) -> int:
    """Run the stdio JSON-RPC 2.0 loop."""
    session = PureVisionSession(cdp_url=cdp_url)
    print(f"[cu-mcp-server] starting stdio loop (cdp_url={cdp_url})", file=sys.stderr, flush=True)
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                sys.stdout.write(json.dumps(err) + "\n")
                sys.stdout.flush()
                continue

            resp = handle_jsonrpc_request(req, session)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    finally:
        session.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pure-vision stdio MCP server over CDP")
    parser.add_argument(
        "--cdp-url",
        default=os.environ.get("CU_CDP_URL", DEFAULT_CDP_URL),
        help="Chromium CDP endpoint URL (default: env CU_CDP_URL or http://127.0.0.1:9222)",
    )
    args = parser.parse_args(argv)
    return serve_stdio(args.cdp_url)


if __name__ == "__main__":
    raise SystemExit(main())
