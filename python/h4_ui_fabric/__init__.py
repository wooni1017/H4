"""Python browser adapter for the H4 Zero-Token UI Fabric MCP server."""

from h4_ui_fabric.browser_use import H4BrowserUseToolkit
from h4_ui_fabric.client import H4Client, H4McpError, discover_h4_binary
from h4_ui_fabric.playwright_bridge import H4PlaywrightBridge

__all__ = [
    "H4Client",
    "H4McpError",
    "H4PlaywrightBridge",
    "H4BrowserUseToolkit",
    "discover_h4_binary",
]
