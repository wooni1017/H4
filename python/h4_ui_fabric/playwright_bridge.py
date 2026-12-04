"""Playwright Page bridge for the H4 Zero-Token UI Fabric."""

from __future__ import annotations

import os
import re
import urllib.error
import urllib.request
from typing import Any

from h4_ui_fabric.client import H4Client

DEFAULT_CDP_URL = "http://127.0.0.1:9222"
_REMOTE_DEBUGGING_PORT_RE = re.compile(r"--remote-debugging-port=(\d+)")


def _extract_port_from_args(args: Any) -> int | None:
    """Extract ``--remote-debugging-port=<port>`` from browser launch args."""
    if not isinstance(args, (list, tuple)):
        return None
    for idx, arg in enumerate(args):
        text = str(arg)
        match = _REMOTE_DEBUGGING_PORT_RE.search(text)
        if match:
            return int(match.group(1))
        if text == "--remote-debugging-port" and idx + 1 < len(args):
            try:
                return int(str(args[idx + 1]))
            except ValueError:
                continue
    return None


def _discover_from_playwright_page(page: Any) -> str | None:
    """Inspect Playwright page/context/browser internals for a CDP endpoint."""
    context = getattr(page, "context", None)
    browser = getattr(context, "browser", None) if context is not None else getattr(page, "browser", None)
    if browser is None:
        return None

    candidates = [browser, getattr(browser, "_impl_obj", None)]
    for obj in candidates:
        if obj is None:
            continue

        for attr in ("cdp_url", "_cdp_url", "ws_endpoint", "_ws_endpoint"):
            val = getattr(obj, attr, None)
            if isinstance(val, str) and val:
                return val

        conn = getattr(obj, "_connection", None)
        if conn is not None:
            transport = getattr(conn, "_transport", None)
            for container in (conn, transport):
                if container is None:
                    continue
                for attr in ("cdp_url", "_cdp_url", "ws_endpoint", "_ws_endpoint", "_url", "url"):
                    val = getattr(container, attr, None)
                    if isinstance(val, str) and (val.startswith("http://") or val.startswith("ws://") or val.startswith("wss://")):
                        return val

        for opts_attr in ("_launch_options", "launch_options"):
            opts = getattr(obj, opts_attr, None)
            if isinstance(opts, dict):
                port = _extract_port_from_args(opts.get("args"))
                if port is not None:
                    return f"http://127.0.0.1:{port}"

        browser_type = getattr(obj, "browser_type", None) or getattr(obj, "_browser_type", None)
        if browser_type is not None:
            for opts_attr in ("_launch_options", "launch_options"):
                opts = getattr(browser_type, opts_attr, None)
                if isinstance(opts, dict):
                    port = _extract_port_from_args(opts.get("args"))
                    if port is not None:
                        return f"http://127.0.0.1:{port}"

    return None


def _probe_cdp_port(port: int = 9222, timeout_s: float = 0.25) -> str | None:
    """Return ``http://127.0.0.1:<port>`` if a Chromium CDP endpoint responds."""
    url = f"http://127.0.0.1:{port}/json/version"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            if resp.status == 200:
                return f"http://127.0.0.1:{port}"
    except (OSError, urllib.error.URLError, ValueError):
        return None
    return None


def discover_cdp_url(page: Any = None, explicit_cdp_url: str | None = None) -> str:
    """Resolve the CDP URL from explicit arg, ``H4_CDP_URL``, Playwright internals, or localhost probe."""
    if explicit_cdp_url:
        return explicit_cdp_url

    env_url = os.environ.get("H4_CDP_URL")
    if env_url:
        return env_url

    if page is not None:
        from_page = _discover_from_playwright_page(page)
        if from_page:
            return from_page

    probed = _probe_cdp_port(9222)
    if probed:
        return probed

    return DEFAULT_CDP_URL


class H4PlaywrightBridge:
    """High-level bridge binding a Playwright ``Page`` to an ``H4Client``."""

    def __init__(
        self,
        page: Any,
        *,
        client: Any = None,
        cdp_url: str | None = None,
        models_dir: str | None = None,
        auto_attach: bool = True,
    ) -> None:
        self.page = page
        self._owns_client = client is None
        self._client = client if client is not None else H4Client()
        self.cdp_url = discover_cdp_url(page, explicit_cdp_url=cdp_url)
        self.models_dir = models_dir if models_dir is not None else "./models"
        self.attach_info: dict[str, Any] | None = None

        if auto_attach:
            self.attach()

    @property
    def client(self) -> Any:
        """Return the underlying ``H4Client`` (or injected stub)."""
        return self._client

    def attach(self, target_url_contains: str | None = None) -> dict[str, Any]:
        """Attach the H4 MCP server to the resolved CDP target."""
        self.attach_info = self._client.attach(
            cdp_url=self.cdp_url,
            models_dir=self.models_dir,
            target_url_contains=target_url_contains,
        )
        return self.attach_info

    def observe(
        self,
        mode: str = "delta",
        include_canvas: bool = True,
    ) -> dict[str, Any]:
        """Delegate ``h4_observe`` to the underlying client."""
        return self._client.observe(mode=mode, include_canvas=include_canvas)

    def atomic_click(
        self,
        ref_id: str | None = None,
        x: float | None = None,
        y: float | None = None,
        expected_label: str | None = None,
        verify_transition: bool = True,
    ) -> dict[str, Any]:
        """Delegate ``h4_atomic_click`` to the underlying client."""
        return self._client.atomic_click(
            ref_id=ref_id,
            x=x,
            y=y,
            expected_label=expected_label,
            verify_transition=verify_transition,
        )

    def verify_transition(
        self,
        before_fingerprint: dict[str, Any] | None = None,
        roi: dict[str, Any] | list[float] | None = None,
    ) -> dict[str, Any]:
        """Delegate ``h4_verify_transition`` to the underlying client."""
        return self._client.verify_transition(
            before_fingerprint=before_fingerprint,
            roi=roi,
        )

    def escalate_screenshot(
        self,
        reason: str,
        roi: dict[str, Any] | list[float] | None = None,
    ) -> dict[str, Any]:
        """Delegate ``h4_escalate_screenshot`` to the underlying client."""
        return self._client.escalate_screenshot(reason=reason, roi=roi)

    def stats(self) -> dict[str, Any]:
        """Delegate ``h4_stats`` to the underlying client."""
        return self._client.stats()

    def close(self) -> None:
        """Close the underlying client if it supports ``close()``."""
        if hasattr(self._client, "close"):
            self._client.close()

    def __enter__(self) -> H4PlaywrightBridge:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
