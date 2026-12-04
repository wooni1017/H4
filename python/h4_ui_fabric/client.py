"""Stdio JSON-RPC 2.0 MCP client for the H4 Zero-Token UI Fabric server."""

from __future__ import annotations

import base64
import collections
import json
import os
import queue
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, Sequence


class H4McpError(RuntimeError):
    """Raised when the H4 MCP server fails, times out, or returns an error."""

    def __init__(
        self,
        message: str,
        *,
        code: int | None = None,
        data: Any = None,
        stderr_tail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.data = data
        self.stderr_tail = stderr_tail

    def __str__(self) -> str:
        parts = [super().__str__()]
        if self.code is not None:
            parts.append(f"(code={self.code})")
        if self.stderr_tail:
            parts.append(f"[stderr: {self.stderr_tail}]")
        return " ".join(parts)


def _candidate_repo_roots() -> list[Path]:
    """Return plausible repository roots for locating target/{release,debug}."""
    roots: list[Path] = []
    package_root = Path(__file__).resolve().parents[2]
    for candidate in (package_root, Path.cwd()):
        if candidate not in roots:
            roots.append(candidate)
    return roots


def discover_h4_binary(
    explicit_path: str | os.PathLike[str] | None = None,
) -> Path | None:
    """Locate the ``h4-mcp`` executable across standard build and PATH locations."""
    candidates: list[Path] = []

    if explicit_path is not None:
        candidates.append(Path(explicit_path))

    env_bin = os.environ.get("H4_MCP_BIN")
    if env_bin:
        candidates.append(Path(env_bin))

    candidates.extend(
        [
            Path("C:/cargo_target/h4-ui-fabric/release/h4-mcp.exe"),
            Path("C:/cargo_target/h4-ui-fabric/debug/h4-mcp.exe"),
        ]
    )

    for root in _candidate_repo_roots():
        for profile in ("release", "debug"):
            candidates.append(root / "target" / profile / "h4-mcp.exe")
            candidates.append(root / "target" / profile / "h4-mcp")

    for path in candidates:
        if path.is_file():
            return path.resolve()

    which_hit = shutil.which("h4-mcp")
    if which_hit:
        return Path(which_hit).resolve()

    return None


class H4Client:
    """Synchronous stdio JSON-RPC 2.0 client for ``h4-mcp.exe``."""

    PROTOCOL_VERSION = "2024-11-05"

    def __init__(
        self,
        binary_path: str | os.PathLike[str] | Sequence[str] | None = None,
        *,
        env: dict[str, str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.timeout_s = float(timeout_s)
        self._closed = False
        self._next_id = 0
        self._io_lock = threading.Lock()
        self._stdout_queue: queue.Queue[dict[str, Any] | Exception | None] = queue.Queue()
        self._stderr_lines: collections.deque[str] = collections.deque(maxlen=200)
        self.initialize_result: dict[str, Any] = {}

        cmd = self._resolve_command(binary_path)
        proc_env = os.environ.copy()
        if env:
            proc_env.update(env)

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd) if cwd is not None else None,
            env=proc_env,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        self._stdout_thread = threading.Thread(
            target=self._drain_stdout,
            name="h4-mcp-stdout",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            name="h4-mcp-stderr",
            daemon=True,
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

        try:
            self._handshake()
        except Exception:
            self.close()
            raise

    @staticmethod
    def _resolve_command(
        binary_path: str | os.PathLike[str] | Sequence[str] | None,
    ) -> list[str]:
        if isinstance(binary_path, (list, tuple)):
            if not binary_path:
                raise H4McpError("Empty command sequence provided for h4-mcp.")
            return [str(part) for part in binary_path]

        resolved = discover_h4_binary(binary_path)
        if resolved is None:
            raise H4McpError(
                "Could not locate h4-mcp binary. Set H4_MCP_BIN or pass binary_path."
            )
        return [str(resolved)]

    def _drain_stdout(self) -> None:
        assert self._proc.stdout is not None
        try:
            for raw_line in self._proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    self._stdout_queue.put(json.loads(line))
                except json.JSONDecodeError as exc:
                    self._stdout_queue.put(
                        H4McpError(
                            f"Invalid JSON-RPC line from h4-mcp: {exc}",
                            data=line,
                        )
                    )
        except Exception as exc:  # pragma: no cover - defensive pipe guard
            self._stdout_queue.put(exc)
        finally:
            self._stdout_queue.put(None)

    def _drain_stderr(self) -> None:
        assert self._proc.stderr is not None
        try:
            for raw_line in self._proc.stderr:
                self._stderr_lines.append(raw_line.rstrip("\r\n"))
        except Exception:
            pass

    def _stderr_tail(self, max_lines: int = 10) -> str | None:
        if not self._stderr_lines:
            return None
        tail = list(self._stderr_lines)[-max_lines:]
        return " | ".join(tail)

    def _ensure_open(self) -> None:
        if self._closed:
            raise H4McpError("H4Client is closed.")
        exit_code = self._proc.poll()
        if exit_code is not None:
            raise H4McpError(
                f"h4-mcp process exited unexpectedly with code {exit_code}.",
                stderr_tail=self._stderr_tail(),
            )

    def _write_message(self, payload: dict[str, Any]) -> None:
        self._ensure_open()
        assert self._proc.stdin is not None
        encoded = json.dumps(payload, separators=(",", ":")) + "\n"
        try:
            self._proc.stdin.write(encoded)
            self._proc.stdin.flush()
        except OSError as exc:
            raise H4McpError(
                f"Failed to write to h4-mcp stdin: {exc}",
                stderr_tail=self._stderr_tail(),
            ) from exc

    def _request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        with self._io_lock:
            self._next_id += 1
            req_id = self._next_id
            message: dict[str, Any] = {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": method,
            }
            if params is not None:
                message["params"] = params

            self._write_message(message)

            while True:
                try:
                    item = self._stdout_queue.get(timeout=self.timeout_s)
                except queue.Empty as exc:
                    raise H4McpError(
                        f"Timed out after {self.timeout_s}s waiting for '{method}' response.",
                        stderr_tail=self._stderr_tail(),
                    ) from exc

                if item is None:
                    exit_code = self._proc.poll()
                    raise H4McpError(
                        f"h4-mcp closed stdout while waiting for '{method}' (exit={exit_code}).",
                        stderr_tail=self._stderr_tail(),
                    )

                if isinstance(item, Exception):
                    if isinstance(item, H4McpError):
                        raise item
                    raise H4McpError(
                        f"Error reading from h4-mcp stdout: {item}",
                        stderr_tail=self._stderr_tail(),
                    ) from item

                # Skip server-initiated notifications while awaiting our response id.
                if "id" not in item:
                    continue

                if item.get("id") != req_id:
                    continue

                if "error" in item and item["error"] is not None:
                    err = item["error"]
                    raise H4McpError(
                        str(err.get("message", "Unknown JSON-RPC error")),
                        code=err.get("code"),
                        data=err.get("data"),
                        stderr_tail=self._stderr_tail(),
                    )

                return item.get("result")

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        with self._io_lock:
            message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
            if params is not None:
                message["params"] = params
            self._write_message(message)

    def _handshake(self) -> None:
        result = self._request(
            "initialize",
            {
                "protocolVersion": self.PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "h4-ui-fabric", "version": "0.1.0"},
            },
        )
        self.initialize_result = result if isinstance(result, dict) else {}
        self._notify("notifications/initialized", {})

    def ping(self) -> dict[str, Any]:
        """Send an MCP ``ping`` request and return the server result."""
        result = self._request("ping", {})
        return result if isinstance(result, dict) else {}

    def list_tools(self) -> list[dict[str, Any]]:
        """Return the tool definitions advertised by ``tools/list``."""
        result = self._request("tools/list", {})
        if not isinstance(result, dict):
            return []
        tools = result.get("tools", [])
        return list(tools) if isinstance(tools, list) else []

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Invoke an MCP tool via ``tools/call`` and validate ``isError``."""
        result = self._request(
            "tools/call",
            {"name": name, "arguments": arguments or {}},
        )
        if not isinstance(result, dict):
            raise H4McpError(f"Unexpected non-object tools/call result for '{name}'.")

        if result.get("isError"):
            content = result.get("content", [])
            text_parts = [
                str(block.get("text", ""))
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            ]
            detail = " ".join(part for part in text_parts if part).strip()
            raise H4McpError(
                detail or f"Tool '{name}' returned isError=true.",
                data=result,
                stderr_tail=self._stderr_tail(),
            )
        return result

    @staticmethod
    def _extract_json_payload(result: dict[str, Any]) -> dict[str, Any]:
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            return structured

        for block in result.get("content", []):
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text":
                text = block.get("text", "")
                try:
                    parsed = json.loads(text)
                except (TypeError, json.JSONDecodeError):
                    return {"text": text}
                if isinstance(parsed, dict):
                    return parsed
                return {"value": parsed}
        return {}

    def _call_tool_json(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._extract_json_payload(self.call_tool(name, arguments))

    def attach(
        self,
        cdp_url: str = "http://127.0.0.1:9222",
        models_dir: str = "./models",
        target_url_contains: str | None = None,
    ) -> dict[str, Any]:
        """Attach the H4 fabric to a running Chromium CDP target."""
        args: dict[str, Any] = {
            "cdp_url": cdp_url,
            "models_dir": models_dir,
        }
        if target_url_contains is not None:
            args["target_url_contains"] = target_url_contains
        return self._call_tool_json("h4_attach", args)

    def observe(
        self,
        mode: str = "delta",
        include_canvas: bool = True,
    ) -> dict[str, Any]:
        """Observe the current UI state via L1-L3 zero-token perception."""
        return self._call_tool_json(
            "h4_observe",
            {"mode": mode, "include_canvas": include_canvas},
        )

    def atomic_click(
        self,
        ref_id: str | None = None,
        x: float | None = None,
        y: float | None = None,
        expected_label: str | None = None,
        verify_transition: bool = True,
    ) -> dict[str, Any]:
        """Execute a guarded L3 atomic click with optional transition verification."""
        args: dict[str, Any] = {"verify_transition": verify_transition}
        if ref_id is not None:
            args["ref_id"] = ref_id
        if x is not None:
            args["x"] = x
        if y is not None:
            args["y"] = y
        if expected_label is not None:
            args["expected_label"] = expected_label
        return self._call_tool_json("h4_atomic_click", args)

    def verify_transition(
        self,
        before_fingerprint: dict[str, Any] | None = None,
        roi: dict[str, Any] | list[float] | None = None,
    ) -> dict[str, Any]:
        """Verify whether an action produced a meaningful post-action transition."""
        args: dict[str, Any] = {}
        if before_fingerprint is not None:
            args["before_fingerprint"] = before_fingerprint
        if roi is not None:
            args["roi"] = roi
        return self._call_tool_json("h4_verify_transition", args)

    def escalate_screenshot(
        self,
        reason: str,
        roi: dict[str, Any] | list[float] | None = None,
    ) -> dict[str, Any]:
        """Request an L4 fallback screenshot and decode image bytes + metadata."""
        args: dict[str, Any] = {"reason": reason}
        if roi is not None:
            args["roi"] = roi

        result = self.call_tool("h4_escalate_screenshot", args)
        content = result.get("content", [])

        image_base64 = ""
        image_bytes = b""
        mime_type = "image/png"
        metadata: Any = {}

        for block in content:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type == "image" and not image_base64:
                raw_data = str(block.get("data", ""))
                mime_type = str(block.get("mimeType", "image/png"))
                image_base64 = raw_data
                if raw_data:
                    try:
                        image_bytes = base64.b64decode(raw_data)
                    except Exception as exc:
                        raise H4McpError(
                            f"Failed to decode base64 screenshot from h4_escalate_screenshot: {exc}"
                        ) from exc
            elif block_type == "text":
                text = str(block.get("text", ""))
                try:
                    metadata = json.loads(text)
                except json.JSONDecodeError:
                    metadata = {"text": text}

        return {
            "image_bytes": image_bytes,
            "image_base64": image_base64,
            "mime_type": mime_type,
            "metadata": metadata,
            "raw_content": content,
        }

    def stats(self) -> dict[str, Any]:
        """Return cumulative perception token, cache, and latency statistics."""
        return self._call_tool_json("h4_stats", {})

    def close(self) -> None:
        """Close the stdio connection and terminate the ``h4-mcp`` subprocess."""
        if self._closed:
            return
        self._closed = True

        for pipe in (self._proc.stdin,):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

        if self._proc.poll() is None:
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)

        for pipe in (self._proc.stdout, self._proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    def __enter__(self) -> H4Client:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
