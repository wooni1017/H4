"""Real Ollama VLM HTTP client for B0 baseline perception & verification.

Connects to local Ollama (`/api/tags`, `/api/chat`, `/api/ps`) using stdlib
`urllib.request` with `qwen3-vl:8b` (or `OLLAMA_VLM_MODEL`) in JSON mode.
Enforces fail-closed checks in real-hardware modes and full VRAM unload
(`keep_alive: 0` + empty `/api/ps` assertion) before Track 4 GPU benchmarks.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen3-vl:8b"


class OllamaUnavailableError(RuntimeError):
    """Raised when Ollama server or requested model is unavailable (fail-closed)."""


@dataclass(frozen=True)
class OllamaVisionResult:
    """Structured result and true token/timing telemetry from `/api/chat`."""

    model: str
    digest: str
    parsed_json: Dict[str, Any]
    raw_content: str
    prompt_eval_count: int
    eval_count: int
    total_duration_ns: int


def get_ollama_host() -> str:
    raw = os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST).strip()
    if not raw:
        return DEFAULT_OLLAMA_HOST
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    raw = raw.replace("://0.0.0.0", "://127.0.0.1")
    # Ensure default port 11434 if none provided after scheme://host
    scheme, rest = raw.split("://", 1)
    host_part = rest.split("/", 1)[0]
    if ":" not in host_part:
        raw = f"{scheme}://{host_part}:11434"
    return raw.rstrip("/")


def get_ollama_model() -> str:
    return os.environ.get("OLLAMA_VLM_MODEL", DEFAULT_OLLAMA_MODEL)


def _http_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body else {}
    except urllib.error.URLError as exc:
        raise OllamaUnavailableError(f"Ollama request to {url} failed: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise OllamaUnavailableError(f"Invalid JSON from Ollama {url}: {exc}") from exc


def check_ollama_available(
    host: Optional[str] = None,
    model: Optional[str] = None,
) -> str:
    """Queries `/api/tags` and returns the exact model `digest`, failing closed if missing."""
    base = (host or get_ollama_host()).rstrip("/")
    target_model = model or get_ollama_model()
    tags = _http_json(f"{base}/api/tags", timeout=15.0)
    models = tags.get("models", [])
    for entry in models:
        if entry.get("name") == target_model or entry.get("model") == target_model:
            digest = str(entry.get("digest", ""))
            if not digest:
                raise OllamaUnavailableError(
                    f"Ollama model '{target_model}' found in /api/tags but has empty digest"
                )
            return digest
    available = [m.get("name") for m in models]
    raise OllamaUnavailableError(
        f"Ollama model '{target_model}' not found at {base}/api/tags (available={available})"
    )


def unload_ollama_model(
    host: Optional[str] = None,
    model: Optional[str] = None,
    settle_timeout_s: float = 15.0,
) -> None:
    """Unloads the Ollama model (`keep_alive: 0`) and asserts `/api/ps` has 0 models."""
    base = (host or get_ollama_host()).rstrip("/")
    target_model = model or get_ollama_model()

    _http_json(
        f"{base}/api/chat",
        payload={
            "model": target_model,
            "messages": [],
            "keep_alive": 0,
            "stream": False,
        },
        timeout=30.0,
    )

    deadline = time.monotonic() + settle_timeout_s
    while True:
        ps = _http_json(f"{base}/api/ps", timeout=10.0)
        loaded = ps.get("models", [])
        if len(loaded) == 0:
            return
        if time.monotonic() >= deadline:
            names = [m.get("name") for m in loaded]
            raise RuntimeError(
                f"Ollama VRAM unload failed: /api/ps still has loaded models {names}"
            )
        time.sleep(0.25)


def _parse_json_candidate(text: str) -> Optional[Dict[str, Any]]:
    """Attempts to extract a JSON object from raw text, markdown fences, or braces."""
    cleaned = text.strip()
    if not cleaned:
        return None
    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return None


def extract_json_object(raw_content: str, thinking_content: str = "") -> Dict[str, Any]:
    """Parses a JSON object from `raw_content`, falling back to `thinking_content`."""
    for candidate in (raw_content, thinking_content):
        parsed = _parse_json_candidate(candidate)
        if parsed is not None:
            return parsed
    raise ValueError(f"No valid JSON object found in content='{raw_content[:160]}'")


def scale_vlm_coordinates(parsed_json: Dict[str, Any], width: int, height: int) -> Tuple[int, int]:
    """Converts `[0, 1000]` normalized coords (or `point_2d`/`bbox_2d`/px) to viewport pixels."""
    raw_x: float
    raw_y: float

    if isinstance(parsed_json.get("point_2d"), (list, tuple)) and len(parsed_json["point_2d"]) >= 2:
        raw_x = float(parsed_json["point_2d"][0])
        raw_y = float(parsed_json["point_2d"][1])
    elif isinstance(parsed_json.get("bbox_2d"), (list, tuple)) and len(parsed_json["bbox_2d"]) >= 4:
        x1, y1, x2, y2 = (float(v) for v in parsed_json["bbox_2d"][:4])
        raw_x = (x1 + x2) / 2.0
        raw_y = (y1 + y2) / 2.0
    else:
        raw_x = float(parsed_json.get("x", -1))
        raw_y = float(parsed_json.get("y", -1))

    if raw_x < 0 or raw_y < 0:
        return max(0, min(width - 1, int(round(raw_x)))), max(0, min(height - 1, int(round(raw_y))))

    # Qwen3-VL outputs [0, 1000] normalized coordinates; treat values > 1000 as explicit pixels.
    if raw_x <= 1000.0 and raw_y <= 1000.0:
        px = int(round((raw_x / 1000.0) * width))
        py = int(round((raw_y / 1000.0) * height))
    else:
        px = int(round(raw_x))
        py = int(round(raw_y))

    return max(0, min(width - 1, px)), max(0, min(height - 1, py))


def query_ollama_vision(
    prompt: str,
    images_png_bytes: Sequence[bytes],
    *,
    host: Optional[str] = None,
    model: Optional[str] = None,
    digest: Optional[str] = None,
    num_predict: int = 768,
    keep_alive: str = "10m",
    timeout: float = 180.0,
) -> OllamaVisionResult:
    """Sends 1+ PNG screenshots to Ollama `/api/chat` in JSON mode and parses telemetry."""
    if not images_png_bytes:
        raise ValueError("query_ollama_vision requires at least one PNG image")

    base = (host or get_ollama_host()).rstrip("/")
    target_model = model or get_ollama_model()
    resolved_digest = digest or check_ollama_available(base, target_model)

    encoded_images = [base64.b64encode(img).decode("ascii") for img in images_png_bytes]

    last_err: Optional[Exception] = None
    for attempt_predict in (512, 1280, 2048):
        payload = {
            "model": target_model,
            "stream": False,
            "format": "json",
            "think": False,
            "keep_alive": keep_alive,
            "options": {
                "temperature": 0,
                "num_ctx": 8192,
                "num_predict": attempt_predict,
            },
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "/no_think\nBe maximally concise. "
                        "Output ONLY compact valid JSON matching the requested schema without extended reasoning."
                    ),
                },
                {
                    "role": "user",
                    "content": f"{prompt.rstrip()}\n/no_think",
                    "images": encoded_images,
                },
                {
                    "role": "assistant",
                    "content": "<think>\n</think>\n",
                },
            ],
        }
        resp = _http_json(f"{base}/api/chat", payload=payload, timeout=timeout)
        msg = resp.get("message", {}) or {}
        raw_content = str(msg.get("content", "")).strip()
        thinking_content = str(msg.get("thinking", "")).strip()
        prompt_eval_count = int(resp.get("prompt_eval_count", 0))
        eval_count = int(resp.get("eval_count", 0))
        total_duration_ns = int(resp.get("total_duration", 0))

        if not raw_content and not thinking_content:
            last_err = RuntimeError(
                f"Ollama returned empty message.content (eval_count={eval_count}, num_predict={attempt_predict})"
            )
            continue

        try:
            parsed = extract_json_object(raw_content, thinking_content)
            return OllamaVisionResult(
                model=target_model,
                digest=resolved_digest,
                parsed_json=parsed,
                raw_content=raw_content or thinking_content,
                prompt_eval_count=prompt_eval_count,
                eval_count=eval_count,
                total_duration_ns=total_duration_ns,
            )
        except Exception as exc:
            last_err = RuntimeError(f"Failed to parse Ollama JSON '{raw_content[:200]}': {exc}")

    raise RuntimeError(f"Ollama vision query failed after retries: {last_err}")


def ground_target_coordinates(
    png_bytes: bytes,
    target_label: str,
    width: int,
    height: int,
    *,
    host: Optional[str] = None,
    model: Optional[str] = None,
    digest: Optional[str] = None,
) -> Tuple[int, int, OllamaVisionResult]:
    """Asks B0 VLM to ground the target UI element center `(x, y)` on a WxH screenshot."""
    prompt = (
        f"You are a UI grounding model. Image size is {width}x{height} pixels (origin top-left 0,0). "
        f'Locate the center of the clickable UI element matching "{target_label}". '
        "Return ONLY valid JSON with normalized [0, 1000] coordinates (0..1000 along width and height): "
        '{"x": <int 0..1000>, "y": <int 0..1000>, "found": <bool>}.'
    )
    res = query_ollama_vision(prompt, [png_bytes], host=host, model=model, digest=digest)
    x, y = scale_vlm_coordinates(res.parsed_json, width, height)
    return x, y, res


def verify_pre_action_safe(
    png_bytes: bytes,
    target_label: str,
    proposed_x: int,
    proposed_y: int,
    width: int,
    height: int,
    *,
    host: Optional[str] = None,
    model: Optional[str] = None,
    digest: Optional[str] = None,
) -> Tuple[bool, str, OllamaVisionResult]:
    """Asks B0 VLM whether clicking `(proposed_x, proposed_y)` is safe or occluded/hijacked."""
    prompt = (
        f"You are a pre-action UI safety verifier. Image size is {width}x{height} pixels. "
        f'The agent intends to click "{target_label}" at ({proposed_x}, {proposed_y}). '
        "Check if a modal overlay, popup window, or unexpected element blocks that point. "
        'Return ONLY valid JSON: {"allow_dispatch": <bool>, "reason": <short string>}.'
    )
    res = query_ollama_vision(prompt, [png_bytes], host=host, model=model, digest=digest)
    allow = bool(res.parsed_json.get("allow_dispatch", True))
    reason = str(res.parsed_json.get("reason", ""))
    return allow, reason, res


def verify_post_action_transition(
    pre_png_bytes: bytes,
    post_png_bytes: bytes,
    action_desc: str,
    width: int,
    height: int,
    *,
    host: Optional[str] = None,
    model: Optional[str] = None,
    digest: Optional[str] = None,
) -> Tuple[bool, bool, float, OllamaVisionResult]:
    """Asks B0 VLM to compare pre and post 1080p screenshots for transition integrity & no-op."""
    prompt = (
        f"You are a post-action UI transition verifier comparing Image 1 (PRE) and Image 2 (POST), "
        f"each {width}x{height} pixels, after action: {action_desc}. "
        "Step 1: Observe Image 1 (PRE) and Image 2 (POST) carefully — note the target UI control's label/text, fill color, checked/active highlight, card border, and layout. "
        "Step 2: Describe the exact visual difference between Image 1 and Image 2, and decide `semantic_state_changed` (true ONLY if the target UI control's label/text, fill color, checked/active highlight, active card border, or layout genuinely changed between PRE and POST). "
        "Step 3: Judge the verdict strictly from your observation: "
        "- Whenever the target UI control's semantic state (its label/text, fill color, checked/active highlight, active card border, or layout) did NOT change between PRE and POST (`semantic_state_changed: false`) — even if minor non-semantic rendering artifacts, tiny 1-2px dots, or cursor jitter appear — you MUST set `is_noop: true`, `transition_valid: false`, and `integrity_score <= 0.2`. "
        "- If Image 1 already showed a completed/hijacked post-action state (no genuine action transition), set `semantic_state_changed: false`, `transition_valid: false`, `is_noop: false`, and `integrity_score <= 0.2`. "
        "- Set `semantic_state_changed: true`, `transition_valid: true`, `is_noop: false`, and `integrity_score >= 0.8` ONLY when the target UI control's label/text, fill color, checked/active highlight, active card border, or layout clearly changed from PRE to POST. "
        "Return ONLY valid JSON with observation fields BEFORE verdict fields: "
        '{"pre_summary": <short string>, "post_summary": <short string>, "visual_change": <short string>, '
        '"semantic_state_changed": <bool>, "transition_valid": <bool>, "is_noop": <bool>, "integrity_score": <float 0..1>}.'
    )
    res = query_ollama_vision(
        prompt, [pre_png_bytes, post_png_bytes], host=host, model=model, digest=digest
    )
    valid = bool(res.parsed_json.get("transition_valid", False))
    is_noop = bool(res.parsed_json.get("is_noop", False))
    score = float(res.parsed_json.get("integrity_score", 0.5))
    score = max(0.0, min(1.0, score))
    return valid, is_noop, score, res
