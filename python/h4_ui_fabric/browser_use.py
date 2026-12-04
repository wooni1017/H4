"""Zero-dependency browser-use & LangChain toolkit adapter for H4."""

from __future__ import annotations

from typing import Any, Callable

_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "h4_observe",
        "description": (
            "Observe the current browser UI via H4 L1-L3 zero-token perception "
            "(DOM + canvas/visual grounding) and return interactive elements and fingerprint."
        ),
        "args_schema": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["delta", "full"],
                    "default": "delta",
                    "description": "Observation mode: 'delta' uses L2 cache when unchanged, 'full' forces refresh.",
                },
                "include_canvas": {
                    "type": "boolean",
                    "default": True,
                    "description": "Whether to run L1b visual grounding on canvas/non-DOM regions.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "h4_atomic_click",
        "description": (
            "Execute a guarded L3 atomic click on a target ref_id or (x, y) coordinate "
            "with pre-dispatch SSIM/diff drift checks and optional post-click transition verification."
        ),
        "args_schema": {
            "type": "object",
            "properties": {
                "ref_id": {
                    "type": ["string", "null"],
                    "default": None,
                    "description": "Target element ref_id from h4_observe.",
                },
                "x": {
                    "type": ["number", "null"],
                    "default": None,
                    "description": "Optional fallback X coordinate in viewport pixels.",
                },
                "y": {
                    "type": ["number", "null"],
                    "default": None,
                    "description": "Optional fallback Y coordinate in viewport pixels.",
                },
                "expected_label": {
                    "type": ["string", "null"],
                    "default": None,
                    "description": "Expected semantic label at the target for drift verification.",
                },
                "verify_transition": {
                    "type": "boolean",
                    "default": True,
                    "description": "Whether to run L3 post-click transition verification.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "h4_verify_transition",
        "description": (
            "Verify whether the most recent UI action produced a meaningful state transition "
            "using L2/L3 SSIM and semantic cosine distance."
        ),
        "args_schema": {
            "type": "object",
            "properties": {
                "before_fingerprint": {
                    "type": ["object", "null"],
                    "default": None,
                    "description": "Optional fingerprint dict captured prior to the action.",
                },
                "roi": {
                    "type": ["object", "array", "null"],
                    "default": None,
                    "description": "Optional region of interest for transition comparison.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "h4_escalate_screenshot",
        "description": (
            "Escalate to an L4 fallback screenshot (base64 PNG + metadata) when L1-L3 "
            "zero-token grounding cannot resolve an ambiguity."
        ),
        "args_schema": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Explicit reason why L4 visual escalation is required.",
                },
                "roi": {
                    "type": ["object", "array", "null"],
                    "default": None,
                    "description": "Optional region of interest to crop.",
                },
            },
            "required": ["reason"],
        },
    },
    {
        "name": "h4_stats",
        "description": (
            "Return cumulative H4 perception token usage, L2 cache hit rate, "
            "L3 aborts prevented, L4 escalations, and hardware adapter stats."
        ),
        "args_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
]


class H4BrowserUseToolkit:
    """Adapter exposing H4 MCP tools to ``browser-use`` and LangChain without hard dependencies."""

    def __init__(self, bridge_or_client: Any) -> None:
        self._target = bridge_or_client
        self._handlers: dict[str, Callable[..., Any]] = self._build_handlers()

    def _build_handlers(self) -> dict[str, Callable[..., Any]]:
        target = self._target

        def h4_observe(mode: str = "delta", include_canvas: bool = True) -> dict[str, Any]:
            return target.observe(mode=mode, include_canvas=include_canvas)

        def h4_atomic_click(
            ref_id: str | None = None,
            x: float | None = None,
            y: float | None = None,
            expected_label: str | None = None,
            verify_transition: bool = True,
        ) -> dict[str, Any]:
            return target.atomic_click(
                ref_id=ref_id,
                x=x,
                y=y,
                expected_label=expected_label,
                verify_transition=verify_transition,
            )

        def h4_verify_transition(
            before_fingerprint: dict[str, Any] | None = None,
            roi: dict[str, Any] | list[float] | None = None,
        ) -> dict[str, Any]:
            return target.verify_transition(
                before_fingerprint=before_fingerprint,
                roi=roi,
            )

        def h4_escalate_screenshot(
            reason: str,
            roi: dict[str, Any] | list[float] | None = None,
        ) -> dict[str, Any]:
            return target.escalate_screenshot(reason=reason, roi=roi)

        def h4_stats() -> dict[str, Any]:
            return target.stats()

        return {
            "h4_observe": h4_observe,
            "h4_atomic_click": h4_atomic_click,
            "h4_verify_transition": h4_verify_transition,
            "h4_escalate_screenshot": h4_escalate_screenshot,
            "h4_stats": h4_stats,
        }

    def as_tool_specs(self) -> list[dict[str, Any]]:
        """Return portable tool specification dicts (``name``, ``description``, ``args_schema``)."""
        return [
            {
                "name": spec["name"],
                "description": spec["description"],
                "args_schema": spec["args_schema"],
            }
            for spec in _TOOL_SPECS
        ]

    def invoke(self, tool_name: str, **kwargs: Any) -> Any:
        """Invoke an H4 tool by name with keyword arguments."""
        handler = self._handlers.get(tool_name)
        if handler is None:
            available = ", ".join(sorted(self._handlers))
            raise ValueError(f"Unknown H4 tool '{tool_name}'. Available: {available}")
        return handler(**kwargs)

    def get_langchain_tools(self) -> list[Any]:
        """Return ``langchain_core.tools.StructuredTool`` instances if available, else portable descriptors."""
        try:
            from langchain_core.tools import StructuredTool  # type: ignore[import-not-found]
        except ImportError:
            return [
                {
                    "name": spec["name"],
                    "description": spec["description"],
                    "args_schema": spec["args_schema"],
                    "func": self._handlers[spec["name"]],
                }
                for spec in _TOOL_SPECS
            ]

        tools: list[Any] = []
        for spec in _TOOL_SPECS:
            name = spec["name"]
            tools.append(
                StructuredTool.from_function(
                    func=self._handlers[name],
                    name=name,
                    description=spec["description"],
                )
            )
        return tools

    def register(self, controller: Any) -> list[str]:
        """Register all H4 tools on a ``browser-use`` ``Controller`` or ``Registry``."""
        if hasattr(controller, "action") and callable(controller.action):
            action_decorator = controller.action
        elif hasattr(controller, "registry") and hasattr(controller.registry, "action"):
            action_decorator = controller.registry.action
        else:
            raise TypeError(
                "controller must expose an .action(...) or .registry.action(...) decorator."
            )

        registered: list[str] = []
        for spec in _TOOL_SPECS:
            name = spec["name"]
            fn = self._handlers[name]
            decorator = action_decorator(spec["description"])
            decorator(fn)
            registered.append(name)
        return registered
