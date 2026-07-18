"""Tool registry and tool-calling loop.

A *tool* is a named, callable function with a docstring describing its
arguments. The registry exposes ``call(name, args)`` and a
``detect_and_run`` method that scans model output for tool-call markers
(either ``<tool>name|arg1=val1|arg2=val2</tool>`` or a JSON object
``{"tool": "name", "args": {...}}``) and executes them.
"""

from __future__ import annotations

import ast
import json
import operator
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Safe arithmetic evaluator for the calculator tool.
# ---------------------------------------------------------------------------

_SAFE_BINOPS: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval(expr: str) -> float:
    """Evaluate a purely arithmetic expression safely.

    Uses ``ast`` to parse, then walks the tree only allowing numeric
    literals and the operators in ``_SAFE_BINOPS``. Names (functions,
    variables) are explicitly forbidden — so ``__import__`` and friends
    are unreachable.
    """
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"invalid expression: {e}") from e

    def _ev(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError(f"disallowed constant: {node.value!r}")
        if isinstance(node, ast.BinOp):
            op = _SAFE_BINOPS.get(type(node.op))
            if op is None:
                raise ValueError(f"disallowed operator: {type(node.op).__name__}")
            return op(_ev(node.left), _ev(node.right))
        if isinstance(node, ast.UnaryOp):
            op = _SAFE_BINOPS.get(type(node.op))
            if op is None:
                raise ValueError(f"disallowed unary op: {type(node.op).__name__}")
            return op(_ev(node.operand))
        raise ValueError(f"disallowed node: {type(node).__name__}")

    result = _ev(tree)
    if isinstance(result, bool):
        return float(result)
    return result


# ---------------------------------------------------------------------------
# Tool protocol
# ---------------------------------------------------------------------------


@dataclass
class Tool:
    """A registered tool."""

    name: str
    fn: Callable[..., Any]
    description: str = ""
    signature: Dict[str, str] = field(default_factory=dict)  # argname -> type str

    def call(self, **kwargs) -> Any:
        return self.fn(**kwargs)


@dataclass
class ToolCall:
    """Result of a single tool invocation."""

    name: str
    args: Dict[str, Any]
    result: Any
    ok: bool = True
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Built-in tools
# ---------------------------------------------------------------------------


def tool_calculator(expression: str) -> float:
    """Evaluate an arithmetic expression like ``2 + 3 * (4 - 1)``."""
    return float(safe_eval(expression))


def tool_datetime(timezone: str = "utc", fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    """Return the current date/time as a formatted string."""
    if timezone.lower() == "utc":
        return datetime.utcnow().strftime(fmt)
    return datetime.now().strftime(fmt)


def tool_web_fetch(url: str, max_chars: int = 2000) -> str:
    """Fetch a URL and return (truncated) text. STUB — returns a placeholder.

    In production you'd swap this for a real HTTP client + HTML stripper.
    """
    try:
        import requests  # lazy import
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        text = resp.text
    except Exception as e:
        return f"[web_fetch error] {e}"
    return text[:max_chars]


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class ToolRegistry:
    """A registry of named tools."""

    TOOL_CALL_RE_XML = re.compile(r"<tool>\s*([^|<]+?)\s*(?:\|([^<]*?))?\s*</tool>", re.DOTALL)
    TOOL_CALL_RE_JSON = re.compile(r"\{\s*\"tool\"\s*:\s*\"([^\"]+)\"\s*,\s*\"args\"\s*:\s*(\{[^}]*\})\s*\}", re.DOTALL)

    def __init__(self) -> None:
        self.tools: Dict[str, Tool] = {}
        # Register the built-in tools by default.
        self.register("calculator", tool_calculator, description="Evaluate an arithmetic expression.", signature={"expression": "str"})
        self.register("datetime", tool_datetime, description="Get the current date/time.", signature={"timezone": "str", "fmt": "str"})
        self.register("web_fetch", tool_web_fetch, description="Fetch text from a URL (stub).", signature={"url": "str", "max_chars": "int"})

    def register(
        self,
        name: str,
        fn: Callable[..., Any],
        description: str = "",
        signature: Optional[Dict[str, str]] = None,
    ) -> None:
        """Add a tool to the registry."""
        self.tools[name] = Tool(
            name=name,
            fn=fn,
            description=description or (fn.__doc__ or ""),
            signature=signature or {},
        )

    def get(self, name: str) -> Optional[Tool]:
        return self.tools.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self.tools

    def list(self) -> List[str]:
        return sorted(self.tools.keys())

    def describe(self) -> str:
        """Return a human-readable description of all tools (for system prompts)."""
        lines = ["Available tools:"]
        for name in self.list():
            t = self.tools[name]
            args = ", ".join(f"{k}: {v}" for k, v in t.signature.items()) or "(no args)"
            lines.append(f"- {name}({args}): {t.description}")
        return "\n".join(lines)

    def call(self, name: str, **kwargs) -> ToolCall:
        """Invoke a tool by name."""
        tool = self.get(name)
        if tool is None:
            return ToolCall(name=name, args=kwargs, result=None, ok=False, error=f"unknown tool: {name}")
        try:
            result = tool.fn(**kwargs)
            return ToolCall(name=name, args=kwargs, result=result, ok=True)
        except Exception as e:
            return ToolCall(name=name, args=kwargs, result=None, ok=False, error=str(e))

    # ----- tool-call detection -----

    def detect_and_run(self, text: str) -> Tuple[str, List[ToolCall]]:
        """Scan ``text`` for tool calls, execute them, and return the
        annotated text plus a list of :class:`ToolCall` results.

        Supports two syntaxes:

        1. ``<tool>name|arg1=val1|arg2=val2</tool>``
        2. ``{"tool": "name", "args": {"arg1": "val1"}}`` (JSON object)

        Tool calls are replaced in-place with ``<result>...</result>``.
        """
        calls: List[ToolCall] = []

        def _exec(name: str, args: Dict[str, Any]) -> str:
            call = self.call(name, **args)
            calls.append(call)
            if call.ok:
                return f"<result tool=\"{name}\">{call.result}</result>"
            return f"<result tool=\"{name}\" error=\"{call.error}\"/>"

        # --- XML style ---
        def _xml_repl(m: re.Match) -> str:
            name = m.group(1).strip()
            arg_str = (m.group(2) or "").strip()
            args: Dict[str, Any] = {}
            for piece in arg_str.split("|"):
                piece = piece.strip()
                if not piece:
                    continue
                if "=" in piece:
                    k, v = piece.split("=", 1)
                    args[k.strip()] = v.strip()
                else:
                    # Positional fallback — assume single-arg tools take "expression".
                    args.setdefault("expression", piece)
            return _exec(name, args)

        text = self.TOOL_CALL_RE_XML.sub(_xml_repl, text)

        # --- JSON style ---
        def _json_repl(m: re.Match) -> str:
            name = m.group(1).strip()
            try:
                args = json.loads(m.group(2))
                if not isinstance(args, dict):
                    args = {}
            except json.JSONDecodeError:
                args = {}
            return _exec(name, args)

        text = self.TOOL_CALL_RE_JSON.sub(_json_repl, text)
        return text, calls
