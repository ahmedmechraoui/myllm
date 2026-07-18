"""Calculator plugin — wraps the built-in safe arithmetic evaluator."""

from __future__ import annotations

from myllm.ecosystem.tools import safe_eval


def register(pm) -> None:
    """Register the calculator tool with the plugin manager."""
    pm.registry.register(
        "calculator_plugin",
        lambda expression: float(safe_eval(expression)),
        description="Evaluate an arithmetic expression (e.g. '2 + 3 * (4 - 1)').",
        signature={"expression": "str"},
    )
