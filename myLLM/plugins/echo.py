"""Echo plugin — minimal example plugin that just echoes input."""

from __future__ import annotations


def _echo(text: str) -> str:
    """Echo back the input text."""
    return text


def register(pm) -> None:
    """Register the echo tool with the plugin manager."""
    pm.registry.register(
        "echo",
        _echo,
        description="Echo back whatever text you pass in.",
        signature={"text": "str"},
    )
