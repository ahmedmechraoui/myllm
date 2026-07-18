"""Datetime plugin — exposes a friendly current-time tool."""

from __future__ import annotations

from datetime import datetime


def _now(timezone: str = "local", fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    """Return the current date/time."""
    if timezone.lower() == "utc":
        return datetime.utcnow().strftime(fmt)
    return datetime.now().strftime(fmt)


def register(pm) -> None:
    """Register the datetime tool with the plugin manager."""
    pm.registry.register(
        "datetime_plugin",
        _now,
        description="Get the current date/time. timezone can be 'local' or 'utc'.",
        signature={"timezone": "str", "fmt": "str"},
    )
