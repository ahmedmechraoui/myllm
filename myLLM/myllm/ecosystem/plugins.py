"""Plugin loader.

A plugin is a Python file in ``plugins/`` (or any directory) that exposes
a ``register(plugin_manager: PluginManager) -> None`` function. The
function typically registers one or more tools with the registry.

Example ``plugins/echo.py``::

    def register(pm):
        pm.registry.register("echo", lambda text: text, description="Echo back the input.")
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import List, Optional

from .tools import ToolRegistry


class PluginManager:
    """Loads plugins and lets them register tools."""

    def __init__(self, registry: Optional[ToolRegistry] = None) -> None:
        self.registry = registry or ToolRegistry()
        self.loaded: List[str] = []

    def load_from_file(self, path: str | Path) -> bool:
        """Load a single plugin file. Returns True on success."""
        path = Path(path)
        if not path.exists():
            print(f"[plugins] file not found: {path}")
            return False
        modname = f"_myllm_plugin_{path.stem}"
        spec = importlib.util.spec_from_file_location(modname, path)
        if spec is None or spec.loader is None:
            return False
        module = importlib.util.module_from_spec(spec)
        sys.modules[modname] = module
        try:
            spec.loader.exec_module(module)
        except Exception as e:
            print(f"[plugins] error loading {path}: {e}")
            return False
        register = getattr(module, "register", None)
        if register is None:
            print(f"[plugins] {path} has no register() function — skipping")
            return False
        register(self)
        self.loaded.append(str(path))
        print(f"[plugins] loaded {path}")
        return True

    def load_from_dir(self, dir_path: str | Path) -> int:
        """Load every ``*.py`` file in ``dir_path``. Returns the count loaded."""
        dir_path = Path(dir_path)
        if not dir_path.exists():
            return 0
        count = 0
        for p in sorted(dir_path.glob("*.py")):
            if p.name.startswith("_"):
                continue
            if self.load_from_file(p):
                count += 1
        return count


def load_plugins(
    registry: Optional[ToolRegistry] = None,
    plugin_dir: str | Path = "plugins",
) -> PluginManager:
    """Convenience helper: build a PluginManager and load ``plugin_dir``."""
    pm = PluginManager(registry=registry)
    pm.load_from_dir(plugin_dir)
    return pm
