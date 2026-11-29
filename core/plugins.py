"""Plugins: Python files in the data folder's ``plugins`` directory that add menu commands, tool windows or
solvers when the program starts.

A plugin is ``plugins/<name>.py`` (or a package ``plugins/<name>/__init__.py``) with a function
``register(api)``. ``api`` is a :class:`PluginAPI`:

    def register(api):
        api.add_action("Say hello", lambda: api.notify("Hello from my plugin"))
        api.add_tool("mytool", "My analysis…", MyDialog)      # a QDialog class taking (parent)

Plugins run with the same rights as the program (like the scripting console): install only files you trust.
A plugin that fails to load is skipped and its error is shown in Plugins ▸ Loaded plugins and in the log.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("aeroflow.core.plugins")

EXAMPLE = '''"""Example AeroFlow Studio plugin: rename this file to example_plugin.py to enable it."""


def register(api):
    import math

    def lift_of_flat_plate():
        cl = 2 * math.pi * math.radians(5)
        api.notify(f"Thin-airfoil CL at 5 degrees: {cl:.3f}")

    api.add_action("Example: flat-plate lift at 5°", lift_of_flat_plate, "A one-line plugin command")
'''


@dataclass
class PluginInfo:
    name: str
    path: Path
    ok: bool
    error: str = ""
    actions: list[str] = field(default_factory=list)


class PluginAPI:
    """What a plugin's ``register(api)`` receives."""

    def __init__(self, window: Any, menu: Any, info: PluginInfo) -> None:
        self._w = window
        self._menu = menu
        self._info = info

    @property
    def window(self) -> Any:
        return self._w

    @property
    def af(self) -> Any:
        """The scripting API (same as ``af`` in the console)."""
        from core.scripting import AeroFlowAPI

        return AeroFlowAPI(self._w)

    def notify(self, text: str) -> None:
        self._w.notify(text)

    def add_action(self, text: str, callback: Callable[[], Any], tip: str = "", shortcut: str = "") -> None:
        self._w._action(self._menu, text, callback, shortcut, tip)
        self._info.actions.append(text)

    def add_tool(self, key: str, text: str, dialog_class: type, tip: str = "") -> None:
        """A tool window (a QDialog class taking ``parent``): one per key, its inputs saved in projects."""
        self.add_action(text, lambda: self._w._show_tool(f"plugin:{key}", dialog_class), tip)


def plugin_dir() -> Path:
    from config.settings import get_paths

    d = get_paths().root / "plugins"
    d.mkdir(parents=True, exist_ok=True)
    example = d / "example_plugin.py.txt"
    if not example.exists() and not (d / "example_plugin.py").exists():
        try:
            example.write_text(EXAMPLE, encoding="utf-8")
        except OSError:
            pass
    return d


def discover(directory: Path) -> list[Path]:
    files = sorted(p for p in directory.glob("*.py") if not p.name.startswith("_"))
    pkgs = sorted(p / "__init__.py" for p in directory.iterdir() if p.is_dir() and (p / "__init__.py").is_file())
    return files + pkgs


def load_all(window: Any, menu: Any, directory: Path | None = None) -> list[PluginInfo]:
    directory = directory or plugin_dir()
    out: list[PluginInfo] = []
    for path in discover(directory):
        name = path.parent.name if path.name == "__init__.py" else path.stem
        info = PluginInfo(name, path, False)
        try:
            spec = importlib.util.spec_from_file_location(f"aeroflow_plugin_{name}", path,
                                                          submodule_search_locations=[str(path.parent)]
                                                          if path.name == "__init__.py" else None)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            reg = getattr(mod, "register", None)
            if not callable(reg):
                raise AttributeError("no register(api) function")
            reg(PluginAPI(window, menu, info))
            info.ok = True
            log.info("Plugin %s loaded (%d commands)", name, len(info.actions))
        except Exception as exc:  # noqa: BLE001 - a broken plugin must not stop the program
            info.error = f"{exc}\n{traceback.format_exc(limit=3)}"
            log.warning("Plugin %s failed to load: %s", name, exc)
        out.append(info)
    return out
