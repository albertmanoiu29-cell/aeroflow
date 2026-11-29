"""Portable mode: AeroFlow Studio running from a folder or a USB stick with nothing installed.

A file named ``portable.txt`` next to ``main.py`` switches it on: the settings (an INI file instead of the Windows
registry) and all user data (logs, exports, cases, libraries, the engine library) live in the ``data`` folder beside
the program, so the whole thing moves with the folder and leaves nothing behind on the computer.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

FLAG = "portable.txt"


def app_root() -> Path:
    """The folder that holds main.py (the program folder)."""
    return Path(__file__).resolve().parent.parent


@lru_cache(maxsize=1)
def is_portable() -> bool:
    if os.environ.get("AEROFLOW_PORTABLE") in ("0", "false"):
        return False
    return os.environ.get("AEROFLOW_PORTABLE") in ("1", "true") or (app_root() / FLAG).is_file()


def data_root() -> Path:
    return app_root() / "data"


def configure_settings() -> None:
    """In portable mode, keep QSettings in data/settings (INI) - call before any QSettings is created."""
    if not is_portable():
        return
    from PySide6.QtCore import QSettings

    folder = data_root() / "settings"
    folder.mkdir(parents=True, exist_ok=True)
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(folder))


__all__ = ["FLAG", "app_root", "configure_settings", "data_root", "is_portable"]
