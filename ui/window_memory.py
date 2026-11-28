"""Multi-monitor support: every tool and lab window remembers where it was (screen, position, size) and comes back
there next time; any window can be sent to the next screen.

Geometry is kept with ``QWidget.saveGeometry`` (it records the screen) under ``windows/<key>`` in the settings. If
that screen is gone the next time, Qt places the window on a screen that exists.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QByteArray, QEvent, QObject, QSettings, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QWidget

from config.settings import APP_NAME, ORG_NAME


def _settings() -> QSettings:
    return QSettings(ORG_NAME, APP_NAME)


class _Saver(QObject):
    def __init__(self, win: QWidget, key: str) -> None:
        super().__init__(win)
        self.win, self.key = win, key
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(600)
        self.timer.timeout.connect(self.save)

    def eventFilter(self, obj: QObject, ev: QEvent) -> bool:  # noqa: N802
        t = ev.type()
        if obj is self.win:
            if t in (QEvent.Type.Hide, QEvent.Type.Close):
                self.save()
            elif t in (QEvent.Type.Move, QEvent.Type.Resize) and self.win.isVisible():
                self.timer.start()
        return False

    def save(self) -> None:
        try:
            if self.win.isWindow():
                _settings().setValue(f"windows/{self.key}", self.win.saveGeometry())
        except RuntimeError:
            pass


def remember(win: QWidget, key: str, restore: bool = True) -> None:
    """Restore ``win``'s last geometry (if any) and keep saving it."""
    if getattr(win, "_aeroflow_memory", None) == key:
        return
    if restore:
        restore_geometry(win, key)
    saver = _Saver(win, key)
    win.installEventFilter(saver)
    win._aeroflow_memory = key


def restore_geometry(win: QWidget, key: str) -> bool:
    geo = _settings().value(f"windows/{key}")
    if isinstance(geo, QByteArray) and not geo.isEmpty():
        return bool(win.restoreGeometry(geo))
    return False


def forget_all() -> None:
    s = _settings()
    s.beginGroup("windows")
    s.remove("")
    s.endGroup()


def next_screen(win: QWidget) -> Optional[str]:
    """Move ``win`` to the next screen, keeping its place relative to the screen; returns the screen's name, or
    None when there is only one screen."""
    screens = QGuiApplication.screens()
    if len(screens) < 2:
        return None
    cur = win.screen() or QGuiApplication.primaryScreen()
    k = screens.index(cur) if cur in screens else 0
    nxt = screens[(k + 1) % len(screens)]
    was_max, was_full = win.isMaximized(), win.isFullScreen()
    if was_max or was_full:
        win.showNormal()
    a, b = cur.availableGeometry(), nxt.availableGeometry()
    g = win.frameGeometry()
    # same relative position, scaled to the new screen, kept inside it
    rx = (g.x() - a.x()) / max(a.width(), 1)
    ry = (g.y() - a.y()) / max(a.height(), 1)
    w, h = min(g.width(), b.width()), min(g.height(), b.height())
    x = int(b.x() + rx * b.width())
    y = int(b.y() + ry * b.height())
    x = min(max(x, b.x()), b.x() + b.width() - w)
    y = min(max(y, b.y()), b.y() + b.height() - h)
    win.move(x, y)
    if win.width() > w or win.height() > h:
        win.resize(w, h)
    if was_full:
        win.showFullScreen()
    elif was_max:
        win.showMaximized()
    return nxt.name()


__all__ = ["forget_all", "next_screen", "remember", "restore_geometry"]
