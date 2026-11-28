"""Annotations on charts: right-click any chart to pin a note, or an arrow with a note, at that spot (and to remove
them). They are part of the chart, so screenshots, PDF and combined reports include them."""

from __future__ import annotations

import html
import math

import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QInputDialog, QMenu

from config.theme import PALETTE

NOTE_COLOUR = "#FDE68A"


def enable(pw: pg.PlotWidget) -> None:
    """Give a plot widget the right-click note menu (idempotent)."""
    if getattr(pw, "_aeroflow_notes_enabled", False):
        return
    pw._aeroflow_notes_enabled = True
    pw._aeroflow_notes = []
    pw.scene().sigMouseClicked.connect(lambda ev, w=pw: _clicked(w, ev))


def _clicked(pw: pg.PlotWidget, ev) -> None:
    if ev.button() != Qt.MouseButton.RightButton or ev.isAccepted():
        return
    vb = pw.getPlotItem().vb
    if not vb.sceneBoundingRect().contains(ev.scenePos()):
        return
    p = vb.mapSceneToView(ev.scenePos())
    ev.accept()
    menu = QMenu(pw)
    a_note = menu.addAction("Add a note here…")
    a_arrow = menu.addAction("Add an arrow with a note…")
    menu.addSeparator()
    a_clear = menu.addAction("Remove the notes from this chart")
    a_clear.setEnabled(bool(pw._aeroflow_notes))
    chosen = menu.exec(QCursor.pos())
    if chosen is a_clear:
        clear(pw)
    elif chosen in (a_note, a_arrow):
        text, ok = QInputDialog.getText(pw, "Note", "Text of the note:")
        if ok and text.strip():
            add_note(pw, p.x(), p.y(), text.strip(), arrow=chosen is a_arrow)


def add_note(pw: pg.PlotWidget, x: float, y: float, text: str, arrow: bool = False) -> list:
    """Pin ``text`` at data coordinates (x, y); with ``arrow`` an arrow points at the spot from the note."""
    enable(pw)
    items = []
    label = pg.TextItem(html=f'<div style="color:#111;background:{NOTE_COLOUR};padding:3px 6px;'
                             f'border-radius:4px">{html.escape(text)}</div>',
                        anchor=(0.0, 1.0) if arrow else (0.5, 1.2))
    if arrow:
        vb = pw.getPlotItem().vb
        # offset the note up and to the right by a fixed number of pixels, whatever the axis scales
        px = vb.viewPixelSize()
        dx, dy = 45 * px[0], 35 * px[1]
        label.setPos(QPointF(x + dx, y + dy))
        ang = math.degrees(math.atan2(-35.0, 45.0))      # tail up and right, towards the note
        head = pg.ArrowItem(pos=(x, y), angle=ang, headLen=14, tipAngle=30, tailLen=40, tailWidth=2,
                            pen=pg.mkPen(NOTE_COLOUR), brush=pg.mkBrush(NOTE_COLOUR))
        pw.addItem(head, ignoreBounds=True)
        items.append(head)
    else:
        label.setPos(QPointF(x, y))
        dot = pg.ScatterPlotItem([x], [y], size=7, brush=pg.mkBrush(NOTE_COLOUR), pen=pg.mkPen(PALETTE.surface))
        pw.addItem(dot, ignoreBounds=True)
        items.append(dot)
    label.setZValue(50)
    pw.addItem(label, ignoreBounds=True)
    items.append(label)
    pw._aeroflow_notes.append(items)
    return items


def clear(pw: pg.PlotWidget) -> None:
    for group in getattr(pw, "_aeroflow_notes", []):
        for it in group:
            try:
                pw.removeItem(it)
            except Exception:  # noqa: BLE001
                pass
    pw._aeroflow_notes = []


def count(pw: pg.PlotWidget) -> int:
    return len(getattr(pw, "_aeroflow_notes", []))


__all__ = ["add_note", "clear", "count", "enable"]
