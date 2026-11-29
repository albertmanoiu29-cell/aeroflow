"""A tool window built from a declaration: numeric inputs and choices on the left, a results text under them and
a grid of charts on the right. Subclasses list ``INPUTS`` and ``CHARTS`` and implement :meth:`QuickTool.compute`;
every input change recomputes. The inputs live in ``self.spins`` and as combo-box attributes, so projects and
undo save them like every other tool window."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget,
)

from config.settings import APP_NAME
from config.theme import PALETTE, mono_font
from ui.unit_spin import make_spin
from visualization.telemetry_charts import _card, _style_plot


@dataclass(frozen=True)
class Num:
    key: str
    label: str
    lo: float
    hi: float
    val: float
    dec: int = 2
    suffix: str = ""
    step: float = 1.0
    tip: str = ""


@dataclass(frozen=True)
class Choice:
    key: str
    label: str
    options: tuple[str, ...]


@dataclass(frozen=True)
class Chart:
    title: str
    x: str
    y: str
    equal: bool = False                # equal axis scales (shapes)


@dataclass
class Curve:
    name: str
    x: Sequence[float]
    y: Sequence[float]
    style: str = "line"                # line | dash | dot | scatter
    color: Optional[str] = None


@dataclass
class Output:
    text: str
    charts: list[list[Curve]] = field(default_factory=list)       # one list of curves per chart
    marks: list[Optional[float]] = field(default_factory=list)    # optional vertical marker per chart


def _colors() -> list[str]:
    return [PALETTE.cyan, PALETTE.warning, PALETTE.success, PALETTE.indigo, PALETTE.danger, PALETTE.sky]


class QuickTool(QDialog):
    TITLE = "Tool"
    NOTE = ""
    INPUTS: tuple = ()
    CHARTS: tuple = ()
    COLUMNS = 2

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{self.TITLE} — {APP_NAME}")
        self.resize(1180, 760)
        self.spins: dict = {}
        form = QFormLayout()
        for item in self.INPUTS:
            if isinstance(item, Num):
                w = make_spin(item.lo, item.hi, item.val, item.dec, item.suffix, item.step, item.tip)
                w.valueChanged.connect(lambda _v: self.recompute())
                self.spins[item.key] = w
            else:
                w = QComboBox()
                w.addItems(list(item.options))
                w.currentIndexChanged.connect(lambda _i: self.recompute())
                setattr(self, item.key, w)
            form.addRow(item.label, w)
        self.result = QLabel("")
        self.result.setFont(mono_font(11))
        self.result.setWordWrap(True)
        self.result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        left = QVBoxLayout()
        left.addLayout(form)
        self.add_controls(left)
        left.addWidget(self.result)
        if self.NOTE:
            note = QLabel(self.NOTE)
            note.setWordWrap(True)
            note.setProperty("role", "muted")
            left.addWidget(note)
        left.addStretch(1)
        lw = QWidget()
        lw.setLayout(left)
        scroll = QScrollArea()
        scroll.setWidget(lw)
        scroll.setWidgetResizable(True)
        scroll.setMaximumWidth(390)
        scroll.setMinimumWidth(330)
        grid = QGridLayout()
        self.plots: list[pg.PlotWidget] = []
        self._marks: list[pg.InfiniteLine] = []
        for k, ch in enumerate(self.CHARTS):
            pw = pg.PlotWidget()
            _style_plot(pw, ch.x, ch.y)
            pw.addLegend(offset=(-8, 8), labelTextColor=PALETTE.text_muted,
                         brush=pg.mkBrush(PALETTE.surface_alt + "B0"))
            if ch.equal:
                pw.setAspectLocked(True)
            line = pg.InfiniteLine(angle=90, pen=pg.mkPen(PALETTE.text_muted, width=1, style=Qt.PenStyle.DashLine))
            line.hide()
            pw.addItem(line, ignoreBounds=True)
            self.plots.append(pw)
            self._marks.append(line)
            grid.addWidget(_card(ch.title, pw), k // self.COLUMNS, k % self.COLUMNS)
        charts = QWidget()
        charts.setLayout(grid)
        root = QHBoxLayout(self)
        root.addWidget(scroll)
        root.addWidget(charts, 1)
        self.last: Optional[Output] = None
        self.recompute()

    # -- for subclasses ---------------------------------------------------------------------------------
    def add_controls(self, layout: QVBoxLayout) -> None:
        """Extra buttons under the inputs."""

    def compute(self, v: dict) -> Output:
        raise NotImplementedError

    # -- machinery --------------------------------------------------------------------------------------
    def values(self) -> dict:
        v: dict = {k: float(w.value()) for k, w in self.spins.items()}
        for item in self.INPUTS:
            if isinstance(item, Choice):
                v[item.key] = getattr(self, item.key).currentText()
        return v

    def recompute(self) -> None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = self.compute(self.values())
        except Exception as exc:  # noqa: BLE001 - show bad inputs instead of crashing the window
            self.result.setText(f"⚠ {exc}")
            return
        self.last = out
        self.result.setText(out.text)
        colors = _colors()
        for k, pw in enumerate(self.plots):
            for it in [i for i in pw.listDataItems()]:
                pw.removeItem(it)
            leg = pw.plotItem.legend
            if leg is not None:
                leg.clear()
            curves = out.charts[k] if k < len(out.charts) else []
            for j, c in enumerate(curves):
                col = c.color or colors[j % len(colors)]
                x, y = np.asarray(c.x, float), np.asarray(c.y, float)
                if c.style in ("scatter", "points"):
                    size = 6 if c.style == "scatter" else 2
                    pw.plot(x, y, pen=None, symbol="o", symbolSize=size, symbolPen=None, symbolBrush=col,
                            name=c.name or None)
                else:
                    style = {"dash": Qt.PenStyle.DashLine, "dot": Qt.PenStyle.DotLine}.get(c.style, Qt.PenStyle.SolidLine)
                    pw.plot(x, y, pen=pg.mkPen(col, width=2, style=style), name=c.name or None, connect="finite")
            mark = out.marks[k] if k < len(out.marks) else None
            if mark is not None and np.isfinite(mark):
                self._marks[k].setPos(mark)
                self._marks[k].show()
            else:
                self._marks[k].hide()
