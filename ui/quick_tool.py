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
from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget,
)

from config.settings import APP_NAME
from config.theme import PALETTE, mono_font
from ui.unit_spin import make_spin
from visualization.telemetry_charts import _card, _style_plot


_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="quick-tool")


class _Bridge(QObject):
    done = Signal(int, object, object)          # generation, result, exception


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
        from ui.cfd_panel import button

        b_csv = button("Export data (CSV)…", "ghost", "", "Every chart's curves and the results, for a spreadsheet")
        b_csv.clicked.connect(self.export_csv)
        left.addWidget(b_csv)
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
        self._gen = 0
        self._bridge = _Bridge()
        self._bridge.done.connect(self._finished)
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(120)
        self._debounce.timeout.connect(self._start)
        self._apply(*self._run(self.values()))       # the first result synchronously: the window opens filled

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
        """Recompute after the inputs settle, in a worker thread: slow solvers never freeze the window."""
        self._debounce.start()

    def run_async(self, fn, done) -> None:
        """Run ``fn()`` in the worker pool and call ``done(result)`` on the GUI thread (errors go to the results)."""
        bridge = _Bridge(self)
        bridge.done.connect(lambda _g, r, e: (self.result.setText(f"⚠ {e}") if e is not None else done(r),
                                              self.setCursor(Qt.CursorShape.ArrowCursor)))
        self.setCursor(Qt.CursorShape.BusyCursor)
        _POOL.submit(lambda: self._call(bridge, fn))

    @staticmethod
    def _call(bridge: "_Bridge", fn) -> None:
        try:
            bridge.done.emit(0, fn(), None)
        except Exception as exc:  # noqa: BLE001
            bridge.done.emit(0, None, exc)

    def _run(self, v: dict):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return self.compute(v), None
        except Exception as exc:  # noqa: BLE001 - show bad inputs instead of crashing the window
            return None, exc

    def _start(self) -> None:
        self._gen += 1
        gen, v = self._gen, self.values()              # read the widgets here, on the GUI thread
        self.setCursor(Qt.CursorShape.BusyCursor)
        _POOL.submit(lambda: self._bridge.done.emit(gen, *self._run(v)))

    def _finished(self, gen: int, out, exc) -> None:
        if gen != self._gen:                           # superseded by newer inputs
            return
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self._apply(out, exc)

    def _apply(self, out: Optional[Output], exc: Optional[BaseException]) -> None:
        if exc is not None:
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

    # -- export and reports ---------------------------------------------------------------------------------
    def csv_text(self) -> str:
        """The results text and every curve as ``chart,curve,x,y`` rows."""
        out = self.last
        lines = ["# " + self.TITLE] + ["# " + ln for ln in (out.text.splitlines() if out else [])]
        lines.append("chart,curve,x,y")
        for k, ch in enumerate(self.CHARTS):
            curves = out.charts[k] if out and k < len(out.charts) else []
            for c in curves:
                name = (c.name or ch.y).replace(",", ";")
                lines += [f"{ch.title.replace(',', ';')},{name},{x:.8g},{y:.8g}" for x, y in zip(c.x, c.y)]
        return "\n".join(lines) + "\n"

    def export_csv(self) -> None:
        from PySide6.QtWidgets import QFileDialog

        from config.settings import get_paths
        from utils.validators import sanitize_filename

        path, _ = QFileDialog.getSaveFileName(self, "Export data", str(get_paths().exports /
                                              f"{sanitize_filename(self.TITLE.split(' (')[0])}.csv"), "CSV (*.csv)")
        if path:
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(self.csv_text())

    def report_section(self):
        """A combined-report section: the results as a table and every chart as a picture."""
        import tempfile
        from pathlib import Path

        from core import report_book as rb
        from visualization.telemetry_charts import export_plot_png

        rows = []
        for ln in (self.last.text.splitlines() if self.last else []):
            parts = ln.strip().split("  ", 1)
            rows.append((parts[0].strip(), parts[1].strip()) if len(parts) == 2 else (ln.strip(), ""))
        d = Path(tempfile.mkdtemp(prefix="aeroflow_tool_"))
        images = []
        for k, (ch, pw) in enumerate(zip(self.CHARTS, self.plots)):
            images.append((ch.title, export_plot_png(pw, d / f"chart{k}.png").read_bytes()))
        inputs = "; ".join(f"{it.label} {self.spins[it.key].value():g}{(' ' + it.suffix) if it.suffix else ''}"
                           if isinstance(it, Num) else f"{it.label}: {getattr(self, it.key).currentText()}"
                           for it in self.INPUTS)
        return rb.Section(self.TITLE, "Inputs: " + inputs, rows, images)
