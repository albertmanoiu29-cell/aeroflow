"""Airfoil database browser: search the UIUC set by name, thickness and camber, preview a section, open it in the
airfoil analysis or save it as a .dat file."""

from __future__ import annotations

from typing import Optional

import pyqtgraph as pg
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from config.settings import APP_NAME, get_paths
from config.theme import PALETTE
from core import airfoil_db as db
from ui.cfd_panel import button
from ui.unit_spin import make_spin
from visualization.telemetry_charts import _card, _style_plot


class _Bridge(QObject):
    progress = Signal(str)
    done = Signal(list, str)


class AirfoilDatabaseDialog(QDialog):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Airfoil database (UIUC) — {APP_NAME}")
        self.resize(1100, 700)
        self.entries: list[db.AirfoilEntry] = []
        self.shown: list[db.AirfoilEntry] = []
        self.text = QLineEdit()
        self.text.setPlaceholderText("Name, e.g. naca 44, eppler, clark, sd70…")
        self.t_min = make_spin(0, 50, 6, 1, "%", 0.5)
        self.t_max = make_spin(0, 50, 18, 1, "%", 0.5)
        self.c_min = make_spin(-10, 15, -1, 1, "%", 0.5)
        self.c_max = make_spin(-10, 15, 10, 1, "%", 0.5)
        form = QFormLayout()
        form.addRow("Search", self.text)
        form.addRow("Thickness from", self.t_min)
        form.addRow("Thickness to", self.t_max)
        form.addRow("Camber from", self.c_min)
        form.addRow("Camber to", self.c_max)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setProperty("role", "muted")
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Section", "t/c %", "at x/c", "camber %", "at x/c"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSortingEnabled(False)
        self.table.itemSelectionChanged.connect(self._preview)
        self.table.cellDoubleClicked.connect(lambda *_: self._analyse())
        self.plot = pg.PlotWidget()
        _style_plot(self.plot, "x / c", "y / c")
        self.plot.setAspectLocked(True)
        self.curve = self.plot.plot(pen=pg.mkPen(PALETTE.cyan, width=2))
        b_an = button("Analyse in Airfoil analysis", "primary", "", "Open the section in Tools ▸ Airfoil analysis")
        b_an.clicked.connect(self._analyse)
        b_save = button("Save .dat…", "ghost", "", "Save the coordinates (Selig format)")
        b_save.clicked.connect(self._save)
        left = QVBoxLayout()
        left.addLayout(form)
        left.addWidget(self.status)
        left.addWidget(b_an)
        left.addWidget(b_save)
        note = QLabel("UIUC Airfoil Coordinates Database (M. Selig, University of Illinois), downloaded once and kept "
                      "offline. Coordinates only: open a section in the airfoil analysis for its polar at any Reynolds "
                      "number.")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        left.addWidget(note)
        left.addStretch(1)
        lw = QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(330)
        right = QVBoxLayout()
        right.addWidget(self.table, 3)
        right.addWidget(_card("Section", self.plot), 2)
        root = QHBoxLayout(self)
        root.addWidget(lw)
        root.addLayout(right, 1)
        self.text.textChanged.connect(lambda _t: self.refresh())
        for w in (self.t_min, self.t_max, self.c_min, self.c_max):
            w.valueChanged.connect(lambda _v: self.refresh())
        self._load()

    def _load(self) -> None:
        """Read the index in a worker thread (the first time it downloads and measures every section, ~15 s)."""
        import threading

        bridge = _Bridge(self)
        bridge.progress.connect(self.status.setText)
        bridge.done.connect(self._loaded)
        self.status.setText("Loading the airfoil database…")

        def work() -> None:
            try:
                bridge.done.emit(db.load_index(bridge.progress.emit), "")
            except Exception as exc:  # noqa: BLE001 - offline on first use
                bridge.done.emit([], str(exc))

        threading.Thread(target=work, name="airfoil-db", daemon=True).start()

    def _loaded(self, entries: list, error: str) -> None:
        if error:
            self.status.setText(f"Could not get the database: {error}. It is downloaded once (about 1 MB); check the "
                                "internet connection and open this window again.")
            return
        self.entries = entries
        self.refresh()

    def recompute(self) -> None:          # tool-state restore hook
        self.refresh()

    def refresh(self) -> None:
        self.shown = db.search(self.entries, self.text.text(), self.t_min.value() / 100, self.t_max.value() / 100,
                               self.c_min.value() / 100, self.c_max.value() / 100)
        self.table.setRowCount(len(self.shown))
        for r, e in enumerate(self.shown):
            for c, val in enumerate((e.name, f"{e.t_c * 100:.1f}", f"{e.x_t:.2f}", f"{e.camber * 100:.2f}", f"{e.x_c:.2f}")):
                item = QTableWidgetItem(val)
                if c:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(r, c, item)
        if self.entries:
            self.status.setText(f"{len(self.shown)} of {len(self.entries)} sections")

    def _current(self):
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows or rows[0].row() >= len(self.shown):
            return None
        e = self.shown[rows[0].row()]
        name, outline = db.outline(e.key)
        return e, name, outline

    def _preview(self) -> None:
        cur = self._current()
        if cur is not None:
            self.curve.setData(cur[2][:, 0], cur[2][:, 1])

    def _analyse(self) -> None:
        cur = self._current()
        win = self.parent()
        if cur is None or win is None or not hasattr(win, "open_airfoil_tool"):
            return
        win.open_airfoil_tool()
        dlg = win._tools.get("airfoil")
        if dlg is not None:
            dlg.set_outline(cur[1], cur[2])

    def _save(self) -> None:
        from core.exporters import write_airfoil_dat

        cur = self._current()
        if cur is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save airfoil", str(get_paths().exports / f"{cur[0].key}.dat"),
                                              "Selig airfoil (*.dat)")
        if path:
            write_airfoil_dat(path, cur[1], cur[2])
