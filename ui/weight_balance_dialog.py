"""Weight and balance sheet: items with masses and arms, the CG envelope, the standard loading cases and the fuel
line (see :mod:`core.weight_balance`)."""

from __future__ import annotations

import csv
from typing import Callable, Optional

import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QLabel, QPushButton,
    QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from config.settings import APP_NAME, get_paths
from config.theme import PALETTE, mono_font
from core import weight_balance as wb
from ui.wing_dialog import _plot, _spin
from visualization.telemetry_charts import _card

COLS = ("Aboard", "Item", "Kind", "Mass (kg)", "Arm (m)")


class WeightBalanceDialog(QDialog):
    def __init__(self, from_design: Optional[Callable[[], Optional[dict]]] = None,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Weight and balance — {APP_NAME}")
        self.resize(1300, 820)
        self._from_design = from_design
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(list(COLS))
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for c in (0, 2, 3, 4):
            hh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        b_add = QPushButton("Add item")
        b_add.clicked.connect(lambda: self._add_row(wb.Item("New item", 10.0, 2.5)))
        b_del = QPushButton("Remove")
        b_del.clicked.connect(self._remove_rows)
        b_csv = QPushButton("Export loading sheet (CSV)…")
        b_csv.clicked.connect(self._export)
        self.b_design = QPushButton("Take MAC, MTOW and neutral point from Aircraft design")
        self.b_design.clicked.connect(self._take_design)
        self.b_design.setEnabled(from_design is not None)
        trow = QHBoxLayout()
        trow.addWidget(b_add)
        trow.addWidget(b_del)
        trow.addStretch(1)
        trow.addWidget(b_csv)
        self.lemac = _spin(-50.0, 100.0, 2.10, 3, "m", 0.05, "Leading edge of the mean aerodynamic chord, aft of the "
                           "datum")
        self.mac = _spin(0.05, 30.0, 1.50, 3, "m", 0.05, "Mean aerodynamic chord")
        self.mtow = _spin(0.1, 600000.0, 1150.0, 1, "kg", 10.0, "Maximum take-off mass")
        self.mzfm = _spin(0.0, 600000.0, 0.0, 1, "kg", 10.0, "Maximum zero-fuel mass (0: none)")
        self.np_ = _spin(0.0, 100.0, 45.0, 1, "% MAC", 1.0, "Neutral point (stick fixed)")
        self.fuel = _spin(0.0, 100.0, 100.0, 0, "%", 5.0, "Fuel aboard for the 'as ticked' loading")
        self.env = QComboBox()
        self.env.addItem("Normal category (light aircraft)", "normal")
        self.env.addItem("Utility category (narrower)", "utility")
        self.env.addItem("Transport (wide, % MAC 10-35)", "transport")
        form = QFormLayout()
        for t, w in (("MAC leading edge", self.lemac), ("MAC", self.mac), ("Max take-off mass", self.mtow),
                     ("Max zero-fuel mass", self.mzfm), ("Neutral point", self.np_), ("Fuel aboard", self.fuel),
                     ("Envelope", self.env)):
            form.addRow(t, w)
        self.info = QLabel("")
        self.info.setFont(mono_font(10))
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        left = QVBoxLayout()
        left.addWidget(self.table, 3)
        left.addLayout(trow)
        left.addWidget(self.b_design)
        left.addLayout(form)
        left.addWidget(self.info, 2)
        lw = QWidget()
        lw.setLayout(left)
        self.p_env = _plot("CG (% MAC)", "mass (kg)", legend=True)
        self.c_env = self.p_env.plot(name="envelope", pen=pg.mkPen(PALETTE.text, width=2))
        self.c_mtow = pg.InfiniteLine(angle=0, pen=pg.mkPen(PALETTE.danger, width=1, style=Qt.PenStyle.DashLine))
        self.c_np = pg.InfiniteLine(angle=90, pen=pg.mkPen(PALETTE.warning, width=1, style=Qt.PenStyle.DotLine),
                                    label="neutral point", labelOpts={"color": PALETTE.warning, "position": 0.9})
        self.p_env.addItem(self.c_mtow)
        self.p_env.addItem(self.c_np)
        self.c_fuel = self.p_env.plot(name="fuel burn (as ticked)", pen=pg.mkPen(PALETTE.cyan, width=2))
        self.s_cases = pg.ScatterPlotItem(size=11, pen=pg.mkPen("#FFFFFF", width=1))
        self.p_env.addItem(self.s_cases)
        self.case_labels: list[pg.TextItem] = []
        self.p_side = _plot("arm aft of the datum (m)", "")
        self.p_side.getPlotItem().hideAxis("left")
        self.s_items = pg.ScatterPlotItem(pen=pg.mkPen("#FFFFFF", width=0.8))
        self.p_side.addItem(self.s_items)
        self.l_cg = pg.InfiniteLine(angle=90, pen=pg.mkPen(PALETTE.cyan, width=2), label="CG",
                                    labelOpts={"color": PALETTE.cyan, "position": 0.92})
        self.p_side.addItem(self.l_cg)
        self.mac_bar = self.p_side.plot(pen=pg.mkPen(PALETTE.warning, width=6))
        self.side_labels: list[pg.TextItem] = []
        right = QVBoxLayout()
        right.addWidget(_card("CG envelope and loading cases", self.p_env), 3)
        right.addWidget(_card("Where the masses are (amber bar: the MAC)", self.p_side), 2)
        rw = QWidget()
        rw.setLayout(right)
        split = QSplitter()
        split.addWidget(lw)
        split.addWidget(rw)
        split.setSizes([560, 740])
        root = QHBoxLayout(self)
        root.addWidget(split)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self.recompute)
        self._loading = False
        self.table.itemChanged.connect(lambda _i: self._timer.start())
        for sp in (self.lemac, self.mac, self.mtow, self.mzfm, self.np_, self.fuel):
            sp.valueChanged.connect(lambda _v: self._timer.start())
        self.env.currentIndexChanged.connect(lambda _i: self._timer.start())
        self.set_aircraft(wb.light_aircraft())

    # -- table ------------------------------------------------------------------------------------------------
    def _add_row(self, it: wb.Item) -> None:
        self._loading = True
        r = self.table.rowCount()
        self.table.insertRow(r)
        chk = QTableWidgetItem()
        chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
        chk.setCheckState(Qt.CheckState.Checked if it.include else Qt.CheckState.Unchecked)
        self.table.setItem(r, 0, chk)
        self.table.setItem(r, 1, QTableWidgetItem(it.name))
        kind = QComboBox()
        kind.addItems(list(wb.KINDS))
        kind.setCurrentText(it.kind)
        kind.currentIndexChanged.connect(lambda _i: self._timer.start())
        self.table.setCellWidget(r, 2, kind)
        self.table.setItem(r, 3, QTableWidgetItem(f"{it.mass:g}"))
        self.table.setItem(r, 4, QTableWidgetItem(f"{it.arm:g}"))
        self._loading = False
        self._timer.start()

    def _remove_rows(self) -> None:
        for r in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(r)
        self._timer.start()

    def items(self) -> list[wb.Item]:
        out = []
        for r in range(self.table.rowCount()):
            try:
                mass = float(self.table.item(r, 3).text().replace(",", "."))
                arm = float(self.table.item(r, 4).text().replace(",", "."))
            except (AttributeError, ValueError):
                continue
            kind = self.table.cellWidget(r, 2)
            out.append(wb.Item(self.table.item(r, 1).text(), mass, arm, kind.currentText() if kind else "Equipment",
                               self.table.item(r, 0).checkState() == Qt.CheckState.Checked))
        return out

    # -- model ------------------------------------------------------------------------------------------------
    def envelope(self) -> list[tuple[float, float]]:
        m = self.mtow.value()
        lo = 0.55 * m
        kind = self.env.currentData()
        if kind == "utility":
            return [(17.0, lo), (17.0, 0.75 * m), (22.0, 0.9 * m), (30.0, 0.9 * m), (30.0, lo)]
        if kind == "transport":
            return [(12.0, lo), (10.0, 0.8 * m), (16.0, m), (33.0, m), (35.0, 0.85 * m), (35.0, lo)]
        return [(15.0, lo), (15.0, 0.77 * m), (25.0, m), (36.5, m), (36.5, lo)]

    def aircraft(self) -> wb.Aircraft:
        return wb.Aircraft(self.items(), self.lemac.value(), self.mac.value(), self.mtow.value(), self.mtow.value(),
                           self.mzfm.value(), self.np_.value() / 100.0, self.envelope())

    def set_aircraft(self, ac: wb.Aircraft) -> None:
        self._loading = True
        self.table.setRowCount(0)
        for it in ac.items:
            self._add_row(it)
        for sp, v in ((self.lemac, ac.lemac), (self.mac, ac.mac), (self.mtow, ac.mtow), (self.mzfm, ac.mzfm),
                      (self.np_, ac.neutral_point * 100.0)):
            sp.setValue(v)
        self._loading = False
        self.recompute()

    def get_state(self) -> dict:
        d = self.aircraft().to_dict()
        d["fuel_pct"] = self.fuel.value()
        d["envelope_kind"] = self.env.currentData()
        return d

    def set_state(self, st: dict) -> None:
        self.set_aircraft(wb.Aircraft.from_dict({k: v for k, v in st.items() if k not in ("fuel_pct",
                                                                                          "envelope_kind")}))
        self.fuel.setValue(float(st.get("fuel_pct", 100.0)))
        i = self.env.findData(st.get("envelope_kind", "normal"))
        if i >= 0:
            self.env.setCurrentIndex(i)

    def _take_design(self) -> None:
        d = self._from_design() if self._from_design else None
        if not d:
            self.info.setText("Open Tools ▸ Aircraft design first: its MAC, take-off mass and neutral point are used.")
            return
        self.mac.setValue(d["mac"])
        self.mtow.setValue(d["mtow"])
        self.np_.setValue(d["neutral_point"] * 100.0)
        for r in range(self.table.rowCount()):
            kind = self.table.cellWidget(r, 2)
            if kind is not None and kind.currentText() == "Fuel" and d.get("fuel"):
                self.table.item(r, 3).setText(f"{d['fuel']:g}")
        self.recompute()

    # -- results ----------------------------------------------------------------------------------------------
    def recompute(self) -> None:
        if self._loading:
            return
        ac = self.aircraft()
        env = ac.envelope + ac.envelope[:1]
        self.c_env.setData([p[0] for p in env], [p[1] for p in env])
        self.c_mtow.setPos(ac.mtow)
        self.c_np.setPos(ac.neutral_point * 100.0)
        cases = wb.standard_cases(ac)
        ticked = wb.load(ac, "As ticked", None, self.fuel.value() / 100.0)
        allc = cases + [ticked]
        spots = [{"pos": (c.cg_mac, c.mass), "brush": pg.mkBrush(PALETTE.success if c.inside else PALETTE.danger),
                  "symbol": "star" if c is ticked else "o", "size": 16 if c is ticked else 10} for c in allc]
        self.s_cases.setData(spots)
        for t in self.case_labels:
            self.p_env.removeItem(t)
        self.case_labels = []
        for k, c in enumerate(allc):
            t = pg.TextItem(str(k + 1) if c is not ticked else "now", color=PALETTE.text_muted, anchor=(-0.4, 0.5))
            t.setPos(c.cg_mac, c.mass)
            self.p_env.addItem(t)
            self.case_labels.append(t)
        fx, fm = wb.fuel_line(ac)
        self.c_fuel.setData(fx, fm)
        # side view
        its = [i for i in ac.items if i.mass > 0]
        if its:
            mmax = max(i.mass for i in its)
            self.s_items.setData([{"pos": (i.arm, 0.0), "size": 8 + 30 * (i.mass / mmax) ** 0.5,
                                   "brush": pg.mkBrush((PALETTE.cyan if i.include else PALETTE.text_muted) + "A0")}
                                  for i in its])
        for t in self.side_labels:
            self.p_side.removeItem(t)
        self.side_labels = []
        levels = ((0.5, 1.5), (0.5, -0.5), (0.5, 2.7), (0.5, -1.7))      # staggered: items often share an arm
        for k, i in enumerate(sorted(its, key=lambda it: it.arm)):
            t = pg.TextItem(i.name, color=PALETTE.text_muted, anchor=levels[k % len(levels)])
            t.setPos(i.arm, 0.0)
            self.p_side.addItem(t)
            self.side_labels.append(t)
        self.l_cg.setPos(ticked.x_cg)
        self.mac_bar.setData([ac.lemac, ac.lemac + ac.mac], [-0.6, -0.6])
        self.p_side.setYRange(-1.2, 1.2)
        lines = [f"{'#':>2} {'loading':34s} {'mass':>8} {'CG':>7} {'margin':>7}"]
        for k, c in enumerate(allc):
            mark = "★" if c is ticked else str(k + 1)
            lines.append(f"{mark:>2} {c.name[:34]:34s} {c.mass:8.1f} {c.cg_mac:6.1f}% {c.static_margin:6.1f}%"
                         + ("" if c.inside else "  ✗ " + "; ".join(c.notes)))
        frac = wb.max_fuel_for_mtow(ac, {i.name for i in ac.items if i.include})
        if frac < 1.0:
            lines.append(f"with everything ticked aboard, at most {frac * 100:.0f} % fuel keeps you at the MTOW")
        lines.append("static margin = neutral point − CG; keep it above ~5 % MAC")
        self.info.setText("\n".join(lines))

    def _export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Loading sheet", str(get_paths().exports / "loading_sheet.csv"),
                                              "CSV (*.csv)")
        if not path:
            return
        ac = self.aircraft()
        ticked = wb.load(ac, "As ticked", None, self.fuel.value() / 100.0)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["item", "kind", "aboard", "mass kg", "arm m", "moment kg·m"])
            for i in ac.items:
                m = i.mass * (self.fuel.value() / 100.0 if i.kind == "Fuel" else 1.0)
                w.writerow([i.name, i.kind, "yes" if i.include else "no", f"{m:.2f}", f"{i.arm:.4f}",
                            f"{m * i.arm:.2f}" if i.include else ""])
            w.writerow([])
            w.writerow(["total", "", "", f"{ticked.mass:.2f}", f"{ticked.x_cg:.4f}", f"{ticked.mass * ticked.x_cg:.2f}"])
            w.writerow(["CG % MAC", f"{ticked.cg_mac:.2f}", "within limits", "yes" if ticked.inside else "NO"])


__all__ = ["WeightBalanceDialog"]
