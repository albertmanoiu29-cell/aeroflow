"""Pipe system: a line of pipes and fittings from a suction tank to a delivery tank with a pump you can switch on
and off; pump and system curves, the operating point, NPSH, and an animated schematic of the flow."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFormLayout, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QScrollArea,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from config.settings import APP_NAME
from config.theme import PALETTE, mono_font
from core import fluids
from core import pipes as P
from ui.cfd_panel import button
from ui.unit_spin import make_spin
from visualization.telemetry_charts import _card, _style_plot

PART_TYPES = ("Pipe",) + tuple(P.FITTINGS)
DEFAULT_PARTS = [("Pipe entry (sharp)", 0, 0.1, 0.045, 0.5), ("Pipe", 5, 0.1, 0.045, 0), ("Bend 90° (long radius)", 0, 0.1, 0.045, 0.3),
                 ("Pipe", 60, 0.1, 0.045, 0), ("Gate valve (open)", 0, 0.1, 0.045, 0.17), ("Bend 90° (long radius)", 0, 0.1, 0.045, 0.3),
                 ("Pipe", 40, 0.1, 0.045, 0), ("Exit into tank", 0, 0.1, 0.045, 1.0)]
SUCTION_PARTS = 2                       # the pump sits after the first two rows (entry and suction pipe)


class FlowSchematic(QWidget):
    """Tank → pipes → pump → pipes → tank, with tracer dots moving at the computed speed."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(170)
        self.speed = 0.0                # m/s
        self.pump_on = False
        self.phase = 0.0
        self.angle = 0.0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)

    def set_state(self, speed: float, pump_on: bool) -> None:
        self.speed, self.pump_on = speed, pump_on

    def _tick(self) -> None:
        self.phase = (self.phase + 0.033 * self.speed * 0.15) % 1.0
        if self.pump_on:
            self.angle = (self.angle + 0.033 * 360.0 * 2.0) % 360.0
        self.update()

    def paintEvent(self, _ev) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        water = QColor(PALETTE.cyan)
        p.setPen(QPen(QColor(PALETTE.text_muted), 2))
        # tanks
        lt = QRectF(10, h * 0.35, w * 0.12, h * 0.55)
        rt = QRectF(w * 0.86, h * 0.12, w * 0.12, h * 0.78)
        for r, lvl in ((lt, 0.6), (rt, 0.75)):
            p.drawRect(r)
            p.fillRect(QRectF(r.left() + 1, r.bottom() - r.height() * lvl, r.width() - 2, r.height() * lvl - 1),
                       QColor(water.red(), water.green(), water.blue(), 70))
        # pipe path: from the left tank's base, along the floor, up to the right tank
        y = h * 0.8
        pts = [QPointF(lt.right(), y), QPointF(w * 0.3, y), QPointF(w * 0.78, y), QPointF(w * 0.78, h * 0.3),
               QPointF(rt.left(), h * 0.3)]
        p.setPen(QPen(QColor(PALETTE.text_muted), 9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
        for a, b in zip(pts, pts[1:]):
            p.drawLine(a, b)
        p.setPen(QPen(QColor(water.red(), water.green(), water.blue(), 120), 5))
        for a, b in zip(pts, pts[1:]):
            p.drawLine(a, b)
        # tracer dots along the path
        seg = [math.hypot(b.x() - a.x(), b.y() - a.y()) for a, b in zip(pts, pts[1:])]
        total = sum(seg)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(QColor("#FFFFFF")))
        if self.speed > 1e-4:
            for k in range(18):
                d = ((k / 18.0) + self.phase) % 1.0 * total
                for (a, b), s in zip(zip(pts, pts[1:]), seg):
                    if d <= s:
                        t = d / s
                        p.drawEllipse(QPointF(a.x() + t * (b.x() - a.x()), a.y() + t * (b.y() - a.y())), 3, 3)
                        break
                    d -= s
        # pump
        c = QPointF(w * 0.3, y)
        p.setBrush(QBrush(QColor(PALETTE.success if self.pump_on else PALETTE.surface_alt)))
        p.setPen(QPen(QColor(PALETTE.text), 2))
        p.drawEllipse(c, 20, 20)
        p.save()
        p.translate(c)
        p.rotate(self.angle)
        for _k in range(4):
            p.rotate(90)
            p.drawLine(QPointF(0, 0), QPointF(14, 0))
        p.restore()
        p.setPen(QColor(PALETTE.text))
        p.drawText(QRectF(c.x() - 40, c.y() + 22, 80, 18), Qt.AlignmentFlag.AlignCenter,
                   "PUMP ON" if self.pump_on else "PUMP OFF")
        p.drawText(QRectF(w * 0.4, 6, w * 0.4, 18), Qt.AlignmentFlag.AlignCenter, f"{self.speed:.2f} m/s")


class PipeSystemDialog(QDialog):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Pipe system and pump — {APP_NAME}")
        self.resize(1300, 820)
        self.fluid = QComboBox()
        self.fluid.addItems([n for n in fluids.all_fluids() if n != fluids.AIR] + [fluids.AIR])
        self.temp = make_spin(-200, 400, 20, 1, "°C", 1)
        self.lift = make_spin(-500, 2000, 10, 1, "m", 1, "Delivery level minus suction level (+ pressure difference / ρg)")
        self.p_in = make_spin(0, 100, 101.325, 2, "kPa", 1, "Absolute pressure on the suction tank's surface")
        self.h0 = make_spin(0.1, 3000, 30, 1, "m", 1, "Head at zero flow, nominal speed")
        self.qbest = make_spin(0.01, 10000, 25, 2, "L/s", 1, "Best-efficiency flow")
        self.hbest = make_spin(0.1, 3000, 22, 1, "m", 1, "Head at the best-efficiency flow")
        self.eff = make_spin(5, 95, 75, 0, "%", 1)
        self.npshr = make_spin(0, 50, 3, 1, "m", 0.5)
        self.speed = make_spin(10, 150, 100, 0, "%", 5, "Speed relative to nominal (affinity laws)")
        self.pump_on = QCheckBox("Pump running")
        self.pump_on.setChecked(True)
        self.check = QCheckBox("Non-return valve")
        self.check.setChecked(True)
        form = QFormLayout()
        for label, w in (("Fluid", self.fluid), ("Temperature", self.temp), ("Static lift", self.lift),
                         ("Suction surface pressure", self.p_in), ("Pump shut-off head", self.h0),
                         ("Pump best flow", self.qbest), ("Pump head at best flow", self.hbest), ("Pump efficiency", self.eff),
                         ("NPSH required", self.npshr), ("Pump speed", self.speed)):
            form.addRow(label, w)
        form.addRow(self.pump_on)
        form.addRow(self.check)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Part", "Length (m)", "Diameter (m)", "Roughness (mm)", "K"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for row in DEFAULT_PARTS:
            self._add_row(*row)
        self.table.itemChanged.connect(lambda _i: self.recompute())
        b_add = button("+ Pipe", "ghost", "", "Add a straight pipe")
        b_fit = button("+ Fitting", "ghost", "", "Add a bend, valve, filter …")
        b_del = button("Remove", "ghost", "", "Remove the selected row")
        b_add.clicked.connect(lambda: (self._add_row("Pipe", 10, 0.1, 0.045, 0), self.recompute()))
        b_fit.clicked.connect(lambda: (self._add_row("Bend 90° (long radius)", 0, 0.1, 0.045, 0.3), self.recompute()))
        b_del.clicked.connect(self._remove)
        self.b_start = button("Switch on (start-up)", "primary", "", "Simulate the pump starting and the flow building up")
        self.b_stop = button("Switch off (run-down)", "ghost", "", "Simulate the pump stopping")
        self.b_start.clicked.connect(lambda: self._transient(True))
        self.b_stop.clicked.connect(lambda: self._transient(False))
        rows = QHBoxLayout()
        for b in (b_add, b_fit, b_del):
            rows.addWidget(b)
        self.result = QLabel("")
        self.result.setFont(mono_font(11))
        self.result.setWordWrap(True)
        left = QVBoxLayout()
        left.addLayout(form)
        left.addWidget(QLabel("Parts from the suction tank (the pump follows the first two rows):"))
        left.addWidget(self.table, 1)
        left.addLayout(rows)
        tb = QHBoxLayout()
        tb.addWidget(self.b_start)
        tb.addWidget(self.b_stop)
        left.addLayout(tb)
        left.addWidget(self.result)
        lw = QWidget()
        lw.setLayout(left)
        scroll = QScrollArea()
        scroll.setWidget(lw)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(470)
        scroll.setMaximumWidth(560)
        self.p_curves = pg.PlotWidget()
        _style_plot(self.p_curves, "flow (L/s)", "head (m)")
        self.p_curves.addLegend(offset=(-8, 8), labelTextColor=PALETTE.text_muted)
        self.c_pump = self.p_curves.plot(name="pump", pen=pg.mkPen(PALETTE.cyan, width=2))
        self.c_sys = self.p_curves.plot(name="system", pen=pg.mkPen(PALETTE.warning, width=2))
        self.c_op = self.p_curves.plot(name="operating point", pen=None, symbol="o", symbolSize=10,
                                       symbolBrush=PALETTE.success)
        self.p_t = pg.PlotWidget()
        _style_plot(self.p_t, "time (s)", "flow (L/s)")
        self.c_t = self.p_t.plot(pen=pg.mkPen(PALETTE.cyan, width=2))
        self.c_cursor = pg.InfiniteLine(angle=90, pen=pg.mkPen(PALETTE.text_muted, style=Qt.PenStyle.DashLine))
        self.p_t.addItem(self.c_cursor, ignoreBounds=True)
        self.schematic = FlowSchematic()
        grid = QGridLayout()
        grid.addWidget(_card("The system (dots move at the pipe speed)", self.schematic), 0, 0, 1, 2)
        grid.addWidget(_card("Pump and system curves", self.p_curves), 1, 0)
        grid.addWidget(_card("Switching the pump on / off", self.p_t), 1, 1)
        grid.setRowStretch(1, 2)
        charts = QWidget()
        charts.setLayout(grid)
        root = QHBoxLayout(self)
        root.addWidget(scroll)
        root.addWidget(charts, 1)
        for w in (self.temp, self.lift, self.p_in, self.h0, self.qbest, self.hbest, self.eff, self.npshr, self.speed):
            w.valueChanged.connect(lambda _v: self.recompute())
        for w in (self.pump_on, self.check):
            w.toggled.connect(lambda _v: self.recompute())
        self.fluid.currentIndexChanged.connect(lambda _i: self.recompute())
        self._play = QTimer(self)
        self._play.timeout.connect(self._play_step)
        self._trace: Optional[dict] = None
        self.recompute()

    # -- the parts table ----------------------------------------------------------------------------------
    def _add_row(self, kind: str, length: float, dia: float, rough_mm: float, k: float) -> None:
        self.table.blockSignals(True)
        r = self.table.rowCount()
        self.table.insertRow(r)
        combo = QComboBox()
        combo.addItems(PART_TYPES)
        combo.setCurrentText(kind)
        combo.currentTextChanged.connect(lambda t, c=combo: self._kind_changed(c, t))
        self.table.setCellWidget(r, 0, combo)
        for c, val in enumerate((length, dia, rough_mm, k), start=1):
            self.table.setItem(r, c, QTableWidgetItem(f"{val:g}"))
        self.table.blockSignals(False)

    def _kind_changed(self, combo: QComboBox, kind: str) -> None:
        row = next((r for r in range(self.table.rowCount()) if self.table.cellWidget(r, 0) is combo), -1)
        if kind != "Pipe" and row >= 0:
            self.table.item(row, 4).setText(f"{P.FITTINGS[kind]:g}")
            self.table.item(row, 1).setText("0")
        self.recompute()

    def _remove(self) -> None:
        r = self.table.currentRow()
        if r >= 0:
            self.table.removeRow(r)
            self.recompute()

    def _parts(self) -> list[P.Pipe]:
        out = []
        for r in range(self.table.rowCount()):
            try:
                vals = [float(self.table.item(r, c).text()) for c in range(1, 5)]
            except (AttributeError, ValueError):
                continue
            length, dia, rough, k = vals
            out.append(P.Pipe(max(length, 0.0), max(dia, 1e-4), max(rough, 0.0) * 1e-3, max(k, 0.0)))
        return out

    # -- model --------------------------------------------------------------------------------------------
    def system(self) -> tuple[P.SeriesSystem, float, float, float]:
        name = self.fluid.currentText()
        f = fluids.get(name) or fluids.Fluid("Air", fluids.GAS)
        rho, mu, _a, pv = f.properties(self.temp.value() + 273.15, self.p_in.value() * 1e3)
        q_best = self.qbest.value() / 1e3
        h0, hb = self.h0.value(), min(self.hbest.value(), self.h0.value() * 0.999)
        pipes = self._parts()
        pump = P.Pump(h0, (h0 - hb) / max(q_best ** 2, 1e-12), q_best, self.eff.value() / 100.0, self.npshr.value(),
                      self.speed.value() / 100.0, self.pump_on.isChecked(), self.check.isChecked(),
                      pipes[0].diameter if pipes else 0.1)
        s = P.SeriesSystem(pipes, pump, self.lift.value(), self.p_in.value() * 1e3 / (rho * P.G), SUCTION_PARTS)
        return s, rho, mu, pv

    def recompute(self) -> None:
        try:
            s, rho, mu, pv = self.system()
            op = P.operating_point(s, rho, mu, pv)
        except Exception as exc:  # noqa: BLE001 - bad table entries: say so, keep the window
            self.result.setText(f"⚠ {exc}")
            return
        pump = s.pump
        q_max = max(math.sqrt(pump.shutoff_head * pump.speed ** 2 / pump.k), op.flow * 1.3, 1e-4)
        qs = np.linspace(0.0, q_max, 80)
        self.c_pump.setData(qs * 1e3, [pump.head(q) if pump.on else 0.0 for q in qs])
        self.c_sys.setData(qs * 1e3, [s.system_head(q, rho, mu) for q in qs])
        self.c_op.setData([op.flow * 1e3], [s.system_head(op.flow, rho, mu)])
        margin = op.npsh_available - op.npsh_required
        text = (f"Flow        {op.flow * 1e3:9.2f} L/s ({op.flow * 3600:.1f} m³/h)\nSpeed       {op.velocity:9.2f} m/s "
                f"({op.regime}, Re {op.reynolds:.3g})\nPump head   {op.head:9.2f} m\n"
                f"Pressure drop {op.pressure_drop / 1e3:7.1f} kPa in pipes and fittings\n"
                f"Efficiency  {op.efficiency * 100:9.1f} %\nShaft power {op.power / 1e3:9.2f} kW\n"
                f"NPSH        {op.npsh_available:9.2f} m available / {op.npsh_required:.2f} m required")
        if pump.on and margin < 0.5:
            text += "\n⚠ NPSH margin below 0.5 m: the pump will cavitate (raise the suction level or shorten the suction pipe)"
        if pump.on and op.flow <= 0:
            text += "\n⚠ the pump cannot reach the delivery level: raise its speed or choose a bigger pump"
        if not pump.on:
            text += "\nPump off" + (": the non-return valve is closed" if pump.check_valve else ": the fluid runs back through it")
        self.result.setText(text)
        if self._trace is None:
            self.schematic.set_state(abs(op.velocity), pump.on)

    # -- start-up / run-down -------------------------------------------------------------------------------
    def _transient(self, on: bool) -> None:
        s, rho, mu, _pv = self.system()
        s.pump.on = True
        if on:
            tr = P.startup(s, rho, mu, ramp_s=2.0, t_end=15.0)
        else:
            tr = P.startup(s, rho, mu, ramp_s=3.0, t_end=25.0, switch_off_at=10.0)
            keep = tr["t"] >= 10.0
            tr = {k: v[keep] for k, v in tr.items()}
            tr["t"] = tr["t"] - 10.0
        self.c_t.setData(tr["t"], tr["flow"] * 1e3)
        self._trace = {**tr, "i": 0, "area": (s.pipes[0].area if s.pipes else 0.0079)}
        self.pump_on.blockSignals(True)
        self.pump_on.setChecked(on)
        self.pump_on.blockSignals(False)
        self._play.start(33)

    def _play_step(self) -> None:
        tr = self._trace
        if tr is None:
            return
        i = tr["i"]
        if i >= len(tr["t"]):
            self._play.stop()
            self._trace = None
            self.recompute()
            return
        self.c_cursor.setPos(tr["t"][i])
        self.schematic.set_state(tr["flow"][i] / tr["area"], tr["speed"][i] > 0.05)
        tr["i"] = i + max(1, int(len(tr["t"]) / (tr["t"][-1] * 30.0)))       # real time at 30 frames/s

    def closeEvent(self, event) -> None:  # noqa: N802
        self._play.stop()
        self.schematic.timer.stop()
        super().closeEvent(event)
