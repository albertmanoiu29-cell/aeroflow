"""Trajectory optimisation for the mission planner: the best pitch programme (launch angle and gravity-turn start)
with the Δv losses split into gravity, drag and steering, and the landing burn of a returning first stage (see
:func:`core.mission.optimise_ascent` and :mod:`core.landing`)."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (
    QDialog, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QProgressBar, QPushButton, QSpinBox, QTabWidget,
    QVBoxLayout, QWidget,
)

from config.settings import APP_NAME
from config.theme import PALETTE, mono_font
from core import landing as la
from core import mission as ms
from ui.wing_dialog import _plot, _spin
from visualization.telemetry_charts import _card


class _Job(QThread):
    progress = Signal(int, float, float, float)
    done = Signal(object)

    def __init__(self, fn, parent=None) -> None:
        super().__init__(parent)
        self._fn = fn
        self.cancel = False

    def run(self) -> None:
        try:
            out = self._fn(lambda n, a, s, sc: self.progress.emit(n, a, s, sc), lambda: self.cancel)
        except Exception as exc:  # noqa: BLE001
            out = exc
        self.done.emit(out)


def _info() -> QLabel:
    lbl = QLabel("")
    lbl.setFont(mono_font(10))
    lbl.setWordWrap(True)
    lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lbl


class AscentDialog(QDialog):
    def __init__(self, stages: Callable[[], list], payload: Callable[[], float], diameter: Callable[[], float],
                 use_programme: Optional[Callable[[float, float], None]] = None,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Trajectory optimisation (pitch programme, landing burn) — {APP_NAME}")
        self.resize(1240, 800)
        self._stages, self._payload, self._diameter, self._use = stages, payload, diameter, use_programme
        self._job: Optional[_Job] = None
        self.result: Optional[ms.AscentResult] = None
        tabs = QTabWidget()
        tabs.addTab(self._build_ascent(), "Pitch programme")
        tabs.addTab(self._build_landing(), "Landing burn")
        root = QVBoxLayout(self)
        root.addWidget(tabs)

    # -- ascent -----------------------------------------------------------------------------------------------
    def _build_ascent(self) -> QWidget:
        self.a0 = _spin(80.0, 89.95, 89.0, 2, "°", 0.1, "Start: launch attitude held until the gravity turn")
        self.v0 = _spin(20.0, 400.0, 120.0, 0, "m/s", 10.0, "Start: speed at which the gravity turn begins")
        self.evals = QSpinBox()
        self.evals.setRange(10, 300)
        self.evals.setValue(40)
        self.evals.setToolTip("Number of simulated ascents (about 0.3-1 s each)")
        self.b_run = QPushButton("Optimise the ascent")
        self.b_run.setProperty("role", "primary")
        self.b_run.clicked.connect(self._run)
        self.bar = QProgressBar()
        self.b_use = QPushButton("Use this programme in the planner")
        self.b_use.setEnabled(False)
        self.b_use.clicked.connect(self._apply)
        self.a_info = _info()
        form = QFormLayout()
        form.addRow("Start launch angle", self.a0)
        form.addRow("Start turn speed", self.v0)
        form.addRow("Ascents to fly", self.evals)
        note = QLabel("The first stage holds its launch attitude, then flies a gravity turn (thrust along the "
                      "velocity); the upper stage builds horizontal speed. The search maximises the burnout speed above "
                      "circular speed (more margin = more payload), penalising a burnout below 120 km. Non-rotating "
                      "Earth: a due-east launch gains another 0.3-0.46 km/s.")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        left = QVBoxLayout()
        left.addLayout(form)
        left.addWidget(self.b_run)
        left.addWidget(self.bar)
        left.addWidget(self.a_info, 1)
        left.addWidget(self.b_use)
        left.addWidget(note)
        lw = QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(400)
        self.p_traj = _plot("downrange (km)", "altitude (km)", legend=True)
        self.c_t0 = self.p_traj.plot(name="start", pen=pg.mkPen(PALETTE.text_muted, width=1.5,
                                                                style=Qt.PenStyle.DashLine))
        self.c_t1 = self.p_traj.plot(name="optimised", pen=pg.mkPen(PALETTE.cyan, width=2.2))
        self.p_loss = _plot("", "loss (m/s)", legend=True)
        self.p_loss.getPlotItem().getAxis("bottom").setTicks([[(0, "gravity"), (1, "drag"), (2, "steering")]])
        self.b_l0 = pg.BarGraphItem(x=[], height=[], width=0.35, brush=pg.mkBrush(PALETTE.text_muted), name="start")
        self.b_l1 = pg.BarGraphItem(x=[], height=[], width=0.35, brush=pg.mkBrush(PALETTE.cyan), name="optimised")
        self.p_loss.addItem(self.b_l0)
        self.p_loss.addItem(self.b_l1)
        self.p_hist = _plot("ascent flown", "speed above circular (m/s)")
        self.c_hist = self.p_hist.plot(pen=pg.mkPen(PALETTE.success, width=2))
        self.p_q = _plot("time (s)", "dynamic pressure (kPa)", legend=True)
        self.c_q0 = self.p_q.plot(name="start", pen=pg.mkPen(PALETTE.text_muted, width=1.5, style=Qt.PenStyle.DashLine))
        self.c_q1 = self.p_q.plot(name="optimised", pen=pg.mkPen(PALETTE.warning, width=2))
        g = QGridLayout()
        g.addWidget(_card("Trajectory", self.p_traj), 0, 0)
        g.addWidget(_card("Δv losses", self.p_loss), 0, 1)
        g.addWidget(_card("Search", self.p_hist), 1, 0)
        g.addWidget(_card("Dynamic pressure (max-q)", self.p_q), 1, 1)
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.addWidget(lw)
        lay.addLayout(g, 1)
        return w

    def _run(self) -> None:
        if self._job is not None:
            self._job.cancel = True
            return
        stages, pay, dia = self._stages(), self._payload(), self._diameter()
        if len(stages) < 1:
            self.a_info.setText("Add stages in the mission planner first.")
            return
        start, n = (self.a0.value(), self.v0.value()), self.evals.value()
        self.bar.setRange(0, n)
        self.bar.setValue(0)
        self._hist: list[float] = []
        self._job = _Job(lambda prog, cancel: ms.optimise_ascent(stages, pay, dia, start, n, prog, cancel), self)
        self._job.progress.connect(self._progress)
        self._job.done.connect(self._done)
        self.b_run.setText("Stop")
        self._job.start()

    def _progress(self, n: int, _a: float, _s: float, sc: float) -> None:
        self.bar.setValue(min(n, self.bar.maximum()))
        self._hist.append(max(sc, self._hist[-1]) if self._hist else sc)
        self.c_hist.setData(np.arange(1, len(self._hist) + 1), self._hist)

    def _done(self, out) -> None:
        self._job = None
        self.b_run.setText("Optimise the ascent")
        if isinstance(out, Exception):
            self.a_info.setText(f"The optimisation stopped: {out}")
            return
        self.result = r = out
        self.bar.setValue(self.bar.maximum())
        f1 = r.flight
        f0 = ms.fly(self._stages(), self._payload(), self._diameter(), r.start[0], r.start[1])
        for c, fl in ((self.c_t0, f0), (self.c_t1, f1)):
            c.setData(fl.downrange / 1e3, fl.altitude / 1e3)
        for c, fl in ((self.c_q0, f0), (self.c_q1, f1)):
            c.setData(fl.t, fl.q / 1e3)
        l0, l1 = r.start[3], r.losses
        keys = ("gravity", "drag", "steering")
        self.b_l0.setOpts(x=np.arange(3) - 0.2, height=[l0[k] for k in keys], width=0.35)
        self.b_l1.setOpts(x=np.arange(3) + 0.2, height=[l1[k] for k in keys], width=0.35)
        tot0, tot1 = sum(l0.values()), sum(l1.values())
        orbit = f"perigee {f1.orbit[0] / 1e3:,.0f} km, apogee {f1.orbit[1] / 1e3:,.0f} km" if f1.orbit else "no orbit"
        self.a_info.setText("\n".join([
            f"{'stopped' if r.cancelled else 'finished'} after {len(r.history)} ascents",
            f"start: launch {r.start[0]:.2f}°, turn at {r.start[1]:.0f} m/s → {r.start[2]:+,.0f} m/s vs circular",
            f"best:  launch {r.launch_angle:.2f}°, turn at {r.turn_speed:.0f} m/s → {r.score:+,.0f} m/s vs circular",
            f"losses {tot0:,.0f} → {tot1:,.0f} m/s (gravity {l1['gravity']:,.0f}, drag {l1['drag']:,.0f}, "
            f"steering {l1['steering']:,.0f})",
            f"max-q {f1.max_q / 1e3:.1f} kPa at {f1.max_q_altitude / 1e3:.1f} km; peak {f1.max_accel_g:.1f} g",
            f"burnout {f1.burnout_altitude / 1e3:,.0f} km at {f1.burnout_speed:,.0f} m/s: {orbit}",
            f1.message]))
        self.b_use.setEnabled(self._use is not None)

    def _apply(self) -> None:
        if self.result is not None and self._use is not None:
            self._use(self.result.launch_angle, self.result.turn_speed)

    # -- landing ----------------------------------------------------------------------------------------------
    def _build_landing(self) -> QWidget:
        st = self._stages()
        s1 = st[0] if st else None
        f_sl, _md, isp_sl = s1.engine.performance(101325.0) if s1 is not None else (845e3, 0.0, 282.0)
        self.l_dry = _spin(100.0, 1e6, (s1.dry if s1 else 25000.0), 0, "kg", 500.0, "Empty stage (with legs)")
        self.l_prop = _spin(0.0, 1e6, 0.04 * (s1.propellant if s1 else 400000.0), 0, "kg", 500.0,
                            "Propellant kept for the landing")
        self.l_thrust = _spin(100.0, 1e7, f_sl, 0, "N", 1e4, "Sea-level thrust of one engine")
        self.l_isp = _spin(50.0, 500.0, isp_sl, 1, "s", 5.0, "Sea-level Isp")
        self.l_n = QSpinBox()
        self.l_n.setRange(1, 9)
        self.l_n.setValue(1)
        self.l_n.setToolTip("Engines lit for the landing burn")
        self.l_thr = _spin(0.1, 1.0, 0.7, 2, "", 0.05, "Throttle during the burn")
        self.l_min = _spin(0.05, 1.0, 0.4, 2, "", 0.05, "Deepest throttle of one engine")
        self.l_cd = _spin(0.0, 3.0, 1.0, 2, "", 0.1, "Drag coefficient falling tail-first")
        self.l_dia = _spin(0.1, 15.0, self._diameter(), 2, "m", 0.1)
        self.l_h0 = _spin(100.0, 100000.0, 5000.0, 0, "m", 250.0, "Start of the descent")
        self.l_v0 = _spin(0.0, 3000.0, 0.0, 0, "m/s", 10.0, "Descent speed there (0: terminal speed)")
        form = QFormLayout()
        for t, w in (("Empty stage", self.l_dry), ("Landing propellant", self.l_prop), ("Thrust per engine",
                     self.l_thrust), ("Isp (sea level)", self.l_isp), ("Engines", self.l_n), ("Throttle", self.l_thr),
                     ("Minimum throttle", self.l_min), ("Drag coefficient", self.l_cd), ("Diameter", self.l_dia),
                     ("Start altitude", self.l_h0), ("Start speed", self.l_v0)):
            form.addRow(t, w)
        b = QPushButton("Work out the burn")
        b.setProperty("role", "primary")
        b.clicked.connect(self._landing)
        self.l_info = _info()
        left = QVBoxLayout()
        left.addLayout(form)
        left.addWidget(b)
        left.addWidget(self.l_info, 1)
        lw = QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(400)
        self.p_hv = _plot("descent speed (m/s)", "altitude (m)")
        self.c_hv = self.p_hv.plot(pen=pg.mkPen(PALETTE.cyan, width=2))
        self.m_ign = pg.ScatterPlotItem(size=12, symbol="star", brush=pg.mkBrush(PALETTE.warning),
                                        pen=pg.mkPen("#FFFFFF", width=1))
        self.p_hv.addItem(self.m_ign)
        self.p_g = _plot("time (s)", "deceleration (g)")
        self.c_g = self.p_g.plot(pen=pg.mkPen(PALETTE.warning, width=2))
        g = QVBoxLayout()
        g.addWidget(_card("Altitude against speed (★ ignition)", self.p_hv), 1)
        g.addWidget(_card("Deceleration (thrust + drag)", self.p_g), 1)
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.addWidget(lw)
        lay.addLayout(g, 1)
        return w

    def _landing(self) -> None:
        ld = la.Lander(self.l_dry.value(), self.l_prop.value(), self.l_thrust.value(), self.l_isp.value(),
                       self.l_n.value(), self.l_thr.value(), self.l_min.value(), self.l_cd.value(), self.l_dia.value())
        r = la.suicide_burn(ld, self.l_h0.value(), self.l_v0.value())
        self.c_hv.setData(r.speed, r.altitude)
        k = int(np.argmin(np.abs(r.altitude - r.ignition_altitude)))
        self.m_ign.setData([r.speed[k]], [r.altitude[k]])
        self.c_g.setData(r.t, r.accel_g)
        stopped = abs(r.touchdown_speed) < 0.5
        lines = [
            f"falling at {r.speed[0]:.0f} m/s from {self.l_h0.value():,.0f} m (terminal speed {r.terminal_speed:.0f} "
            "m/s)",
            f"light the engine{'s' if ld.engines > 1 else ''} at {r.ignition_altitude:,.0f} m; burn {r.burn_time:.1f} s",
            f"propellant {r.propellant_used:,.0f} kg of {ld.propellant:,.0f} kg; Δv {r.delta_v:,.0f} m/s "
            f"(gravity loss {r.gravity_loss:,.0f} m/s)",
            f"peak deceleration {r.peak_g:.1f} g",
            ("touchdown at 0 m/s" if stopped else
             f"cannot stop: {r.touchdown_speed:.0f} m/s at the ground - more thrust, throttle or propellant"),
            (f"hover thrust-to-weight at minimum throttle {r.hover_twr:.2f}: "
             + ("it can hover and correct the timing" if r.can_hover else
                "it cannot hover (> 1): the burn must end exactly at the ground (hoverslam)")),
        ]
        if not r.enough_propellant:
            lines.append("the landing propellant runs out before touchdown")
        self.l_info.setText("\n".join(lines))


__all__ = ["AscentDialog"]
