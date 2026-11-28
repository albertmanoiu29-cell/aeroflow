"""Propeller-wing interaction: the slipstream's effect on the spanwise lift and on the wing's lift and drag (see
:mod:`core.slipstream`)."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QTabWidget, QVBoxLayout, QWidget,
)

from config.settings import APP_NAME, isa_atmosphere
from config.theme import PALETTE, mono_font
from core import slipstream as ss
from ui.wing_dialog import _plot, _spin
from visualization.telemetry_charts import _card


def _form(rows) -> QWidget:
    f = QFormLayout()
    for t, w in rows:
        f.addRow(t, w)
    w = QWidget()
    w.setLayout(f)
    return w


class SlipstreamDialog(QDialog):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Propeller-wing interaction (slipstream) — {APP_NAME}")
        self.resize(1260, 800)
        self.speed = _spin(5.0, 200.0, 55.0, 1, "m/s", 5.0, "Flight speed")
        self.alt = _spin(0.0, 10000.0, 0.0, 0, "m", 250.0)
        self.span = _spin(1.0, 60.0, 11.0, 2, "m", 0.5)
        self.root = _spin(0.1, 10.0, 1.8, 2, "m", 0.1, "Root chord")
        self.taper = _spin(0.1, 1.0, 0.6, 2, "", 0.05)
        self.alpha = _spin(-5.0, 15.0, 4.0, 1, "°", 0.5, "Angle of attack at the root")
        self.washout = _spin(-5.0, 8.0, 2.0, 1, "°", 0.5, "Tip twisted nose-down")
        self.a0 = _spin(-6.0, 2.0, -2.0, 1, "°", 0.25, "Section zero-lift angle")
        self.n_props = QComboBox()
        self.n_props.addItems(["1 per side (twin)", "2 per side (four engines)"])
        self.y1 = _spin(0.2, 30.0, 2.0, 2, "m", 0.1, "Hub of the inner (or only) propeller, from the centre line")
        self.y2 = _spin(0.2, 30.0, 4.2, 2, "m", 0.1, "Hub of the outer propeller")
        self.dia = _spin(0.2, 8.0, 1.9, 2, "m", 0.1, "Propeller diameter")
        self.thrust = _spin(0.0, 200000.0, 2500.0, 0, "N", 250.0, "Thrust of each propeller")
        self.power = _spin(0.0, 5000.0, 150.0, 0, "kW", 10.0, "Shaft power of each propeller (sets the swirl)")
        self.rpm = _spin(100.0, 10000.0, 2400.0, 0, "rpm", 100.0)
        self.x_ahead = _spin(0.1, 10.0, 1.0, 2, "m", 0.1, "Distance from the propeller disk to the wing's quarter chord")
        self.inboard_up = QCheckBox("Inboard blades go up")
        self.inboard_up.setChecked(True)
        self.inboard_up.setToolTip("Rotation sense: blades rising on the inboard side put swirl upwash on the inner "
                                   "wing (usually the better choice, and best for wingtip propellers)")
        tabs = QTabWidget()
        tabs.addTab(_form((("Airspeed", self.speed), ("Altitude", self.alt), ("Span", self.span), ("Root chord",
                           self.root), ("Taper ratio", self.taper), ("Angle of attack", self.alpha), ("Washout",
                           self.washout), ("Zero-lift angle", self.a0))), "Wing")
        tabs.addTab(_form((("Layout", self.n_props), ("Inner hub", self.y1), ("Outer hub", self.y2), ("Diameter",
                           self.dia), ("Thrust", self.thrust), ("Power", self.power), ("Speed", self.rpm),
                           ("Ahead of the wing", self.x_ahead), ("", self.inboard_up))), "Propellers")
        self.info = QLabel("")
        self.info.setFont(mono_font(10))
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        note = QLabel("Actuator-disk slipstream (speed-up, contraction, swirl) on a Weissinger vortex-lattice wing that "
                      "sees the local speed and angle. Lift and drag are on the free-stream dynamic pressure.")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        left = QVBoxLayout()
        left.addWidget(tabs)
        left.addWidget(self.info, 1)
        left.addWidget(note)
        lw = QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(400)
        self.p_plan = _plot("y (m)", "x (m)")
        self.p_plan.setAspectLocked(True)
        self.p_plan.getPlotItem().invertY(True)
        self.c_plan = self.p_plan.plot(pen=pg.mkPen(PALETTE.text, width=1.5))
        self.c_disks = self.p_plan.plot(pen=pg.mkPen(PALETTE.cyan, width=2), connect="finite")
        self.c_slip = self.p_plan.plot(pen=pg.mkPen(PALETTE.cyan + "60", width=1, style=Qt.PenStyle.DashLine),
                                       connect="finite")
        self.p_load = _plot("y (m)", "lift per span (N/m)", legend=True)
        self.c_l0 = self.p_load.plot(name="clean wing", pen=pg.mkPen(PALETTE.text_muted, width=1.5,
                                                                     style=Qt.PenStyle.DashLine))
        self.c_l1 = self.p_load.plot(name="with propellers", pen=pg.mkPen(PALETTE.cyan, width=2.2))
        self.p_flow = _plot("y (m)", "", legend=True)
        self.c_v = self.p_flow.plot(name="speed ratio V/V∞ - 1 (× 10)", pen=pg.mkPen(PALETTE.warning, width=2))
        self.c_da = self.p_flow.plot(name="swirl Δα (°)", pen=pg.mkPen(PALETTE.success, width=2))
        self.c_ai = self.p_flow.plot(name="induced angle (°)", pen=pg.mkPen(PALETTE.indigo, width=1.5))
        self.p_cl = _plot("y (m)", "local section Cl", legend=True)
        self.c_c0 = self.p_cl.plot(name="clean", pen=pg.mkPen(PALETTE.text_muted, width=1.5, style=Qt.PenStyle.DashLine))
        self.c_c1 = self.p_cl.plot(name="powered", pen=pg.mkPen(PALETTE.cyan, width=2))
        grid = QGridLayout()
        grid.addWidget(_card("Planform and slipstreams", self.p_plan), 0, 0)
        grid.addWidget(_card("Spanwise lift", self.p_load), 0, 1)
        grid.addWidget(_card("Flow at the wing", self.p_flow), 1, 0)
        grid.addWidget(_card("Section lift coefficient (on the local q)", self.p_cl), 1, 1)
        root = QHBoxLayout(self)
        root.addWidget(lw)
        root.addLayout(grid, 1)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self.recompute)
        for sp in self.findChildren(type(self.speed)):
            sp.valueChanged.connect(lambda _v: self._timer.start())
        self.n_props.currentIndexChanged.connect(lambda _i: self._timer.start())
        self.inboard_up.toggled.connect(lambda _v: self._timer.start())
        self.recompute()

    def recompute(self) -> None:
        rho = isa_atmosphere(self.alt.value()).density
        w = ss.WingSpec(self.span.value(), self.root.value(), self.taper.value(), self.alpha.value(),
                        self.washout.value(), alpha0=self.a0.value())
        ys = [self.y1.value()] + ([self.y2.value()] if self.n_props.currentIndex() == 1 else [])
        self.y2.setEnabled(self.n_props.currentIndex() == 1)
        props = [ss.Propeller(y, self.dia.value(), self.thrust.value(), self.power.value() * 1e3, self.rpm.value(),
                              self.x_ahead.value(), self.inboard_up.isChecked()) for y in ys]
        V = self.speed.value()
        it = ss.interaction(w, V, rho, props)
        half = 0.5 * w.span
        c_r, c_t = w.root_chord, w.root_chord * w.taper
        self.c_plan.setData([0, half, half, 0, -half, -half, 0],
                            [-0.25 * c_r, -0.25 * c_t, 0.75 * c_t, 0.75 * c_r, 0.75 * c_t, -0.25 * c_t, -0.25 * c_r])
        dx, dyy, sx, sy = [], [], [], []
        for p, s in zip(props, it.slip):
            for side in (1, -1):
                hub = side * p.y
                dx += [hub - p.radius, hub + p.radius, np.nan]
                dyy += [-p.x_ahead, -p.x_ahead, np.nan]
                for e in (-1, 1):
                    sx += [hub + e * p.radius, hub + e * s.radius_wing, hub + e * s.radius_wing * 0.97, np.nan]
                    sy += [-p.x_ahead, 0.0, 2.0 * c_r, np.nan]
        self.c_disks.setData(dx, dyy)
        self.c_slip.setData(sx, sy)
        c, pw = it.clean, it.powered
        self.c_l0.setData(c.y, c.lift_per_span)
        self.c_l1.setData(pw.y, pw.lift_per_span)
        self.c_v.setData(pw.y, (pw.velocity / V - 1.0) * 10.0)
        self.c_da.setData(pw.y, pw.d_alpha)
        self.c_ai.setData(pw.y, pw.alpha_induced)
        self.c_c0.setData(c.y, c.cl_local)
        self.c_c1.setData(pw.y, pw.cl_local)
        s = it.slip[0]
        cd_c, cd_p = c.CDi + c.CD0, pw.CDi + pw.CD0
        q = 0.5 * rho * V * V
        area = float(np.sum(w.chord(c.y) * c.dy))
        lines = [
            f"each propeller: T/(ρV²A) {s.thrust_coefficient:.3f}, ideal efficiency {s.efficiency * 100:.0f} %",
            f"  slipstream at the wing: +{s.v_wing:.1f} m/s ({s.v_wing / V * 100:.0f} %), radius {s.radius_wing:.2f} m,"
            f" swirl {math.degrees(s.swirl_rate * 0.7 * s.radius_wing / (V + s.v_wing)):.1f}° at 70 % radius",
            f"lift:  CL {c.CL:.4f} → {pw.CL:.4f} ({(pw.CL / max(c.CL, 1e-9) - 1) * 100:+.1f} %), "
            f"+{(pw.lift - c.lift) / 9.80665:.0f} kgf",
            f"induced drag:  CDi {c.CDi:.5f} → {pw.CDi:.5f} (CDi/CL² {c.CDi / max(c.CL ** 2, 1e-9):.4f} → "
            f"{pw.CDi / max(pw.CL ** 2, 1e-9):.4f})",
            f"profile drag:  CD0 {c.CD0:.5f} → {pw.CD0:.5f} (more dynamic pressure in the slipstream)",
            f"wing drag {cd_c * q * area:.0f} N → {cd_p * q * area:.0f} N; L/D {c.CL / cd_c:.1f} → {pw.CL / cd_p:.1f}",
            f"{len(props) * 2} propellers, rotation {'inboard' if self.inboard_up.isChecked() else 'outboard'} up",
        ]
        self.info.setText("\n".join(lines))


__all__ = ["SlipstreamDialog"]
