"""Control surfaces: flap effectiveness and hinge moments from the panel method, elevator stick forces, aileron roll
power and rudder authority (see :mod:`core.control_surface`). The elevator power can be sent to the flight-dynamics
tool."""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QDialog, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QTabWidget, QVBoxLayout, QWidget,
)

from config.settings import APP_NAME, isa_atmosphere
from config.theme import PALETTE, mono_font
from core import control_surface as cs
from core import panel as pm
from core.shapes2d import naca_outline
from ui.wing_dialog import _plot, _spin
from visualization.telemetry_charts import _card


def _form(rows) -> QWidget:
    f = QFormLayout()
    for t, w in rows:
        f.addRow(t, w)
    w = QWidget()
    w.setLayout(f)
    return w


class ControlSurfaceDialog(QDialog):
    def __init__(self, send_elevator: Optional[Callable[[float], None]] = None,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Control surfaces (hinge moments, roll and rudder power) — {APP_NAME}")
        self.resize(1260, 820)
        self._send = send_elevator
        # flight condition
        self.speed = _spin(5.0, 350.0, 60.0, 1, "m/s", 5.0, "True air speed")
        self.alt = _spin(0.0, 15000.0, 0.0, 0, "m", 250.0)
        # section
        self.code = QLineEdit("0012")
        self.code.setToolTip("NACA 4-digit section of the surface (tails: usually symmetric, 0009-0012)")
        self.ratio = _spin(0.05, 0.6, 0.3, 2, "", 0.05, "Control-surface chord / section chord")
        self.setback = _spin(0.0, 0.4, 0.0, 2, "c_f", 0.02, "Hinge behind the surface's leading edge, as a fraction "
                             "of its chord (aerodynamic balance; 0.2-0.3 typical)")
        self.hfac = _spin(0.3, 1.0, 0.8, 2, "", 0.05, "Boundary-layer factor on the theoretical hinge moments "
                          "(0.6-0.85 for real surfaces)")
        self.alpha = _spin(-15.0, 15.0, 0.0, 1, "°", 1.0, "Angle of attack of the surface")
        self.delta = _spin(-30.0, 30.0, 10.0, 1, "°", 1.0, "Deflection (positive: trailing edge down)")
        # elevator
        self.vh = _spin(0.1, 1.5, 0.6, 2, "", 0.05, "Horizontal tail volume V_H = S_h l_t / (S c̄)")
        self.ar_t = _spin(1.0, 10.0, 4.5, 1, "", 0.5, "Horizontal tail aspect ratio")
        self.s_e = _spin(0.01, 100.0, 0.9, 2, "m²", 0.1, "Elevator area (behind the hinge line)")
        self.c_e = _spin(0.02, 5.0, 0.25, 2, "m", 0.05, "Elevator mean chord")
        self.gear = _spin(0.1, 10.0, 1.2, 2, "rad/m", 0.1, "Stick gearing: elevator rotation per metre of stick travel")
        # ailerons
        self.span = _spin(0.5, 80.0, 10.0, 2, "m", 0.5)
        self.root = _spin(0.1, 20.0, 1.6, 2, "m", 0.1, "Wing root chord")
        self.taper = _spin(0.1, 1.0, 0.5, 2, "", 0.05)
        self.y_in = _spin(0.0, 0.95, 0.6, 2, "b/2", 0.05, "Aileron inboard end, fraction of the half span")
        self.y_out = _spin(0.05, 1.0, 0.95, 2, "b/2", 0.05, "Aileron outboard end")
        self.r_a = _spin(0.05, 0.5, 0.25, 2, "", 0.05, "Aileron chord / wing chord")
        # rudder
        self.vv = _spin(0.005, 0.2, 0.04, 3, "", 0.005, "Vertical tail volume V_V = S_v l_v / (S b)")
        self.ar_v = _spin(0.5, 4.0, 1.5, 1, "", 0.1, "Fin aspect ratio")
        self.r_r = _spin(0.1, 0.6, 0.35, 2, "", 0.05, "Rudder chord / fin chord")
        self.dr_max = _spin(5.0, 35.0, 25.0, 0, "°", 1.0, "Rudder travel")
        self.cnb = _spin(0.01, 0.5, 0.10, 3, "/rad", 0.01, "Directional stability Cn_β of the aircraft")
        self.thrust = _spin(0.0, 500000.0, 4000.0, 0, "N", 500.0, "Thrust of one engine (0: single-engine)")
        self.arm = _spin(0.0, 30.0, 2.2, 2, "m", 0.1, "Engine distance from the centre line")
        self.tabs = QTabWidget()
        self.tabs.addTab(_form((("Section (NACA)", self.code), ("Chord ratio", self.ratio), ("Hinge set-back",
                                self.setback), ("Hinge factor", self.hfac), ("Angle of attack", self.alpha),
                                ("Deflection", self.delta))), "Section")
        self.tabs.addTab(_form((("Tail volume V_H", self.vh), ("Tail aspect ratio", self.ar_t), ("Elevator area",
                                self.s_e), ("Elevator chord", self.c_e), ("Stick gearing", self.gear))), "Elevator")
        self.tabs.addTab(_form((("Wing span", self.span), ("Root chord", self.root), ("Taper ratio", self.taper),
                                ("Aileron from", self.y_in), ("Aileron to", self.y_out), ("Aileron chord", self.r_a))),
                         "Ailerons")
        self.tabs.addTab(_form((("Fin volume V_V", self.vv), ("Fin aspect ratio", self.ar_v), ("Rudder chord",
                                self.r_r), ("Rudder travel", self.dr_max), ("Cn_β", self.cnb), ("Engine thrust",
                                self.thrust), ("Engine arm", self.arm))), "Rudder")
        cond = _form((("Airspeed", self.speed), ("Altitude", self.alt)))
        self.info = QLabel("")
        self.info.setFont(mono_font(10))
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.b_send = QPushButton("Use this elevator power in Flight dynamics")
        self.b_send.setToolTip("Sets Cm_δe in the flight-dynamics tool (and turns off its own estimate)")
        self.b_send.clicked.connect(self._send_elevator)
        self.b_send.setEnabled(send_elevator is not None)
        note = QLabel("Section pressures from the panel method with the surface deflected; aircraft derivatives from "
                      "tail volumes and strip theory. Hinge moments scale with q: the stick force grows with the "
                      "square of the airspeed.")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        left = QVBoxLayout()
        left.addWidget(cond)
        left.addWidget(self.tabs)
        left.addWidget(self.info, 1)
        left.addWidget(self.b_send)
        left.addWidget(note)
        lw = QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(400)
        self.p_geo = _plot("x / c", "−Cp (suction up); the section below", legend=True)
        self.p_geo.getPlotItem().invertY(False)
        self.c_shape = self.p_geo.plot(name="section", pen=pg.mkPen(PALETTE.text, width=1.5))
        self.c_cp_main = self.p_geo.plot(name="-Cp, main", pen=pg.mkPen(PALETTE.indigo, width=1.5))
        self.c_cp_flap = self.p_geo.plot(name="-Cp, surface", pen=pg.mkPen(PALETTE.cyan, width=2.2))
        self.p_ch = _plot("deflection δ (°)", "hinge moment Ch", legend=True)
        self.c_ch = [self.p_ch.plot(name=f"α {a:+.0f}°", pen=pg.mkPen(col, width=2))
                     for a, col in ((-5, PALETTE.indigo), (0, PALETTE.cyan), (5, PALETTE.warning))]
        self.p_ch.addItem(pg.InfiniteLine(pos=0.0, angle=0, pen=pg.mkPen(PALETTE.border_strong, width=1)))
        self.p_roll = _plot("airspeed (m/s)", "steady roll rate (°/s)", legend=True)
        self.c_roll = [self.p_roll.plot(name=f"δa {d}°", pen=pg.mkPen(col, width=2))
                       for d, col in ((5, PALETTE.indigo), (10, PALETTE.cyan), (20, PALETTE.success))]
        self.p_force = _plot("airspeed (m/s)", "", legend=True)
        self.c_force = self.p_force.plot(name="stick force (N) at δ", pen=pg.mkPen(PALETTE.warning, width=2))
        self.c_rud = self.p_force.plot(name="sideslip held by full rudder (°)", pen=pg.mkPen(PALETTE.success, width=2))
        grid = QGridLayout()
        grid.addWidget(_card("Deflected section and pressures", self.p_geo), 0, 0)
        grid.addWidget(_card("Hinge moment (+ = trailing edge down)", self.p_ch), 0, 1)
        grid.addWidget(_card("Aileron roll rate", self.p_roll), 1, 0)
        grid.addWidget(_card("Elevator stick force and rudder authority", self.p_force), 1, 1)
        root = QHBoxLayout(self)
        root.addWidget(lw)
        root.addLayout(grid, 1)
        self._cache: dict = {}
        self.cm_de = math.nan
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self.recompute)
        for sp in self.findChildren(type(self.speed)):
            sp.valueChanged.connect(lambda _v: self._timer.start())
        self.code.editingFinished.connect(self._timer.start)
        self.recompute()

    # -- computing ------------------------------------------------------------------------------------
    def _nodes(self, code: str) -> np.ndarray:
        key = ("nodes", code)
        if key not in self._cache:
            self._cache[key] = pm.prepare(naca_outline(code, 200), 180)
        return self._cache[key]

    def _derivs(self, code: str, ratio: float, setback: float, hfac: float) -> cs.SectionDerivatives:
        key = ("d", code, round(ratio, 4), round(setback, 4), round(hfac, 4))
        if key not in self._cache:
            self._cache[key] = cs.section_derivatives(self._nodes(code), ratio, setback, hfac)
        return self._cache[key]

    def recompute(self) -> None:
        code = self.code.text().strip() or "0012"
        try:
            nodes = self._nodes(code)
        except Exception as exc:  # noqa: BLE001 - a malformed code
            self.info.setText(f"Not a NACA 4-digit code: {exc}")
            return
        ratio, sb, hf = self.ratio.value(), self.setback.value(), self.hfac.value()
        d = self._derivs(code, ratio, sb, hf)
        case = cs.flap_case(nodes, ratio, self.alpha.value(), self.delta.value(), sb)
        x, y = case.nodes[:, 0], case.nodes[:, 1]
        self.c_shape.setData(x, y * 4.0 - 1.2)          # drawn below the pressures, thickness exaggerated
        main = ~case.flap
        self.c_cp_main.setData(case.xc[main], -case.cp[main], connect="finite")
        fx = np.where(case.flap, case.xc, np.nan)
        self.c_cp_flap.setData(fx, -case.cp, connect="finite")
        deltas = np.linspace(-25.0, 25.0, 21)
        for curve, a in zip(self.c_ch, (-5.0, 0.0, 5.0)):
            curve.setData(deltas, [d.ch(a, dd) for dd in deltas])
        rho = isa_atmosphere(self.alt.value()).density
        v = np.linspace(max(5.0, self.speed.value() * 0.3), self.speed.value() * 1.6, 60)
        wing = cs.Planform(self.span.value(), self.root.value(), self.taper.value())
        tau_a = self._derivs("0012", self.r_a.value(), 0.0, hf).tau
        roll = cs.aileron_power(wing, self.y_in.value(), max(self.y_out.value(), self.y_in.value() + 0.05), tau_a)
        for curve, da in zip(self.c_roll, (5.0, 10.0, 20.0)):
            curve.setData(v, [roll.roll_rate(da * float(cs.viscous_eta(da)) / 0.85, vv, wing.span) for vv in v])
        ch = d.ch(self.alpha.value(), self.delta.value())
        q = 0.5 * rho * v * v
        force = self.gear.value() * ch * q * self.s_e.value() * self.c_e.value()
        self.c_force.setData(v, force)
        tau_r = self._derivs("0010", self.r_r.value(), 0.0, hf).tau
        cn_dr = cs.rudder_power(self.vv.value(), self.ar_v.value(), tau_r)
        beta = np.degrees(abs(cn_dr) * self.dr_max.value() / self.cnb.value()) * np.ones_like(v)
        self.c_rud.setData(v, beta)
        self.cm_de = cs.elevator_power(self.vh.value(), self.ar_t.value(), d.tau)
        v0 = self.speed.value()
        q0 = 0.5 * rho * v0 * v0
        lines = [
            f"section {code}, surface {ratio * 100:.0f} % chord, hinge set-back {sb * 100:.0f} %:",
            f"  Cl_α {d.cl_alpha:.4f}/°, Cl_δ {d.cl_delta:.4f}/°, τ = {d.tau:.3f} (thin-airfoil {d.tau_theory:.3f})",
            f"  Cm_δ {d.cm_delta:+.4f}/°;  Ch_α {d.ch_alpha:+.4f}/°, Ch_δ {d.ch_delta:+.4f}/°",
            f"  at α {self.alpha.value():.0f}°, δ {self.delta.value():.0f}°: Cl {case.cl:.3f}, Ch {ch:+.4f}"
            f" (lift effectiveness × {float(cs.viscous_eta(self.delta.value())) / 0.85:.2f} for viscous losses)",
            f"elevator: Cm_δe {self.cm_de:+.4f}/°; hinge moment {ch * q0 * self.s_e.value() * self.c_e.value():+.1f} N·m"
            f", stick force {self.gear.value() * ch * q0 * self.s_e.value() * self.c_e.value():+.1f} N at {v0:.0f} m/s",
            f"ailerons: Cl_δa {roll.cl_delta_a:.4f}/rad, Cl_p {roll.cl_p:.3f}; pb/2V {roll.pb_2v_per_deg * 15:.3f} at 15°"
            f" ({roll.roll_rate(15 * float(cs.viscous_eta(15)) / 0.85, v0, wing.span):.0f}°/s at {v0:.0f} m/s; "
            "≥ 0.07 is good for transports, ≥ 0.09 for fighters)",
            f"rudder: Cn_δr {cn_dr:+.5f}/°; full rudder holds β {beta[0]:.1f}° "
            f"(crosswind {v0 * math.tan(math.radians(beta[0])):.1f} m/s at {v0:.0f} m/s)",
        ]
        if self.thrust.value() > 0 and self.arm.value() > 0:
            vmc = cs.min_control_speed(self.thrust.value(), self.arm.value(), rho, wing.area, wing.span, cn_dr,
                                       self.dr_max.value())
            lines.append(f"  one engine out: V_mc ≈ {vmc:.1f} m/s ({vmc * 1.94384:.0f} kt) with full rudder")
        if d.ch_delta > 0:
            lines.append("  warning: Ch_δ > 0 - the surface is overbalanced and would run away to full deflection")
        self.info.setText("\n".join(lines))

    def _send_elevator(self) -> None:
        if self._send is not None and math.isfinite(self.cm_de):
            self._send(self.cm_de)


__all__ = ["ControlSurfaceDialog"]
