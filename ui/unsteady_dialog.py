"""Unsteady aerodynamics: an oscillating airfoil with dynamic stall, gust response and flutter (see
:mod:`core.unsteady`)."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QTabWidget, QVBoxLayout, QWidget,
)

from config.settings import APP_NAME
from config.theme import PALETTE, mono_font
from core import unsteady as us
from ui.wing_dialog import _plot, _spin
from visualization.telemetry_charts import _card


def _info() -> QLabel:
    lbl = QLabel("")
    lbl.setFont(mono_font(10))
    lbl.setWordWrap(True)
    lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lbl


def _note(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setWordWrap(True)
    lbl.setProperty("role", "muted")
    return lbl


def _side(form: QFormLayout, info: QLabel, note: str) -> QWidget:
    lay = QVBoxLayout()
    lay.addLayout(form)
    lay.addWidget(info, 1)
    lay.addWidget(_note(note))
    w = QWidget()
    w.setLayout(lay)
    w.setMaximumWidth(380)
    return w


class UnsteadyDialog(QDialog):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Unsteady aerodynamics (dynamic stall, gusts, flutter) — {APP_NAME}")
        self.resize(1260, 800)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_osc(), "Oscillating airfoil")
        self.tabs.addTab(self._build_gust(), "Gust response")
        self.tabs.addTab(self._build_flutter(), "Flutter")
        root = QVBoxLayout(self)
        root.addWidget(self.tabs)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self.recompute)
        for sp in self.findChildren(type(self.o_mean)):
            sp.valueChanged.connect(lambda _v: self._timer.start())
        for cb in self.findChildren(QComboBox):
            cb.currentIndexChanged.connect(lambda _i: self._timer.start())
        self.tabs.currentChanged.connect(lambda _i: self._timer.start())
        self.recompute()

    # -- oscillating airfoil ------------------------------------------------------------------------------------
    def _build_osc(self) -> QWidget:
        self.o_mean = _spin(-10.0, 30.0, 10.0, 1, "°", 1.0, "Mean angle of attack")
        self.o_amp = _spin(0.0, 20.0, 8.0, 1, "°", 0.5, "Pitch amplitude")
        self.o_plunge = _spin(0.0, 3.0, 0.0, 2, "b", 0.05, "Plunge amplitude in semichords (h / b)")
        self.o_k = _spin(0.005, 2.0, 0.10, 3, "", 0.01, "Reduced frequency k = ω b / U (helicopter blades ≈ "
                         "0.05-0.15; k < 0.05 is nearly steady)")
        self.o_pivot = _spin(-1.0, 1.0, -0.5, 2, "", 0.05, "Pitch axis in semichords aft of mid-chord "
                             "(-0.5 = quarter chord)")
        self.o_stall = _spin(5.0, 25.0, 14.0, 1, "°", 0.5, "Static stall break (angle above zero lift where "
                             "the flow starts to separate quickly)")
        self.o_a0 = _spin(-5.0, 5.0, 0.0, 2, "°", 0.25, "Zero-lift angle of the section")
        self.o_tau1 = _spin(0.5, 10.0, 3.0, 1, "b", 0.5, "Boundary-layer lag (semichords)")
        f = QFormLayout()
        for t, w in (("Mean angle", self.o_mean), ("Pitch amplitude", self.o_amp), ("Plunge amplitude", self.o_plunge),
                     ("Reduced frequency k", self.o_k), ("Pitch axis", self.o_pivot), ("Stall angle", self.o_stall),
                     ("Zero-lift angle", self.o_a0), ("Separation lag", self.o_tau1)):
            f.addRow(t, w)
        self.o_info = _info()
        self.p_loop = _plot("α (°)", "CL", legend=True)
        self.c_static = self.p_loop.plot(name="static", pen=pg.mkPen(PALETTE.text_muted, width=1.5,
                                                                     style=Qt.PenStyle.DashLine))
        self.c_theo = self.p_loop.plot(name="attached (Theodorsen)", pen=pg.mkPen(PALETTE.indigo, width=1.6))
        self.c_ds = self.p_loop.plot(name="dynamic stall", pen=pg.mkPen(PALETTE.cyan, width=2.2))
        self.p_cm = _plot("α (°)", "CM c/4", legend=True)
        self.c_cm_st = self.p_cm.plot(name="static", pen=pg.mkPen(PALETTE.text_muted, width=1.5,
                                                                  style=Qt.PenStyle.DashLine))
        self.c_cm = self.p_cm.plot(name="dynamic", pen=pg.mkPen(PALETTE.warning, width=2))
        self.p_time = _plot("U t / b (semichords)", "CL", legend=True)
        self.c_t_ds = self.p_time.plot(name="dynamic stall", pen=pg.mkPen(PALETTE.cyan, width=2))
        self.c_t_theo = self.p_time.plot(name="attached", pen=pg.mkPen(PALETTE.indigo, width=1.4))
        self.p_ck = _plot("Re C(k)", "Im C(k)")
        kk = np.geomspace(0.001, 5.0, 300)
        ck = us.theodorsen(kk)
        self.p_ck.plot(ck.real, ck.imag, pen=pg.mkPen(PALETTE.success, width=2))
        self.m_ck = pg.ScatterPlotItem(size=11, brush=pg.mkBrush(PALETTE.cyan), pen=pg.mkPen("#FFFFFF", width=1))
        self.p_ck.addItem(self.m_ck)
        g = QGridLayout()
        g.addWidget(_card("Lift loop", self.p_loop), 0, 0)
        g.addWidget(_card("Moment loop (clockwise = negative damping)", self.p_cm), 0, 1)
        g.addWidget(_card("Lift against time", self.p_time), 1, 0)
        g.addWidget(_card("Theodorsen function C(k)", self.p_ck), 1, 1)
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.addWidget(_side(f, self.o_info, "Theodorsen's thin-airfoil theory for the attached flow; dynamic stall "
                            "from a Kirchhoff separation point that lags its static position (Leishman-Beddoes type). "
                            "The loops show the lift overshoot and the moment stall of retreating helicopter blades, "
                            "wind-turbine blades and manoeuvring wings."))
        lay.addLayout(g, 1)
        return w

    def _osc(self) -> None:
        sec = us.Section(alpha0=self.o_a0.value(), alpha1=self.o_stall.value(), tau1=self.o_tau1.value())
        osc = us.Oscillation(self.o_mean.value(), self.o_amp.value(), self.o_plunge.value(), self.o_k.value(),
                             self.o_pivot.value())
        r = us.oscillate(sec, osc, 540)
        L = r.last
        a = np.linspace(min(r.alpha_eff.min(), -2) - 2, max(r.alpha_eff.max(), 20) + 2, 300)
        cl_s, _, cm_s = sec.static(a)
        self.c_static.setData(a, cl_s)
        self.c_theo.setData(r.alpha[L], r.cl_theo[L])
        self.c_ds.setData(r.alpha[L], r.cl_ds[L])
        self.c_cm_st.setData(a, cm_s)
        self.c_cm.setData(r.alpha[L], r.cm_ds[L])
        self.c_t_ds.setData(r.s, r.cl_ds)
        self.c_t_theo.setData(r.s, r.cl_theo)
        ck = us.theodorsen(osc.k)
        self.m_ck.setData([ck.real], [ck.imag])
        ph = math.degrees(math.atan2(ck.imag, ck.real))
        verdict = ("negative: the airflow feeds energy into the pitching motion (stall flutter risk)"
                   if r.damping < 0 else "positive: the airflow damps the pitching motion")
        self.o_info.setText("\n".join([
            f"C(k) = {ck.real:.3f} {ck.imag:+.3f}i: lift amplitude × {abs(ck):.3f}, lag {-ph:.1f}°",
            f"static CL,max {r.cl_max_static:.2f}; dynamic CL,max {r.cl_max_dynamic:.2f} "
            f"({(r.cl_max_dynamic / max(r.cl_max_static, 1e-9) - 1) * 100:+.0f} %)",
            f"maximum angle {float(r.alpha_eff.max()):.1f}° (including plunge)",
            f"pitch damping {r.damping:+.3f}: {verdict}",
            f"one cycle = {2 * math.pi / osc.k:.0f} semichords of travel"]))

    # -- gusts --------------------------------------------------------------------------------------------------
    def _build_gust(self) -> QWidget:
        self.g_speed = _spin(1.0, 400.0, 60.0, 1, "m/s", 5.0, "Flight speed (true air speed)")
        self.g_chord = _spin(0.05, 20.0, 1.5, 2, "m", 0.1, "Chord")
        self.g_w = _spin(0.1, 40.0, 10.0, 1, "m/s", 1.0, "Peak vertical gust speed")
        self.g_len = _spin(0.5, 200.0, 12.5, 1, "chords", 0.5, "Gust length (12.5 mean chords is the classic "
                           "certification gust)")
        self.g_shape = QComboBox()
        self.g_shape.addItems(["1-cos", "sharp"])
        self.g_slope = _spin(1.0, 7.0, 5.0, 2, "/rad", 0.1, "Lift slope of the whole aircraft")
        self.g_ws = _spin(50.0, 10000.0, 3000.0, 0, "N/m²", 100.0, "Wing loading W / S")
        self.g_alt_rho = _spin(0.05, 1.3, 1.225, 3, "kg/m³", 0.05, "Air density at the flight altitude")
        f = QFormLayout()
        for t, w in (("Speed", self.g_speed), ("Chord", self.g_chord), ("Gust speed", self.g_w),
                     ("Gust length", self.g_len), ("Gust shape", self.g_shape), ("Aircraft lift slope", self.g_slope),
                     ("Wing loading", self.g_ws), ("Air density", self.g_alt_rho)):
            f.addRow(t, w)
        self.g_info = _info()
        self.p_gust = _plot("time (s)", "ΔCL", legend=True)
        self.c_g_qs = self.p_gust.plot(name="quasi-steady", pen=pg.mkPen(PALETTE.text_muted, width=1.5,
                                                                         style=Qt.PenStyle.DashLine))
        self.c_g = self.p_gust.plot(name="unsteady (Küssner)", pen=pg.mkPen(PALETTE.cyan, width=2.2))
        self.p_w = _plot("time (s)", "gust (m/s)")
        self.c_w = self.p_w.plot(pen=pg.mkPen(PALETTE.warning, width=2))
        self.p_ind = _plot("U t / b (semichords)", "fraction of the steady lift", legend=True)
        s = np.linspace(0, 60, 400)
        self.p_ind.plot(s, us.wagner(s), name="Wagner (step in α)", pen=pg.mkPen(PALETTE.indigo, width=2))
        self.p_ind.plot(s, us.kussner(s), name="Küssner (gust entry)", pen=pg.mkPen(PALETTE.success, width=2))
        g = QGridLayout()
        g.addWidget(_card("Section lift through the gust", self.p_gust), 0, 0, 1, 2)
        g.addWidget(_card("Gust profile", self.p_w), 1, 0)
        g.addWidget(_card("Indicial functions", self.p_ind), 1, 1)
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.addWidget(_side(f, self.g_info, "The lift does not follow a gust at once: the wake's vorticity delays it "
                            "(Küssner). The aircraft load factor uses Pratt's formula with its alleviation factor, the "
                            "basis of gust loads in the certification rules."))
        lay.addLayout(g, 1)
        return w

    def _gust(self) -> None:
        r = us.gust(self.g_speed.value(), self.g_chord.value(), self.g_w.value(), self.g_len.value(),
                    self.g_shape.currentText())
        self.c_g_qs.setData(r.t, r.cl_qs)
        self.c_g.setData(r.t, r.cl)
        self.c_w.setData(r.t, r.w)
        rho = self.g_alt_rho.value()
        eas = self.g_speed.value() * math.sqrt(rho / 1.225)
        ude = self.g_w.value() * math.sqrt(rho / 1.225)
        dn, kg, mu = us.pratt_load_factor(eas, ude, self.g_ws.value(), self.g_chord.value(), self.g_slope.value(),
                                          rho=rho)
        self.g_info.setText("\n".join([
            f"peak ΔCL: quasi-steady {r.peak_qs:.3f}, with the lag {r.peak:.3f} "
            f"({(r.peak / max(r.peak_qs, 1e-9) - 1) * 100:+.0f} %)",
            f"gust takes {self.g_len.value() * self.g_chord.value() / self.g_speed.value():.2f} s to pass",
            "aircraft (Pratt):",
            f"  mass ratio μg {mu:.1f}, alleviation Kg {kg:.3f}",
            f"  load factor 1 ± {dn:.2f}  →  {1 + dn:.2f} g / {1 - dn:.2f} g"]))

    # -- flutter ------------------------------------------------------------------------------------------------
    def _build_flutter(self) -> QWidget:
        self.f_mu = _spin(1.0, 500.0, 20.0, 1, "", 1.0, "Mass ratio m / (π ρ b²): wing mass per span against the "
                          "air in a circle of radius b (light wings and high altitude: small μ)")
        self.f_a = _spin(-0.9, 0.9, -0.2, 2, "", 0.05, "Elastic axis in semichords aft of mid-chord "
                         "(-0.5 = quarter chord)")
        self.f_x = _spin(-0.5, 1.0, 0.1, 3, "", 0.02, "Centre of mass behind the elastic axis, semichords "
                         "(mass balance moves it forward)")
        self.f_r2 = _spin(0.01, 2.0, 0.24, 3, "", 0.02, "Squared radius of gyration about the elastic axis, (r/b)²")
        self.f_sigma = _spin(0.05, 3.0, 0.4, 3, "", 0.05, "Bending / torsion frequency ratio ω_h / ω_α")
        self.f_zeta = _spin(0.0, 0.1, 0.0, 3, "", 0.005, "Structural damping ratio")
        self.f_b = _spin(0.01, 10.0, 0.5, 3, "m", 0.05, "Semichord b")
        self.f_fa = _spin(0.1, 500.0, 10.0, 2, "Hz", 1.0, "Torsion natural frequency")
        f = QFormLayout()
        for t, w in (("Mass ratio μ", self.f_mu), ("Elastic axis a", self.f_a), ("CG offset x_α", self.f_x),
                     ("Gyration r²", self.f_r2), ("Frequency ratio", self.f_sigma), ("Structural damping", self.f_zeta),
                     ("Semichord", self.f_b), ("Torsion frequency", self.f_fa)):
            f.addRow(t, w)
        self.f_info = _info()
        self.p_vg = _plot("U / (b ω_α)", "required damping g", legend=True)
        self.p_vf = _plot("U / (b ω_α)", "ω / ω_α", legend=True)
        cols = (PALETTE.cyan, PALETTE.warning)
        names = ("lower-frequency mode", "higher-frequency mode")
        self.c_vg = [self.p_vg.plot(name=names[m], pen=pg.mkPen(cols[m], width=2)) for m in range(2)]
        self.c_vf = [self.p_vf.plot(name=names[m], pen=pg.mkPen(cols[m], width=2)) for m in range(2)]
        self.p_vg.addItem(pg.InfiniteLine(pos=0.0, angle=0, pen=pg.mkPen(PALETTE.border_strong, width=1)))
        self.l_g = pg.InfiniteLine(angle=0, pen=pg.mkPen(PALETTE.text_muted, width=1, style=Qt.PenStyle.DotLine))
        self.p_vg.addItem(self.l_g)
        self.l_vf = [pg.InfiniteLine(angle=90, pen=pg.mkPen(PALETTE.danger, width=1.5, style=Qt.PenStyle.DashLine))
                     for _ in range(2)]
        self.l_vd = [pg.InfiniteLine(angle=90, pen=pg.mkPen(PALETTE.text_muted, width=1, style=Qt.PenStyle.DotLine))
                     for _ in range(2)]
        for p, lf, ld in ((self.p_vg, self.l_vf[0], self.l_vd[0]), (self.p_vf, self.l_vf[1], self.l_vd[1])):
            p.addItem(lf)
            p.addItem(ld)
        g = QGridLayout()
        g.addWidget(_card("V-g diagram (flutter where a branch crosses the available damping)", self.p_vg), 0, 0)
        g.addWidget(_card("V-f diagram (the frequencies coalesce at flutter)", self.p_vf), 1, 0)
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.addWidget(_side(f, self.f_info, "Typical section: a rigid airfoil on a bending spring and a torsion "
                            "spring, with Theodorsen's unsteady aerodynamics, solved with the k-method. Use the "
                            "properties of the wing at about 70-75 % span. Mass balance (smaller x_α) and stiffer "
                            "torsion raise the flutter speed."))
        lay.addLayout(g, 1)
        return w

    def _flutter(self) -> None:
        sec = us.TypicalSection(self.f_mu.value(), self.f_a.value(), self.f_x.value(), self.f_r2.value(),
                                self.f_sigma.value(), self.f_zeta.value(), self.f_b.value(), self.f_fa.value())
        r = us.flutter(sec)
        vmax = 3.0 * max(r.flutter_speed if math.isfinite(r.flutter_speed) else 0.0,
                         r.divergence_speed if math.isfinite(r.divergence_speed) else 0.0, 1.0)
        for m in range(2):
            ok = np.isfinite(r.speed[m]) & (r.speed[m] < vmax)
            self.c_vg[m].setData(r.speed[m][ok], r.damping[m][ok])
            self.c_vf[m].setData(r.speed[m][ok], r.freq[m][ok])
        self.l_g.setPos(2.0 * sec.zeta)
        for ln in self.l_vf:
            ln.setVisible(math.isfinite(r.flutter_speed))
            ln.setPos(r.flutter_speed if math.isfinite(r.flutter_speed) else 0.0)
        for ln in self.l_vd:
            ln.setVisible(math.isfinite(r.divergence_speed) and r.divergence_speed < vmax)
            ln.setPos(r.divergence_speed if math.isfinite(r.divergence_speed) else 0.0)
        for p in (self.p_vg, self.p_vf):
            p.setXRange(0, vmax * 0.75)
        self.p_vg.setYRange(-0.6, 0.4)
        d = r.dimensional(sec)
        lines = []
        if math.isfinite(r.flutter_speed):
            low, high = ("bending", "torsion") if sec.sigma < 1.0 else ("torsion", "bending")
            mode = (low, high)[r.flutter_mode] if r.flutter_mode >= 0 else ""
            lines += [f"flutter at U/(bω_α) = {r.flutter_speed:.3f}, ω/ω_α = {r.flutter_freq:.3f}",
                      f"  = {d['flutter_speed']:.1f} m/s ({d['flutter_speed'] * 1.94384:.0f} kt) at "
                      f"{d['flutter_hz']:.2f} Hz",
                      f"  the {mode} branch goes unstable (it starts as the {mode} mode)"]
        else:
            lines.append("no flutter in the speed range")
        if math.isfinite(r.divergence_speed):
            lines.append(f"divergence at U/(bω_α) = {r.divergence_speed:.3f} = {d['divergence_speed']:.1f} m/s")
        else:
            lines.append("no divergence (elastic axis ahead of the quarter chord)")
        if math.isfinite(r.flutter_speed):
            lines.append("certification: flutter-free to 1.15 × V_D (CS/FAR 25.629): "
                         f"V_D up to {d['flutter_speed'] / 1.15:.1f} m/s")
        self.f_info.setText("\n".join(lines))

    def recompute(self) -> None:
        [self._osc, self._gust, self._flutter][self.tabs.currentIndex()]()


__all__ = ["UnsteadyDialog"]
