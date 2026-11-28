"""Atmospheric entry: trajectory, heating, g-load, the entry corridor and heat-shield sizing (see
:mod:`core.entry`). The bodies are the blunt bodies of the Supersonic Lab."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QPushButton, QTabWidget,
    QVBoxLayout, QWidget,
)

from config.settings import APP_NAME
from config.theme import PALETTE, mono_font
from core import entry as en
from ui.wing_dialog import _plot, _spin
from visualization.telemetry_charts import _card

#: name -> (planet, body, speed m/s, angle °, altitude km, bank °, end altitude km)
SCENARIOS = {
    "Low Earth orbit return": ("Earth", "Blunt capsule", 7800.0, -1.5, 122.0, 0.0, 10.0),
    "Lunar return (skip-free, lift banked 45°)": ("Earth", "Blunt capsule", 11000.0, -6.5, 122.0, 45.0, 10.0),
    "Mars entry (70° sphere-cone)": ("Mars", "Sphere-cone heat shield (70°)", 5600.0, -15.5, 125.0, 0.0, 10.0),
    "Titan entry (70° sphere-cone)": ("Titan", "Sphere-cone heat shield (70°)", 6000.0, -65.0, 1270.0, 0.0, 160.0),
    "Ballistic sphere from orbit": ("Earth", "Sphere", 7800.0, -3.0, 122.0, 0.0, 5.0),
    "Lifting biconic glide": ("Earth", "Biconic entry body", 7800.0, -1.0, 122.0, 30.0, 25.0),
}


def _form(rows) -> QWidget:
    f = QFormLayout()
    for t, w in rows:
        f.addRow(t, w)
    w = QWidget()
    w.setLayout(f)
    return w


class EntryDialog(QDialog):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Atmospheric entry (heating, g-load, heat shield) — {APP_NAME}")
        self.resize(1280, 820)
        self.scenario = QComboBox()
        self.scenario.addItems(list(SCENARIOS) + ["Custom"])
        self.planet = QComboBox()
        self.planet.addItems(list(en.PLANETS))
        self.body = QComboBox()
        self.body.addItems(list(en.BODIES))
        self.dia = _spin(0.1, 20.0, 3.9, 2, "m", 0.1, "Maximum diameter (reference area)")
        self.mass = _spin(1.0, 100000.0, 5500.0, 0, "kg", 100.0)
        self.cd = _spin(0.1, 2.5, 1.29, 2, "", 0.05, "Hypersonic drag coefficient")
        self.ld = _spin(0.0, 3.0, 0.3, 2, "", 0.05, "Hypersonic lift-to-drag ratio (capsules: from a CG offset)")
        self.rn = _spin(0.01, 20.0, 4.7, 2, "m", 0.1, "Nose radius at the stagnation point (heating ∝ 1/√Rn)")
        self.speed = _spin(500.0, 20000.0, 7800.0, 0, "m/s", 100.0, "Speed at the entry interface")
        self.gamma = _spin(-90.0, 5.0, -1.5, 2, "°", 0.25, "Flight-path angle at entry (negative: descending)")
        self.alt = _spin(20.0, 2000.0, 122.0, 0, "km", 5.0, "Entry interface altitude")
        self.bank = _spin(0.0, 180.0, 0.0, 0, "°", 5.0, "Bank angle: 0 = lift up, 90 = sideways, 180 = lift down")
        self.end_alt = _spin(0.0, 500.0, 10.0, 1, "km", 1.0, "Stop at this altitude (parachute deployment)")
        self.ablator = QComboBox()
        self.ablator.addItems(list(self._ablators()))
        self.ablator.setCurrentText("Avcoat")
        self.ablator.setToolTip("Heat-shield material (your own ablators come from Tools ▸ Material and "
                                "propellant libraries)")
        self.bond = _spin(300.0, 800.0, 523.0, 0, "K", 10.0, "Bond-line (structure) temperature limit")
        self.margin = _spin(1.0, 3.0, 1.3, 2, "×", 0.05, "Thickness margin")
        self.glimit = _spin(2.0, 50.0, 10.0, 1, "g", 1.0, "g-load limit for the steep edge of the corridor")
        tabs = QTabWidget()
        tabs.addTab(_form((("Planet", self.planet), ("Body", self.body), ("Diameter", self.dia), ("Mass", self.mass),
                           ("Drag coefficient", self.cd), ("Lift / drag", self.ld), ("Nose radius", self.rn))),
                    "Vehicle")
        tabs.addTab(_form((("Entry speed", self.speed), ("Flight-path angle", self.gamma), ("Entry altitude",
                           self.alt), ("Bank angle", self.bank), ("End altitude", self.end_alt))), "Entry")
        tabs.addTab(_form((("Ablator", self.ablator), ("Bond-line limit", self.bond), ("Margin", self.margin),
                           ("Corridor g limit", self.glimit))), "Heat shield")
        self.b_corr = QPushButton("Find the entry corridor")
        self.b_corr.setToolTip("Scan the entry angle: the shallowest that does not skip out and the steepest within "
                               "the g limit")
        self.b_corr.clicked.connect(self.find_corridor)
        self.info = QLabel("")
        self.info.setFont(mono_font(10))
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        note = QLabel("Point-mass trajectory over a spherical planet; stagnation-point heating (Sutton-Graves, and "
                      "Tauber-Sutton radiation above 9 km/s at Earth). Laminar, non-catalytic-free estimates: use them "
                      "for trades, with margin.")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        left = QVBoxLayout()
        left.addWidget(QLabel("Scenario"))
        left.addWidget(self.scenario)
        left.addWidget(tabs)
        left.addWidget(self.b_corr)
        left.addWidget(self.info, 1)
        left.addWidget(note)
        lw = QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(410)
        self.p_hv = _plot("speed (km/s)", "altitude (km)")
        self.c_hv = self.p_hv.plot(pen=pg.mkPen(PALETTE.cyan, width=2.2))
        self.m_q = pg.ScatterPlotItem(size=12, symbol="star", brush=pg.mkBrush(PALETTE.danger),
                                      pen=pg.mkPen("#FFFFFF", width=1))
        self.m_g = pg.ScatterPlotItem(size=12, symbol="star", brush=pg.mkBrush(PALETTE.warning),
                                      pen=pg.mkPen("#FFFFFF", width=1))
        self.p_hv.addItem(self.m_q)
        self.p_hv.addItem(self.m_g)
        self.p_q = _plot("time (s)", "heat flux (W/cm²)", legend=True)
        self.c_qc = self.p_q.plot(name="convective", pen=pg.mkPen(PALETTE.warning, width=2))
        self.c_qr = self.p_q.plot(name="radiative", pen=pg.mkPen(PALETTE.danger, width=1.6))
        self.c_qt = self.p_q.plot(name="total", pen=pg.mkPen("#FFFFFF", width=1.2, style=Qt.PenStyle.DotLine))
        self.p_g = _plot("time (s)", "", legend=True)
        self.c_g = self.p_g.plot(name="g-load (Earth g)", pen=pg.mkPen(PALETTE.cyan, width=2))
        self.c_dp = self.p_g.plot(name="dynamic pressure (kPa)", pen=pg.mkPen(PALETTE.indigo, width=1.6))
        self.c_mach = self.p_g.plot(name="Mach / 2", pen=pg.mkPen(PALETTE.success, width=1.3))
        self.p_r = _plot("downrange (km)", "altitude (km)")
        self.c_r = self.p_r.plot(pen=pg.mkPen(PALETTE.success, width=2))
        grid = QGridLayout()
        grid.addWidget(_card("Altitude against speed (★ peak heating, ★ peak g)", self.p_hv), 0, 0)
        grid.addWidget(_card("Stagnation-point heating", self.p_q), 0, 1)
        grid.addWidget(_card("Loads", self.p_g), 1, 0)
        grid.addWidget(_card("Ground track", self.p_r), 1, 1)
        root = QHBoxLayout(self)
        root.addWidget(lw)
        root.addLayout(grid, 1)
        self.corridor: Optional[tuple[float, float]] = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self.recompute)
        for sp in self.findChildren(type(self.dia)):
            sp.valueChanged.connect(self._changed)
        for cb in (self.planet, self.ablator):
            cb.currentIndexChanged.connect(self._changed)
        self.body.currentIndexChanged.connect(self._on_body)
        self.scenario.currentIndexChanged.connect(self._on_scenario)
        self._loading = False
        self._on_scenario()

    @staticmethod
    def _ablators() -> dict:
        """The built-in ablators plus those of the material library."""
        out = dict(en.ABLATORS)
        try:
            from core import materials as mt

            for m in mt.ablators():
                out[m.name] = en.Ablator(m.name, m.density, m.heat_of_ablation, m.conductivity, m.heat_capacity,
                                         m.emissivity, m.max_heat_flux)
        except Exception:  # noqa: BLE001 - a damaged library file must not break the tool
            pass
        return out

    def _changed(self, *_a) -> None:
        if self._loading:
            return
        self.corridor = None
        if self.sender() not in (self.ablator, self.bond, self.margin, self.glimit):
            self.scenario.blockSignals(True)
            self.scenario.setCurrentText("Custom")
            self.scenario.blockSignals(False)
        self._timer.start()

    def _on_body(self, *_a) -> None:
        b = en.BODIES[self.body.currentText()]
        self._loading = True
        for sp, v in ((self.dia, b.diameter), (self.mass, b.mass), (self.cd, b.cd), (self.ld, b.lift_to_drag),
                      (self.rn, b.nose_radius)):
            sp.setValue(v)
        self._loading = False
        self._changed()

    def _on_scenario(self, *_a) -> None:
        sc = SCENARIOS.get(self.scenario.currentText())
        if sc is None:
            return
        planet, body, v, g, h, bank, end = sc
        self._loading = True
        self.planet.setCurrentText(planet)
        self.body.blockSignals(True)
        self.body.setCurrentText(body)
        self.body.blockSignals(False)
        b = en.BODIES[body]
        for sp, val in ((self.dia, b.diameter), (self.mass, b.mass), (self.cd, b.cd), (self.ld, b.lift_to_drag),
                        (self.rn, b.nose_radius), (self.speed, v), (self.gamma, g), (self.alt, h), (self.bank, bank),
                        (self.end_alt, end)):
            sp.setValue(val)
        self._loading = False
        self.corridor = None
        self.recompute()

    def _inputs(self) -> tuple[en.Planet, en.Body, en.EntryState]:
        p = en.PLANETS[self.planet.currentText()]
        b = en.Body(self.body.currentText(), self.dia.value(), self.mass.value(), self.cd.value(), self.ld.value(),
                    self.rn.value())
        st = en.EntryState(self.speed.value(), self.gamma.value(), self.alt.value() * 1e3, self.bank.value(),
                           self.end_alt.value() * 1e3, 150.0 if p.name != "Titan" else 100.0)
        return p, b, st

    def recompute(self) -> None:
        p, b, st = self._inputs()
        tr = en.simulate(p, b, st)
        self.trajectory = tr
        km = tr.altitude / 1e3
        self.c_hv.setData(tr.speed / 1e3, km)
        qm, iq = tr.peak(tr.q_total)
        gm, ig = tr.peak(tr.g_load)
        self.m_q.setData([tr.speed[iq] / 1e3], [km[iq]])
        self.m_g.setData([tr.speed[ig] / 1e3], [km[ig]])
        self.c_qc.setData(tr.t, tr.q_conv / 1e4)
        self.c_qr.setData(tr.t, tr.q_rad / 1e4)
        self.c_qt.setData(tr.t, tr.q_total / 1e4)
        self.c_g.setData(tr.t, tr.g_load)
        self.c_dp.setData(tr.t, tr.dyn_pressure / 1e3)
        self.c_mach.setData(tr.t, tr.mach / 2.0)
        self.c_r.setData(tr.downrange / 1e3, km)
        ab = self._ablators().get(self.ablator.currentText()) or en.ABLATORS["Avcoat"]
        sh = en.size_shield(tr, ab, self.bond.value(), margin=self.margin.value())
        lines = [
            f"{b.name} on {p.name}: ballistic coefficient {b.ballistic_coefficient:.0f} kg/m²",
            f"outcome: {tr.outcome} after {tr.t[-1]:.0f} s, {tr.downrange[-1] / 1e3:.0f} km downrange",
            f"peak heating {qm / 1e4:.0f} W/cm² at {km[iq]:.1f} km, {tr.speed[iq] / 1e3:.2f} km/s"
            + (f" ({float(tr.q_rad[iq]) / max(qm, 1e-9) * 100:.0f} % radiative)" if p.radiative else ""),
            f"heat load {tr.heat_load / 1e6:.1f} MJ/m²",
            f"peak g-load {gm:.2f} g at {km[ig]:.1f} km; peak dynamic pressure "
            f"{float(np.max(tr.dyn_pressure)) / 1e3:.1f} kPa",
            f"final speed {tr.speed[-1]:.0f} m/s (Mach {tr.mach[-1]:.2f}) at {km[-1]:.1f} km",
        ]
        if abs(self.ld.value()) < 1e-6:
            ae = en.allen_eggers_peak_g(p, st.speed, st.flight_path)
            lines.append(f"Allen & Eggers (exponential atmosphere): peak {ae:.1f} g")
        lines += [
            f"{ab.name} heat shield: surface ≈ {sh.t_surface_peak:.0f} K, recession {sh.recession * 1e3:.1f} mm, "
            f"insulation {sh.insulation * 1e3:.1f} mm",
            f"  thickness with margin {sh.total * 1e3:.1f} mm ≈ {sh.areal_mass:.1f} kg/m² "
            f"(≈ {sh.areal_mass * b.area * 1.1:.0f} kg over the front)",
        ]
        if sh.over_rating:
            lines.append(f"  warning: peak flux above the rating of {ab.name} ({ab.max_flux / 1e4:.0f} W/cm²)")
        if self.corridor is not None:
            sh_a, st_a = self.corridor
            lines.append(f"corridor: {_fmt(sh_a)} (skip-out) to {_fmt(st_a)} ({self.glimit.value():.0f} g), width "
                         f"{(abs(st_a - sh_a) if math.isfinite(sh_a) and math.isfinite(st_a) else float('nan')):.2f}°")
        lines += tr.notes
        self.info.setText("\n".join(lines))

    def find_corridor(self) -> None:
        p, b, st = self._inputs()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            lo = min(-0.2, st.flight_path + 6.0)
            self.corridor = en.corridor(p, b, st, self.glimit.value(), np.linspace(lo, max(st.flight_path - 15, -89),
                                                                                    70))
        finally:
            QApplication.restoreOverrideCursor()
        self.recompute()


def _fmt(a: float) -> str:
    return f"{a:.2f}°" if math.isfinite(a) else "none"


__all__ = ["EntryDialog", "SCENARIOS"]
