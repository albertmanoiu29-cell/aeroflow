"""Nozzle Lab tabs for the engine around the nozzle: the feed cycle (turbopump power balance, see
:mod:`core.engine_cycles`) and a hybrid motor (regression and mixture-ratio shift, see :mod:`core.hybrid`)."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QComboBox, QLabel, QWidget

from config.theme import PALETTE, mono_font
from core import engine_cycles as ec
from core import hybrid as hy
from ui.nozzle_tools import _card, _grid, _muted, _plot, _scroll_page, _spin


def _mono() -> QLabel:
    lbl = QLabel("")
    lbl.setFont(mono_font(10))
    lbl.setWordWrap(True)
    return lbl


SHORT = {"Pressure-fed": "PF", "Electric pump": "EP", "Gas generator": "GG", "Staged combustion (fuel-rich)": "SC-F",
         "Staged combustion (oxidiser-rich)": "SC-O", "Full-flow staged combustion": "FFSC", "Expander (closed)": "EX"}


class CycleTab(QWidget):
    """Which feed cycle can deliver the lab's chamber pressure, and at what Isp and pump power."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.cycle = QComboBox()
        self.cycle.addItems(list(ec.CYCLES))
        self.cycle.setCurrentText("Gas generator")
        self.eta_p = _spin(0.3, 0.9, 0.74, 2, "", 0.02, "Pump efficiency (large turbopumps 0.7-0.8)")
        self.eta_t = _spin(0.2, 0.9, 0.72, 2, "", 0.02, "Turbine efficiency")
        self.t_turb = _spin(500.0, 1400.0, 900.0, 0, "K", 25.0, "Gas-generator / preburner temperature "
                            "(fuel-rich ~900-1100 K, oxidiser-rich ~700-800 K: hot oxygen attacks the turbine)")
        self.pr_gg = _spin(2.0, 60.0, 20.0, 1, "", 1.0, "Turbine pressure ratio of the gas generator (its exhaust is "
                           "dumped)")
        self.burn = _spin(1.0, 1000.0, 150.0, 0, "s", 10.0, "Burn time (tank and battery sizing)")
        self.heat = _spin(0.0, 500.0, 0.0, 2, "MW", 0.5, "Heat the fuel picks up in the cooling jacket (expander "
                          "cycle). 0: taken from the Heat tab's total")
        self.tank = QComboBox()
        self.tank.setToolTip("Tank material of the pressure-fed cycle (from the material library)")
        try:
            from core import materials as mt

            self._tank_mats = {m.name: m for m in mt.tank_materials()}
        except Exception:  # noqa: BLE001
            self._tank_mats = {}
        self.tank.addItems(list(self._tank_mats) or ["Aluminium 2219-T87"])
        self.tank.setCurrentText("Aluminium 2219-T87")
        self.controls = _grid([("Cycle", self.cycle), ("Pump efficiency", self.eta_p), ("Turbine efficiency",
                               self.eta_t), ("Turbine inlet", self.t_turb), ("GG pressure ratio", self.pr_gg),
                               ("Burn time", self.burn), ("Jacket heat", self.heat), ("Tank material", self.tank)])
        self.p_isp = _plot("", "delivered Isp (s)", legend=False)
        self.p_isp.getPlotItem().getAxis("bottom").setTicks([[(i, SHORT[n]) for i, n in enumerate(ec.CYCLES)]])
        self.bars_ok = pg.BarGraphItem(x=[], height=[], width=0.6, brush=pg.mkBrush(PALETTE.cyan))
        self.bars_no = pg.BarGraphItem(x=[], height=[], width=0.6, brush=pg.mkBrush(PALETTE.danger + "70"))
        self.p_isp.addItem(self.bars_ok)
        self.p_isp.addItem(self.bars_no)
        self.p_bal = _plot("turbine pressure ratio", "shaft power (MW)")
        self.p_bal.setLogMode(x=True, y=False)
        self.c_turb = self.p_bal.plot(name="turbine delivers", pen=pg.mkPen(PALETTE.success, width=2))
        self.c_pump = self.p_bal.plot(name="pumps need", pen=pg.mkPen(PALETTE.warning, width=2))
        self.m_bal = pg.ScatterPlotItem(size=11, brush=pg.mkBrush("#FFFFFF"), pen=pg.mkPen(PALETTE.cyan, width=2))
        self.p_bal.addItem(self.m_bal)
        self.info = _mono()
        note = _muted("Chamber pressure, mass flow, Isp (vacuum) and mixture ratio come from the lab. Closed cycles "
                      "(staged combustion, expander) must balance the shaft power with everything going to the main "
                      "chamber; the gas generator dumps its turbine exhaust at a low Isp.")
        lay = _scroll_page(self.controls, (_card("Delivered Isp by cycle (red: cannot reach this pressure) · "
                                                 + ", ".join(f"{v} {k.lower()}" for k, v in SHORT.items()),
                                                 self.p_isp), 220),
                           (_card("Power balance of the selected cycle", self.p_bal), 220), self.info, note)
        from PySide6.QtWidgets import QVBoxLayout

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(lay)
        self._inputs: Optional[ec.CycleInputs] = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self.refresh)
        for w in (self.eta_p, self.eta_t, self.t_turb, self.pr_gg, self.burn, self.heat):
            w.valueChanged.connect(lambda _v: self._timer.start())
        self.cycle.currentIndexChanged.connect(lambda _i: self._timer.start())
        self.tank.currentIndexChanged.connect(lambda _i: self._timer.start())
        self._lab_heat = 0.0

    def set_engine(self, propellant: str, of: Optional[float], pc: float, mdot: float, isp_vac: float,
                   heat_load: float) -> None:
        """The lab's engine: chamber pressure (Pa), mass flow (kg/s), vacuum Isp (s), jacket heat (W)."""
        self._lab_heat = heat_load
        if propellant not in ec.PAIRS:
            self._inputs = None
            self.info.setText(f"{propellant}: feed cycles are worked out for the liquid bipropellants "
                              f"({', '.join(ec.PAIRS)}). Solid and hybrid motors have no pumps - see the Motor and "
                              "Hybrid tabs.")
            for item in (self.bars_ok, self.bars_no):
                item.setOpts(x=[], height=[])
            return
        from core.nozzle_design import DEFAULT_OF

        self._inputs = ec.CycleInputs(propellant, of if of else DEFAULT_OF.get(propellant, 2.6), pc, mdot, isp_vac)
        self.refresh()

    def _current(self) -> Optional[ec.CycleInputs]:
        if self._inputs is None:
            return None
        from dataclasses import replace

        heat = self.heat.value() * 1e6 if self.heat.value() > 0 else self._lab_heat
        mat = self._tank_mats.get(self.tank.currentText())
        tank = {"tank_strength": mat.yield_strength, "tank_density": mat.density} if mat is not None else {}
        return replace(self._inputs, eta_pump=self.eta_p.value(), eta_turbine=self.eta_t.value(),
                       turbine_temperature=self.t_turb.value(), gg_pressure_ratio=self.pr_gg.value(),
                       burn_time=self.burn.value(), heat_load=heat, **tank)

    def refresh(self) -> None:
        c = self._current()
        if c is None:
            return
        results = [ec.analyse(cy, c, find_limit=(cy == self.cycle.currentText())) for cy in ec.CYCLES]
        xs = np.arange(len(results), dtype=float)
        ok = np.array([r.feasible for r in results])
        isp = np.array([r.isp_delivered if r.feasible else c.isp_chamber for r in results])
        self.bars_ok.setOpts(x=xs[ok], height=isp[ok], width=0.6)
        self.bars_no.setOpts(x=xs[~ok], height=isp[~ok], width=0.6)
        self.p_isp.setYRange(max(0.0, float(isp.min()) - 40.0), float(isp.max()) + 10.0)
        r = results[self.cycle.currentIndex()]
        curve = r.extra.get("curve")
        if curve is not None:
            prs, turb, need = curve
            self.c_turb.setData(prs, turb / 1e6)
            self.c_pump.setData(prs, need / 1e6)
            if r.feasible:
                k = int(np.argmin(np.abs(prs - r.turbine_pr)))
                self.m_bal.setData([math.log10(r.turbine_pr)], [float(need[k]) / 1e6])
            else:
                self.m_bal.setData([], [])
        else:
            for cv in (self.c_turb, self.c_pump):
                cv.setData([], [])
            self.m_bal.setData([], [])
        self.info.setText(_describe(r, c))


def _describe(r: ec.CycleResult, c: ec.CycleInputs) -> str:
    mpa = lambda p: f"{p / 1e6:.1f} MPa"  # noqa: E731
    lines = [f"{r.cycle} · {c.propellant} at O/F {c.of:.2f}, p_c {mpa(c.pc)}, {c.mdot_chamber:.1f} kg/s"]
    if not r.feasible:
        lines.append("not feasible: " + r.message)
    if r.pump_discharge:
        lines.append("pump discharge: " + ", ".join(f"{k} {mpa(v)}" for k, v in r.pump_discharge.items()))
    if r.pump_power:
        lines.append("pump power: " + ", ".join(f"{k} {v / 1e6:.2f} MW" for k, v in r.pump_power.items())
                     + f" (total {sum(r.pump_power.values()) / 1e6:.2f} MW)")
    if r.turbine_flow:
        lines.append(f"turbine flow {r.turbine_flow:.1f} kg/s at {r.turbine_inlet:.0f} K, pressure ratio "
                     f"{r.turbine_pr:.2f}")
    if r.feasible:
        lines.append(f"delivered Isp {r.isp_delivered:.1f} s (chamber {c.isp_chamber:.1f} s, "
                     f"−{r.isp_loss:.1f} s), thrust {r.thrust / 1e3:,.1f} kN")
    x = r.extra
    if "gg_fraction" in x:
        lines.append(f"gas generator takes {x['gg_fraction'] * 100:.1f} % of the flow; its exhaust Isp "
                     f"≈ {x['exhaust_isp']:.0f} s")
    if "preburner_pressure" in x:
        lines.append(f"preburner / turbine inlet at {mpa(x['preburner_pressure'])}")
    if "tank_mass" in x:
        lines.append(f"tanks at {mpa(x['tank_pressure'])}: ≈ {x['tank_mass']:,.0f} kg of tank material for "
                     f"{x['propellant_volume']:.1f} m³, helium ≈ {x['helium_mass']:,.0f} kg")
    if "battery_mass" in x:
        lines.append(f"electric power {x['electric_power'] / 1e6:.2f} MW: batteries ≈ {x['battery_mass']:,.0f} kg "
                     f"(limited by {x['battery_limited_by']}), motors ≈ {x['motor_mass']:,.0f} kg")
    if r.feasible and r.message:
        lines.append("note: " + r.message)
    return "\n".join(lines)


class HybridTab(QWidget):
    """A hybrid motor's burn: port growth, mixture-ratio shift, chamber pressure and thrust."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.pair = QComboBox()
        self.pair.addItems(list(hy.PAIRS))
        self.port = _spin(5.0, 500.0, 25.0, 1, "mm", 1.0, "Initial port radius")
        self.outer = _spin(10.0, 1000.0, 70.0, 1, "mm", 2.0, "Grain outer radius (the web burns out here)")
        self.length = _spin(0.05, 20.0, 0.8, 2, "m", 0.05, "Grain length")
        self.mdot = _spin(0.01, 500.0, 1.5, 2, "kg/s", 0.1, "Oxidiser mass flow")
        self.ox = _spin(0.1, 50000.0, 12.0, 1, "kg", 1.0, "Oxidiser loaded")
        self.blow = _spin(0.0, 0.8, 0.0, 2, "", 0.05, "Blow-down: how much the oxidiser flow falls by the end "
                          "(self-pressurising N2O: 0.3-0.5)")
        self.eta = _spin(0.7, 1.0, 0.92, 2, "", 0.01, "c* efficiency (mixing in hybrids is poorer than in liquids)")
        self.throat = _spin(1.0, 2000.0, 32.0, 1, "mm", 1.0, "Throat diameter of the hybrid's nozzle")
        self.eps = _spin(1.2, 200.0, 5.0, 1, "", 0.5, "Expansion ratio of the hybrid's nozzle")
        from ui.cfd_panel import button

        self.b_lab = button("Use the lab's nozzle", "ghost", "", "Copy the throat and expansion ratio of the nozzle "
                            "set up in the lab")
        self.b_lab.clicked.connect(self._use_lab_nozzle)
        self.controls = _grid([("Propellants", self.pair), ("Port radius", self.port), ("Outer radius", self.outer),
                               ("Grain length", self.length), ("Oxidiser flow", self.mdot), ("Oxidiser mass", self.ox),
                               ("Blow-down", self.blow), ("c* efficiency", self.eta), ("Throat", self.throat),
                               ("Expansion ratio", self.eps), ("", self.b_lab)])
        self.p_f = _plot("time (s)", "")
        self.c_f = self.p_f.plot(name="thrust (kN)", pen=pg.mkPen(PALETTE.cyan, width=2))
        self.c_pc = self.p_f.plot(name="chamber pressure (MPa)", pen=pg.mkPen(PALETTE.warning, width=2))
        self.p_of = _plot("time (s)", "")
        self.c_of = self.p_of.plot(name="O/F", pen=pg.mkPen(PALETTE.success, width=2))
        self.c_opt = self.p_of.plot(name="best O/F", pen=pg.mkPen(PALETTE.text_muted, width=1,
                                                                  style=pg.QtCore.Qt.PenStyle.DashLine))
        self.c_r = self.p_of.plot(name="port radius (cm)", pen=pg.mkPen(PALETTE.indigo, width=2))
        self.info = _mono()
        note = _muted("The ambient pressure comes from the lab (the button copies its nozzle too). Regression "
                      "ṙ = a G_ox^n: with n = 0.5 the mixture ratio stays constant as the port opens; with n > 0.5 it "
                      "drifts lean (more oxidiser), with n < 0.5 rich.")
        lay = _scroll_page(self.controls, (_card("Thrust and chamber pressure", self.p_f), 200),
                           (_card("Mixture ratio and port", self.p_of), 200), self.info, note)
        from PySide6.QtWidgets import QVBoxLayout

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(lay)
        self._nozzle = (0.032, 5.0, 101325.0)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self.refresh)
        for w in (self.port, self.outer, self.length, self.mdot, self.ox, self.blow, self.eta, self.throat, self.eps):
            w.valueChanged.connect(lambda _v: self._timer.start())
        self.pair.currentIndexChanged.connect(lambda _i: self._timer.start())

    def set_nozzle(self, throat_diameter: float, expansion_ratio: float, ambient: float) -> None:
        """The lab's nozzle (offered by the button) and its ambient pressure (always used)."""
        self._nozzle = (throat_diameter, expansion_ratio, ambient)
        if self.isVisible():
            self.refresh()

    def _use_lab_nozzle(self) -> None:
        dt, eps, _ = self._nozzle
        self.throat.setValue(dt * 1e3)
        self.eps.setValue(eps)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.refresh()

    def motor(self) -> hy.HybridMotor:
        _, _, pa = self._nozzle
        dt, eps = self.throat.value() / 1e3, self.eps.value()
        return hy.HybridMotor(self.pair.currentText(), self.port.value() / 1e3, max(self.outer.value(),
                              self.port.value() + 1.0) / 1e3, self.length.value(), self.mdot.value(), self.ox.value(),
                              dt, eps, self.eta.value(), pa, self.blow.value())

    def refresh(self) -> None:
        m = self.motor()
        b = hy.burn(m)
        self.c_f.setData(b.t, b.thrust / 1e3)
        self.c_pc.setData(b.t, b.pc / 1e6)
        self.c_of.setData(b.t, b.of)
        self.c_opt.setData([b.t[0], b.t[-1]], [b.optimum_of] * 2)
        self.c_r.setData(b.t, b.port_radius * 100.0)
        l_opt = hy.port_length_for_of(m, b.optimum_of)
        self.info.setText("\n".join([
            f"{m.pair}: burn {b.burn_time:.2f} s ({b.end}), total impulse {b.total_impulse / 1e3:,.2f} kN·s",
            f"average Isp {b.average_isp:.1f} s; O/F {b.of[0]:.2f} → {b.of[-1]:.2f} (best ≈ {b.optimum_of:.2f})",
            f"chamber {b.pc[0] / 1e6:.2f} → {b.pc[-1] / 1e6:.2f} MPa, thrust {b.thrust[0] / 1e3:.2f} → "
            f"{b.thrust[-1] / 1e3:.2f} kN",
            f"oxidiser flux {b.flux[0]:.0f} → {b.flux[-1]:.0f} kg/(m² s), regression {b.regression[0] * 1e3:.2f} → "
            f"{b.regression[-1] * 1e3:.2f} mm/s",
            f"fuel burnt {b.fuel_burnt:.2f} kg, left in the case {b.residual_fuel:.2f} kg",
            f"grain length for the best O/F at ignition: {l_opt:.2f} m"
            + ("  (flux above ~500 kg/(m² s) risks flooding / blow-off)" if b.flux[0] > 500 else "")]))


__all__ = ["CycleTab", "HybridTab"]
