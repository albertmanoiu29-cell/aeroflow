"""Liquid-rocket engine cycles: how the propellants are pressurised, and what that costs.

* **Pressure-fed**: the tanks hold the chamber pressure plus the injector and cooling-jacket drops; heavy tanks and
  helium.
* **Electric pump**: the pumps run on batteries (Rutherford): battery and motor mass for the burn.
* **Gas generator**: a small burner (fuel-rich, ~900 K) drives the turbine and its exhaust is dumped overboard
  at a low Isp; the cycle balance gives the generator flow and the Isp the engine gives up.
* **Staged combustion** (fuel-rich: RS-25; oxidiser-rich: RD-180; full-flow: Raptor): the whole flow of one or both
  propellants runs through the turbine(s) before the main injector, so nothing is dumped, but the pumps must
  reach the preburner pressure: the turbine pressure ratio that balances the shaft power is solved for, and the
  highest feasible chamber pressure found.
* **Expander** (RL10, Vinci): the fuel, heated in the cooling jacket, drives the turbine; the heat picked up in the
  jacket limits the chamber pressure.

Pump power P = ṁ Δp / (ρ η_p); turbine work w = η_t c_p T_in (1 - PR^-(γ-1)/γ).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

G0 = 9.80665


@dataclass(frozen=True)
class PropellantPair:
    rho_ox: float                    # kg/m³
    rho_fuel: float
    fuel_rich: tuple[float, float, float]   # drive gas: (O/F, cp J/(kg K), gamma)
    ox_rich: tuple[float, float, float]
    fuel_cp: float                   # heated fuel in an expander, J/(kg K)
    fuel_gamma: float
    fuel_temperature: float          # K at the pump
    expander_ok: bool


PAIRS = {
    "LOX / RP-1 (kerosene)": PropellantPair(1141.0, 810.0, (0.35, 2470.0, 1.10), (55.0, 1100.0, 1.33), 2400.0, 1.1,
                                            290.0, False),
    "LOX / LH2 (hydrogen)": PropellantPair(1141.0, 70.8, (0.90, 8000.0, 1.37), (130.0, 1050.0, 1.33), 14300.0, 1.40,
                                           22.0, True),
    "LOX / CH4 (methane)": PropellantPair(1141.0, 422.0, (0.30, 3000.0, 1.20), (45.0, 1120.0, 1.32), 3500.0, 1.30,
                                          112.0, True),
    "N2O4 / MMH (hypergolic)": PropellantPair(1440.0, 875.0, (0.20, 2200.0, 1.20), (30.0, 1000.0, 1.30), 2900.0, 1.2,
                                              290.0, False),
}

CYCLES = ("Pressure-fed", "Electric pump", "Gas generator", "Staged combustion (fuel-rich)",
          "Staged combustion (oxidiser-rich)", "Full-flow staged combustion", "Expander (closed)")


@dataclass
class CycleInputs:
    propellant: str = "LOX / RP-1 (kerosene)"
    of: float = 2.6
    pc: float = 10e6                 # Pa
    mdot_chamber: float = 300.0      # kg/s through the main injector
    isp_chamber: float = 330.0       # s, vacuum (or at the design ambient pressure)
    eta_pump: float = 0.74
    eta_turbine: float = 0.72
    turbine_temperature: float = 900.0     # K, gas generator / preburner (ox-rich: about 750 K)
    gg_pressure_ratio: float = 20.0        # turbine pressure ratio of an open (GG) cycle
    injector_drop: float = 0.20            # of pc
    cooling_drop: float = 0.15             # of pc (fuel side)
    tank_pressure: float = 3e5             # Pa at the pump inlet (pumped cycles)
    heat_load: float = 5e6                 # W picked up by the fuel in the jacket (expander)
    burn_time: float = 150.0               # s (tank and battery sizing)
    battery_power: float = 4000.0          # W/kg
    battery_energy: float = 150.0          # Wh/kg
    tank_strength: float = 290e6           # Pa (aluminium 2219)
    tank_density: float = 2840.0           # kg/m³


@dataclass
class CycleResult:
    cycle: str
    feasible: bool
    message: str
    pump_discharge: dict = field(default_factory=dict)     # "ox"/"fuel" -> Pa
    pump_power: dict = field(default_factory=dict)         # W
    turbine_flow: float = 0.0                              # kg/s
    turbine_pr: float = 0.0
    turbine_inlet: float = 0.0                             # K
    dumped_flow: float = 0.0                               # kg/s overboard (GG)
    isp_delivered: float = 0.0                             # s
    mdot_total: float = 0.0
    thrust: float = 0.0                                    # N
    extra: dict = field(default_factory=dict)              # cycle-specific masses etc.

    @property
    def isp_loss(self) -> float:
        return self.extra.get("isp_chamber", self.isp_delivered) - self.isp_delivered


def turbine_work(cp: float, t_in: float, gamma: float, pr: float, eta: float) -> float:
    """J/kg from expanding through pressure ratio ``pr``."""
    if pr <= 1.0:
        return 0.0
    return eta * cp * t_in * (1.0 - pr ** (-(gamma - 1.0) / gamma))


def pump_power(mdot: float, dp: float, rho: float, eta: float) -> float:
    return mdot * max(dp, 0.0) / (rho * eta)


def _split(mdot: float, of: float) -> tuple[float, float]:
    return mdot * of / (1.0 + of), mdot / (1.0 + of)


def analyse(cycle: str, c: CycleInputs, find_limit: bool = True) -> CycleResult:
    """Balance ``cycle``; when it does not close, ``find_limit`` also searches the highest feasible pc."""
    pair = PAIRS[c.propellant]
    m_o, m_f = _split(c.mdot_chamber, c.of)
    dp_inj, dp_cool = c.injector_drop * c.pc, c.cooling_drop * c.pc
    base = dict(isp_chamber=c.isp_chamber)
    if cycle == "Pressure-fed":
        p_tank = c.pc + dp_inj + dp_cool + 3e5
        vol = (m_o / pair.rho_ox + m_f / pair.rho_fuel) * c.burn_time
        tank = 1.5 * 1.5 * p_tank * vol * c.tank_density / c.tank_strength      # spheres, safety factor 1.5
        he = p_tank * vol / (2077.0 * 290.0) * 1.6                               # helium, blow-down allowance
        r = CycleResult(cycle, True, "", {"ox": p_tank, "fuel": p_tank}, {}, isp_delivered=c.isp_chamber,
                        mdot_total=c.mdot_chamber, extra={**base, "tank_pressure": p_tank, "tank_mass": tank,
                                                          "helium_mass": he, "propellant_volume": vol})
        if c.pc > 3e6:
            r.message = "pressure-fed engines rarely run above 2-3 MPa: the tanks become very heavy"
        return _finish(r, c)
    p_ox = c.pc + dp_inj
    p_fu = c.pc + dp_inj + dp_cool
    if cycle == "Electric pump":
        po = pump_power(m_o, p_ox - c.tank_pressure, pair.rho_ox, c.eta_pump)
        pf = pump_power(m_f, p_fu - c.tank_pressure, pair.rho_fuel, c.eta_pump)
        p_el = (po + pf) / 0.92                                                  # motor and inverter
        m_power = p_el / c.battery_power
        m_energy = p_el * c.burn_time / (c.battery_energy * 3600.0)
        r = CycleResult(cycle, True, "", {"ox": p_ox, "fuel": p_fu}, {"ox": po, "fuel": pf},
                        isp_delivered=c.isp_chamber, mdot_total=c.mdot_chamber,
                        extra={**base, "electric_power": p_el, "battery_mass": max(m_power, m_energy),
                               "battery_limited_by": "power" if m_power > m_energy else "energy",
                               "motor_mass": p_el / 5000.0})
        return _finish(r, c)
    if cycle == "Gas generator":
        of_g, cp, gam = pair.fuel_rich
        p_gg = 0.9 * c.pc
        w = turbine_work(cp, c.turbine_temperature, gam, c.gg_pressure_ratio, c.eta_turbine)
        m_gg = 0.02 * c.mdot_chamber
        for _ in range(60):
            go, gf = _split(m_gg, of_g)
            po = pump_power(m_o + go, max(p_ox, p_gg * 1.15) - c.tank_pressure, pair.rho_ox, c.eta_pump)
            pf = pump_power(m_f + gf, max(p_fu, p_gg * 1.15) - c.tank_pressure, pair.rho_fuel, c.eta_pump)
            m_new = (po + pf) / max(w, 1e-9)
            if abs(m_new - m_gg) < 1e-9 * max(m_gg, 1.0):
                break
            m_gg = m_new
        k = (gam - 1.0) / gam
        t_out = c.turbine_temperature * (1.0 - c.eta_turbine * (1.0 - c.gg_pressure_ratio ** -k))
        v_ex = 0.8 * math.sqrt(2.0 * cp * t_out * (1.0 - (1.0 / 30.0) ** k))  # a small exhaust nozzle
        f = c.mdot_chamber * c.isp_chamber * G0 + m_gg * v_ex
        mt = c.mdot_chamber + m_gg
        r = CycleResult(cycle, True, "", {"ox": max(p_ox, p_gg * 1.15), "fuel": max(p_fu, p_gg * 1.15)},
                        {"ox": po, "fuel": pf}, m_gg, c.gg_pressure_ratio, c.turbine_temperature, m_gg, f / (mt * G0),
                        mt, extra={**base, "exhaust_isp": v_ex / G0, "gg_fraction": m_gg / mt})
        return _finish(r, c)
    # closed cycles: solve the turbine pressure ratio
    p_out = c.pc + 0.15 * c.pc                                    # hot-gas (or gas) injector drop
    if cycle == "Expander (closed)":
        if not pair.expander_ok:
            return _finish(CycleResult(cycle, False, "the expander cycle needs a fuel that vaporises without coking "
                                       "(hydrogen or methane)", extra=base), c)
        t_in = pair.fuel_temperature + c.heat_load / (m_f * pair.fuel_cp)
        turbines = [("fuel", m_f, pair.fuel_cp, pair.fuel_gamma, t_in)]
    elif cycle == "Staged combustion (fuel-rich)":
        of_p, cp, gam = pair.fuel_rich
        turbines = [("both", m_f * (1.0 + of_p), cp, gam, c.turbine_temperature)]
    elif cycle == "Staged combustion (oxidiser-rich)":
        of_p, cp, gam = pair.ox_rich
        turbines = [("both", m_o * (1.0 + 1.0 / of_p), cp, gam, c.turbine_temperature)]
    else:   # full flow: one turbine per propellant, each on its own preburner
        of_f, cp_f, g_f = pair.fuel_rich
        of_o, cp_o, g_o = pair.ox_rich
        turbines = [("fuel", m_f * (1.0 + of_f), cp_f, g_f, c.turbine_temperature),
                    ("ox", m_o * (1.0 + 1.0 / of_o), cp_o, g_o, c.turbine_temperature)]

    def balance(pr: float) -> tuple[float, dict, dict]:
        """Surplus turbine power (worst shaft) at pressure ratio ``pr``."""
        p_pb = p_out * pr
        pd_hi = p_pb * 1.15                                          # into the preburner / jacket → turbine
        pd = {"ox": pd_hi if cycle != "Expander (closed)" else p_ox,
              "fuel": pd_hi + dp_cool}
        pw = {"ox": pump_power(m_o, pd["ox"] - c.tank_pressure, pair.rho_ox, c.eta_pump),
              "fuel": pump_power(m_f, pd["fuel"] - c.tank_pressure, pair.rho_fuel, c.eta_pump)}
        if len(turbines) == 1:
            _, mt, cp, gam, t = turbines[0]
            return mt * turbine_work(cp, t, gam, pr, c.eta_turbine) - (pw["ox"] + pw["fuel"]), pd, pw
        surplus = min(mt * turbine_work(cp, t, gam, pr, c.eta_turbine) - pw[side]
                      for side, mt, cp, gam, t in turbines)
        return surplus, pd, pw

    prs = np.geomspace(1.02, 60.0, 90)
    rows = [balance(float(p)) for p in prs]
    surplus = np.array([r_[0] for r_ in rows])
    need = np.array([sum(r_[2].values()) for r_ in rows])
    curve = (prs, need + surplus if len(turbines) == 1 else
             np.array([sum(mt_ * turbine_work(cp_, t_, g_, float(p), c.eta_turbine) for _, mt_, cp_, g_, t_ in turbines)
                       for p in prs]), need)
    base["curve"] = curve                    # (pressure ratio, turbine power, pump power) for plotting
    ok = np.where(surplus >= 0.0)[0]
    t_in = turbines[0][4]
    mt = sum(t[1] for t in turbines)
    if not len(ok):
        best = float(prs[int(np.argmax(surplus))])
        _, pd, pw = balance(best)
        pc_max = _max_pc(cycle, c) if find_limit else math.nan
        msg = (f"no power balance at {c.pc / 1e6:.1f} MPa: the turbine cannot drive the pumps"
               + (f" (feasible up to about {pc_max / 1e6:.1f} MPa)" if math.isfinite(pc_max) else ""))
        return _finish(CycleResult(cycle, False, msg, pd, pw, mt, best, t_in, 0.0, c.isp_chamber, c.mdot_chamber,
                                   extra={**base, "pc_max": pc_max}), c)
    i = int(ok[0])
    lo, hi = (prs[i - 1], prs[i]) if i > 0 else (1.0, prs[0])
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if balance(mid)[0] >= 0.0:
            hi = mid
        else:
            lo = mid
    _, pd, pw = balance(hi)
    r = CycleResult(cycle, True, "", pd, pw, mt, hi, t_in, 0.0, c.isp_chamber, c.mdot_chamber,
                    extra={**base, "preburner_pressure": p_out * hi})
    if cycle == "Expander (closed)" and t_in > 700.0:
        r.message = "turbine inlet above 700 K: more heat than an expander normally picks up"
    return _finish(r, c)


def _max_pc(cycle: str, c: CycleInputs) -> float:
    """Highest chamber pressure that still balances (bisection on pc, everything else fixed)."""
    from dataclasses import replace

    def feasible(pc: float) -> bool:
        return analyse(cycle, replace(c, pc=pc), find_limit=False).feasible

    lo, hi = 0.3e6, c.pc
    if not feasible(lo):
        return math.nan
    for _ in range(14):
        mid = math.sqrt(lo * hi)
        if feasible(mid):
            lo = mid
        else:
            hi = mid
    return lo


def _finish(r: CycleResult, c: CycleInputs) -> CycleResult:
    if not r.mdot_total:
        r.mdot_total = c.mdot_chamber
    if not r.thrust:
        r.thrust = r.isp_delivered * G0 * r.mdot_total
    return r


def compare_all(c: CycleInputs) -> list[CycleResult]:
    return [analyse(cy, c) for cy in CYCLES]


__all__ = ["CYCLES", "CycleInputs", "CycleResult", "PAIRS", "PropellantPair", "analyse", "compare_all", "pump_power",
           "turbine_work"]
