"""Hybrid rocket motor: a liquid (or gaseous) oxidiser flowing down the port of a solid fuel grain.

The fuel regresses as ṙ = a G_ox^n with the oxidiser mass flux G_ox = ṁ_ox / (π r²): as the port opens the flux
drops, the fuel flow changes and the mixture ratio O/F shifts during the burn - the characteristic hybrid
behaviour. The chamber pressure follows from p_c = ṁ c*(O/F) η_c* / A_t and the thrust from the ideal thrust
coefficient of the nozzle's expansion ratio.

Regression constants (G in kg/(m² s), ṙ in m/s) are typical values from the literature; paraffin fuels burn about
three times faster than HTPB because they shed liquid droplets (entrainment).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

G0 = 9.80665
R_U = 8314.462618


@dataclass(frozen=True)
class HybridPair:
    a: float                  # regression coefficient
    n: float                  # flux exponent
    rho_fuel: float           # kg/m³
    rho_ox: float             # oxidiser tank density
    of: tuple[float, ...]     # gas table: mixture ratio
    tc: tuple[float, ...]     # chamber temperature, K
    m: tuple[float, ...]      # molar mass, kg/kmol
    g: tuple[float, ...]      # gamma

    def gas(self, of: float) -> tuple[float, float, float]:
        x = np.asarray(self.of, float)
        o = float(np.clip(of, x[0], x[-1]))
        return float(np.interp(o, x, self.tc)), float(np.interp(o, x, self.m)), float(np.interp(o, x, self.g))


_N2O = dict(of=(3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0), tc=(2350, 2700, 2950, 3120, 3200, 3180, 3110, 3020),
            m=(21.0, 22.7, 24.0, 25.2, 26.2, 27.0, 27.6, 28.1), g=(1.26, 1.25, 1.24, 1.23, 1.23, 1.23, 1.24, 1.24))
PAIRS = {
    "HTPB / N2O": HybridPair(5.8e-5, 0.50, 930.0, 750.0, **_N2O),
    "Paraffin / N2O": HybridPair(1.7e-4, 0.50, 900.0, 750.0, **_N2O),
    "HTPB / LOX": HybridPair(2.4e-5, 0.68, 930.0, 1141.0, (1.2, 1.6, 2.0, 2.4, 2.8, 3.2),
                             (2500, 3050, 3350, 3480, 3450, 3350), (18.5, 20.5, 22.4, 23.8, 25.2, 26.3),
                             (1.27, 1.24, 1.22, 1.21, 1.21, 1.21)),
    "Paraffin / LOX": HybridPair(9.0e-5, 0.62, 900.0, 1141.0, (1.2, 1.6, 2.0, 2.4, 2.8, 3.2),
                                 (2550, 3100, 3380, 3500, 3460, 3360), (18.4, 20.4, 22.3, 23.7, 25.1, 26.2),
                                 (1.27, 1.24, 1.22, 1.21, 1.21, 1.21)),
}


@dataclass
class HybridMotor:
    pair: str = "Paraffin / N2O"
    port_radius: float = 0.025       # m, initial
    outer_radius: float = 0.07       # m (web burns out here)
    length: float = 0.8              # m
    mdot_ox: float = 1.5             # kg/s
    ox_mass: float = 12.0            # kg loaded
    throat_diameter: float = 0.032   # m
    expansion_ratio: float = 5.0
    cstar_efficiency: float = 0.92
    ambient: float = 101325.0        # Pa
    blowdown: float = 0.0            # fraction the oxidiser flow drops by the end (self-pressurised N2O)


@dataclass
class HybridBurn:
    t: np.ndarray
    port_radius: np.ndarray
    of: np.ndarray
    mdot_fuel: np.ndarray
    pc: np.ndarray
    thrust: np.ndarray
    isp: np.ndarray
    flux: np.ndarray
    regression: np.ndarray
    total_impulse: float
    end: str
    fuel_burnt: float
    residual_fuel: float
    optimum_of: float

    @property
    def burn_time(self) -> float:
        return float(self.t[-1])

    @property
    def average_isp(self) -> float:
        burnt = float(np.sum(0.5 * (self.mdot_fuel[1:] + self.mdot_fuel[:-1]) * np.diff(self.t)))
        ox = float(np.sum(0.5 * ((self.mdot_fuel * self.of)[1:] + (self.mdot_fuel * self.of)[:-1]) * np.diff(self.t)))
        return self.total_impulse / max((burnt + ox) * G0, 1e-9)


def _cstar(tc: float, m: float, g: float) -> float:
    r = R_U / m
    return math.sqrt(g * r * tc) / (g * math.sqrt((2.0 / (g + 1.0)) ** ((g + 1.0) / (g - 1.0))))


def _exit_mach(eps: float, g: float) -> float:
    lo, hi = 1.0001, 20.0
    for _ in range(80):
        m = 0.5 * (lo + hi)
        a = (1.0 / m) * ((2.0 / (g + 1.0)) * (1.0 + 0.5 * (g - 1.0) * m * m)) ** ((g + 1.0) / (2.0 * (g - 1.0)))
        if a < eps:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


def thrust_coefficient(g: float, eps: float, pc: float, pa: float) -> float:
    me = _exit_mach(eps, g)
    pe_pc = (1.0 + 0.5 * (g - 1.0) * me * me) ** (-g / (g - 1.0))
    term = 2.0 * g * g / (g - 1.0) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (g - 1.0)) * (1.0 - pe_pc ** ((g - 1.0) / g))
    return math.sqrt(term) + (pe_pc - pa / max(pc, 1.0)) * eps


def burn(m: HybridMotor, dt: float = 0.01, t_max: float = 300.0) -> HybridBurn:
    p = PAIRS[m.pair]
    at = math.pi * m.throat_diameter ** 2 / 4.0
    r = m.port_radius
    ox_left = m.ox_mass
    out = {k: [] for k in ("t", "r", "of", "mf", "pc", "f", "isp", "g", "rd")}
    t, impulse, burnt, end = 0.0, 0.0, 0.0, "time limit"
    total_ox = m.ox_mass
    while t < t_max:
        frac_used = 1.0 - ox_left / max(total_ox, 1e-12)
        mo = m.mdot_ox * (1.0 - m.blowdown * frac_used)
        g_ox = mo / (math.pi * r * r)
        rdot = p.a * g_ox ** p.n
        mf = p.rho_fuel * 2.0 * math.pi * r * m.length * rdot
        of = mo / max(mf, 1e-9)
        tc, mm, gam = p.gas(of)
        cs = _cstar(tc, mm, gam) * m.cstar_efficiency
        pc = (mo + mf) * cs / at
        cf = max(thrust_coefficient(gam, m.expansion_ratio, pc, m.ambient), 0.0)
        f = cf * pc * at
        isp = f / ((mo + mf) * G0)
        for k, v in (("t", t), ("r", r), ("of", of), ("mf", mf), ("pc", pc), ("f", f), ("isp", isp), ("g", g_ox),
                     ("rd", rdot)):
            out[k].append(v)
        step = min(dt, ox_left / max(mo, 1e-12))
        impulse += f * step
        burnt += mf * step
        r += rdot * step
        ox_left -= mo * step
        t += step
        if ox_left <= 1e-9:
            end = "oxidiser used up"
            break
        if r >= m.outer_radius:
            end = "fuel web burnt through"
            r = m.outer_radius
            break
    arr = {k: np.asarray(v) for k, v in out.items()}
    fuel_total = p.rho_fuel * math.pi * (m.outer_radius ** 2 - m.port_radius ** 2) * m.length
    # mixture ratio of the best Isp in the gas table, for the nozzle at the average chamber pressure
    pc_avg = float(np.mean(arr["pc"])) if len(arr["pc"]) else 1e6
    ofs = np.linspace(p.of[0], p.of[-1], 60)
    isp_of = [_cstar(*p.gas(o)) * thrust_coefficient(p.gas(o)[2], m.expansion_ratio, pc_avg, m.ambient) for o in ofs]
    return HybridBurn(arr["t"], arr["r"], arr["of"], arr["mf"], arr["pc"], arr["f"], arr["isp"], arr["g"], arr["rd"],
                      impulse, end, burnt, max(fuel_total - burnt, 0.0), float(ofs[int(np.argmax(isp_of))]))


def port_length_for_of(m: HybridMotor, target_of: float) -> float:
    """Grain length that gives ``target_of`` at ignition (O/F ∝ 1/L at a given port and flux)."""
    p = PAIRS[m.pair]
    g_ox = m.mdot_ox / (math.pi * m.port_radius ** 2)
    mf_per_len = p.rho_fuel * 2.0 * math.pi * m.port_radius * p.a * g_ox ** p.n
    return m.mdot_ox / (target_of * mf_per_len)


__all__ = ["HybridBurn", "HybridMotor", "HybridPair", "PAIRS", "burn", "port_length_for_of", "thrust_coefficient"]
