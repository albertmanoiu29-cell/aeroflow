"""Centrifugal compressors, radial turbines and turbocharger matching (one-dimensional, meanline).

* **Compressor** (Dixon & Hall, *Fluid Mechanics and Thermodynamics of Turbomachinery*, ch. 7): impeller tip
  speed U2 = π D2 n; meridional velocity Cm2 = ṁ / (ρ2 π D2 b2); slip factor σ = 1 − √cos β2b / Z^0.7
  (Wiesner); work Δh0 = U2 Cθ2 with Cθ2 = σ U2 − Cm2 tan β2b; pressure ratio
  PR = (1 + η Δh0 / (cp T01))^(γ/(γ−1)). Efficiency falls parabolically away from the design flow coefficient.
  The **surge** line joins the peaks of the speed lines (where dPR/dṁ = 0); **choke** is the mass flow at which
  the inducer throat reaches Mach 1.
* **Turbine** (radial inflow): power ṁt cp,e T03 ηt (1 − ER^−(γe−1)/γe); swallowing capacity from a nozzle
  equation through the turbine's effective area.
* **Matching**: the shaft speed at which turbine power × mechanical efficiency equals compressor power gives the
  boost pressure for an engine's air flow and exhaust temperature.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

CP_AIR, GAMMA_AIR, R_AIR = 1005.0, 1.4, 287.05
CP_EXH, GAMMA_EXH = 1150.0, 1.33


@dataclass(frozen=True)
class Compressor:
    d2: float = 0.050                    # impeller tip diameter, m
    b2_ratio: float = 0.08               # exit blade height / D2
    blades: int = 12
    backsweep_deg: float = 30.0
    eta_peak: float = 0.78
    phi_design: float = 0.095            # design flow coefficient ṁ / (ρ01 U2 D2²)
    d1_tip_ratio: float = 0.72           # inducer tip / D2
    d1_hub_ratio: float = 0.25

    @property
    def slip(self) -> float:
        return 1.0 - math.sqrt(math.cos(math.radians(self.backsweep_deg))) / self.blades ** 0.7

    @property
    def inducer_area(self) -> float:
        return math.pi / 4 * self.d2 ** 2 * (self.d1_tip_ratio ** 2 - self.d1_hub_ratio ** 2)


@dataclass
class CompressorPoint:
    pressure_ratio: float
    efficiency: float
    work: float                          # J/kg
    power: float                         # W
    tip_speed: float
    t02: float


def compressor_point(c: Compressor, mdot: float, rpm: float, t01: float = 293.15, p01: float = 101325.0) -> CompressorPoint:
    u2 = math.pi * c.d2 * rpm / 60.0
    rho01 = p01 / (R_AIR * t01)
    phi = mdot / (rho01 * max(u2, 1e-6) * c.d2 ** 2)
    eta = max(c.eta_peak * (1.0 - 1.5 * (phi / c.phi_design - 1.0) ** 2), 0.3)   # broad island, as on real maps
    # outlet density from a first guess of the pressure ratio (two passes are enough)
    rho2 = rho01
    pr = 1.0
    for _ in range(3):
        cm2 = mdot / (rho2 * math.pi * c.d2 * c.b2_ratio * c.d2)
        ctheta = c.slip * u2 - cm2 * math.tan(math.radians(c.backsweep_deg))
        work = max(u2 * ctheta, 0.0)
        pr = (1.0 + eta * work / (CP_AIR * t01)) ** (GAMMA_AIR / (GAMMA_AIR - 1.0))
        t2 = t01 + work / CP_AIR
        rho2 = p01 * pr / (R_AIR * t2) * 0.9
    return CompressorPoint(pr, eta, work, mdot * work, u2, t01 + work / CP_AIR)


def choke_flow(c: Compressor, rpm: float, t01: float = 293.15, p01: float = 101325.0) -> float:
    """Mass flow at which the inducer throat (90 % of its annulus) reaches Mach 1 (relative-frame effects ignored)."""
    g = GAMMA_AIR
    a_star = 0.9 * c.inducer_area
    return a_star * p01 / math.sqrt(R_AIR * t01) * math.sqrt(g) * (2 / (g + 1)) ** ((g + 1) / (2 * (g - 1)))


@dataclass
class CompressorMap:
    speeds_rpm: np.ndarray
    lines: list                          # per speed: (mass flows, pressure ratios, efficiencies)
    surge: tuple                         # (mass flows, pressure ratios)
    choke: tuple


def compressor_map(c: Compressor, rpm_max: float, t01: float = 293.15, p01: float = 101325.0) -> CompressorMap:
    speeds = rpm_max * np.array([0.4, 0.55, 0.7, 0.85, 1.0])
    m_choke = choke_flow(c, rpm_max, t01, p01)
    lines, surge_m, surge_pr, choke_m, choke_pr = [], [], [], [], []
    for n in speeds:
        u2 = math.pi * c.d2 * n / 60.0
        rho01 = p01 / (R_AIR * t01)
        m_design = c.phi_design * rho01 * u2 * c.d2 ** 2
        ms = np.linspace(0.3 * m_design, min(1.6 * m_design, m_choke), 50)
        pts = [compressor_point(c, m, n, t01, p01) for m in ms]
        pr = np.array([p.pressure_ratio for p in pts])
        eta = np.array([p.efficiency for p in pts])
        k = int(np.argmax(pr))                       # surge: the peak of the speed line
        lines.append((ms[k:], pr[k:], eta[k:]))
        surge_m.append(ms[k])
        surge_pr.append(pr[k])
        choke_m.append(ms[-1])
        choke_pr.append(pr[-1])
    return CompressorMap(speeds, lines, (np.array(surge_m), np.array(surge_pr)), (np.array(choke_m), np.array(choke_pr)))


@dataclass(frozen=True)
class Turbine:
    eta: float = 0.70
    effective_area: float = 6.5e-4       # m², the turbine's swallowing area (A/R-like)
    mech_efficiency: float = 0.95


def turbine_power(t: Turbine, mdot: float, t03: float, expansion_ratio: float) -> float:
    g = GAMMA_EXH
    return mdot * CP_EXH * t03 * t.eta * (1.0 - expansion_ratio ** (-(g - 1) / g))


def turbine_flow(t: Turbine, expansion_ratio: float, t03: float, p4: float = 101325.0) -> float:
    """Mass flow the turbine swallows at this expansion ratio (nozzle equation, choked above ER ≈ 1.85)."""
    g = GAMMA_EXH
    r = 287.0
    p03 = expansion_ratio * p4
    pr = max(1.0 / expansion_ratio, (2 / (g + 1)) ** (g / (g - 1)))
    return t.effective_area * p03 / math.sqrt(r * t03) * math.sqrt(2 * g / (g - 1) * (pr ** (2 / g) - pr ** ((g + 1) / g)))


@dataclass
class MatchResult:
    rpm: float
    boost_ratio: float                   # compressor pressure ratio
    boost_kpa: float                     # gauge boost pressure, kPa
    expansion_ratio: float
    compressor_power: float              # W
    turbine_power: float
    compressor_eff: float
    outlet_temp: float                   # K, after the compressor (before an intercooler)
    surge_margin: float                  # (ṁ − ṁ_surge) / ṁ_surge at this speed
    choked: bool


def match(c: Compressor, t: Turbine, air_flow: float, exhaust_temp: float, fuel_air_ratio: float = 1 / 14.7,
          t01: float = 293.15, p01: float = 101325.0, wastegate: float = 0.0, rpm_max: float = 250000.0) -> MatchResult:
    """Steady turbocharger operating point for an engine's air flow: the exhaust (air + fuel, minus the wastegate
    share) flows through the turbine at the expansion ratio it needs to swallow it; the shaft speeds up until the
    compressor absorbs the turbine's power."""
    m_exh = air_flow * (1.0 + fuel_air_ratio) * (1.0 - min(max(wastegate, 0.0), 0.95))
    er = brentq(lambda e: turbine_flow(t, e, exhaust_temp) - m_exh, 1.0001, 20.0) if m_exh > 0 else 1.0
    p_turb = turbine_power(t, m_exh, exhaust_temp, er) * t.mech_efficiency

    def balance(n: float) -> float:
        return compressor_point(c, air_flow, n, t01, p01).power - p_turb

    lo, hi = 1000.0, rpm_max
    if balance(hi) < 0:
        n = hi
    else:
        n = brentq(balance, lo, hi)
    cp = compressor_point(c, air_flow, n, t01, p01)
    u2 = math.pi * c.d2 * n / 60.0
    rho01 = p01 / (R_AIR * t01)
    ms = np.linspace(0.3, 1.6, 60) * c.phi_design * rho01 * u2 * c.d2 ** 2
    prs = [compressor_point(c, m, n, t01, p01).pressure_ratio for m in ms]
    m_surge = float(ms[int(np.argmax(prs))])
    return MatchResult(n, cp.pressure_ratio, (cp.pressure_ratio - 1.0) * p01 / 1e3, er, cp.power, p_turb,
                       cp.efficiency, cp.t02, (air_flow - m_surge) / m_surge, air_flow >= choke_flow(c, n, t01, p01))


def velocity_triangle(c: Compressor, mdot: float, rpm: float, t01: float = 293.15, p01: float = 101325.0):
    """Impeller exit vectors (in the plane: θ along x, meridional along y): U2, C2 and W2 = C2 − U2."""
    u2 = math.pi * c.d2 * rpm / 60.0
    pt = compressor_point(c, mdot, rpm, t01, p01)
    rho2 = p01 * pt.pressure_ratio / (R_AIR * pt.t02)
    cm2 = mdot / (rho2 * math.pi * c.d2 * c.b2_ratio * c.d2)
    ct = c.slip * u2 - cm2 * math.tan(math.radians(c.backsweep_deg))
    return {"U": (u2, 0.0), "C": (ct, cm2), "W": (ct - u2, cm2)}
