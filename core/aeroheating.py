"""Aerodynamic heating of the airframe skin in steady high-speed flight (outside atmospheric entry).

* Recovery temperature Tr = T∞ (1 + r (γ−1)/2 M²), recovery factor r = Pr^½ (laminar) or Pr^⅓ (turbulent).
* Heat-transfer coefficient on a flat plate (or a wing / fuselage surface at distance x from its leading edge) by
  Eckert's reference-temperature method: T* = T∞ (1 + 0.032 M² + 0.58 (Tw/T∞ − 1)), properties at T*,
  St* = 0.332 Re*⁻½ Pr*⁻⅔ (laminar) or ½ · 0.0592 Re*⁻⅕ Pr*⁻⅔ (turbulent); h = St* ρ* u cp.
* Radiation-equilibrium skin temperature: h (Tr − Tw) = ε σ Tw⁴ (an insulated skin; the upper limit of a
  thin metal skin after a long cruise), and the heat flux into a skin held at a chosen temperature.
* A stagnation point (nose, leading edge) with Fay-Riddell in its simple Sutton-Graves form
  q = 1.7415e-4 √(ρ / Rn) V³ for comparison.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

SIGMA = 5.670374e-8
GAMMA = 1.4
CP = 1005.0
PR = 0.71
R_AIR = 287.05


def _mu(t: float) -> float:
    return 1.458e-6 * t ** 1.5 / (t + 110.4)


def recovery_temperature(t_inf: float, mach: float, turbulent: bool = True) -> float:
    r = PR ** (1.0 / 3.0) if turbulent else math.sqrt(PR)
    return t_inf * (1.0 + r * 0.5 * (GAMMA - 1.0) * mach ** 2)


def heat_transfer_coefficient(t_inf: float, p_inf: float, mach: float, x: float, t_wall: float,
                              turbulent: bool = True) -> float:
    """W/(m² K) at distance ``x`` (m) from the leading edge."""
    u = mach * math.sqrt(GAMMA * R_AIR * t_inf)
    t_ref = t_inf * (1.0 + 0.032 * mach ** 2 + 0.58 * (t_wall / t_inf - 1.0))
    rho_ref = p_inf / (R_AIR * t_ref)
    re = rho_ref * u * max(x, 1e-4) / _mu(t_ref)
    st = (0.5 * 0.0592 * re ** -0.2 if turbulent else 0.332 * re ** -0.5) * PR ** (-2.0 / 3.0)
    return st * rho_ref * u * CP


@dataclass
class SkinPoint:
    recovery_k: float
    equilibrium_k: float                 # radiation-equilibrium wall temperature
    h: float                             # W/(m² K) at the equilibrium wall temperature
    q_cold_wall: float                   # W/m² into a wall held at t_cold
    q_stagnation: float                  # W/m² at a nose of radius rn (cold wall)


def skin(t_inf: float, p_inf: float, mach: float, x: float, emissivity: float = 0.8, turbulent: bool = True,
         t_cold: float = 300.0, nose_radius: float = 0.1) -> SkinPoint:
    tr = recovery_temperature(t_inf, mach, turbulent)
    eps = max(emissivity, 1e-3)

    def balance(tw: float) -> float:
        return heat_transfer_coefficient(t_inf, p_inf, mach, x, tw, turbulent) * (tr - tw) - eps * SIGMA * tw ** 4

    tw = brentq(balance, 1.0, tr) if tr > 1.0 else tr
    q_cold = heat_transfer_coefficient(t_inf, p_inf, mach, x, t_cold, turbulent) * (tr - t_cold)
    rho = p_inf / (R_AIR * t_inf)
    v = mach * math.sqrt(GAMMA * R_AIR * t_inf)
    q_stag = 1.7415e-4 * math.sqrt(rho / max(nose_radius, 1e-4)) * v ** 3 * max(1.0 - t_cold / max(tr, 1.0), 0.0)
    return SkinPoint(tr, tw, heat_transfer_coefficient(t_inf, p_inf, mach, x, tw, turbulent), q_cold, q_stag)


def along_surface(t_inf: float, p_inf: float, mach: float, length: float, emissivity: float = 0.8,
                  turbulent: bool = True, n: int = 40) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(0.02 * length, length, n)
    return xs, np.array([skin(t_inf, p_inf, mach, x, emissivity, turbulent).equilibrium_k for x in xs])
