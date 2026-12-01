"""Helicopter and multicopter rotors: hover by blade-element momentum theory (BEMT), forward-flight power and
autorotation (Leishman, *Principles of Helicopter Aerodynamics*, ch. 2-5).

Hover: each annulus satisfies dCT = 4 F λ² r dr (momentum, Prandtl tip loss F) and dCT = ½ σ a (θ r² − λ r) dr
(blade element), giving the closed form λ(r) = σa/(16F) [√(1 + 32 F θ r / (σ a)) − 1], iterated on F. The
collective is found for the thrust that carries the weight. Power: induced ∫ λ dCT plus profile ½ σ ∫ cd r³ dr
with cd = cd0 + d₂ α².

Forward flight (level): induced power from Glauert's momentum theory with the induced-power factor κ,
profile power P₀ (1 + 4.65 μ²) and parasite power ½ ρ V³ f. Autorotation descends at the rate whose potential
energy release W·Vd equals the power required, so the minimum-power speed gives the smallest sink rate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

G = 9.80665


@dataclass(frozen=True)
class Rotor:
    radius: float = 5.0                 # m
    blades: int = 4
    chord: float = 0.3                  # m (rectangular blade)
    twist_deg: float = -8.0             # linear, root to tip
    tip_speed: float = 210.0            # m/s
    lift_slope: float = 5.73            # per radian
    cd0: float = 0.011
    d2: float = 1.0                     # cd = cd0 + d2 α²
    root_cutout: float = 0.15           # r/R

    @property
    def solidity(self) -> float:
        return self.blades * self.chord / (math.pi * self.radius)

    @property
    def area(self) -> float:
        return math.pi * self.radius ** 2


@dataclass
class HoverResult:
    thrust: float                       # N (one rotor)
    power: float                        # W (one rotor, aerodynamic)
    induced_power: float
    profile_power: float
    collective_deg: float
    ct: float
    cp: float
    figure_of_merit: float
    v_induced: float                    # m/s, mean
    disc_loading: float                 # N/m²
    r: np.ndarray = field(repr=False)
    inflow: np.ndarray = field(repr=False)
    dct_dr: np.ndarray = field(repr=False)
    alpha_deg: np.ndarray = field(repr=False)


def _bemt(rot: Rotor, theta0: float, n: int = 60):
    r = np.linspace(rot.root_cutout, 0.995, n)
    theta = theta0 + math.radians(rot.twist_deg) * (r - 0.75)
    sa = rot.solidity * rot.lift_slope
    f = np.ones_like(r)
    for _ in range(30):
        lam = sa / (16.0 * f) * (np.sqrt(np.maximum(1.0 + 32.0 * f * theta * r / sa, 0.0)) - 1.0)
        phi = np.maximum(lam / r, 1e-6)
        f = 2.0 / math.pi * np.arccos(np.clip(np.exp(-0.5 * rot.blades * (1.0 - r) / phi), 0.0, 1.0))
        f = np.maximum(f, 1e-3)
    alpha = theta - lam / r
    dct = 0.5 * sa * (theta * r ** 2 - lam * r)
    cd = rot.cd0 + rot.d2 * alpha ** 2
    ct = float(np.trapezoid(dct, r))
    cpi = float(np.trapezoid(lam * dct, r))
    cp0 = float(np.trapezoid(0.5 * rot.solidity * cd * r ** 3, r))
    return r, lam, dct, alpha, ct, cpi, cp0


def hover(rot: Rotor, thrust: float, rho: float = 1.225) -> HoverResult:
    """Hover at ``thrust`` newtons (per rotor): collective, power and figure of merit."""
    q = rho * rot.area * rot.tip_speed ** 2
    ct_req = max(thrust, 1e-6) / q
    lo, hi = math.radians(-2.0), math.radians(30.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _bemt(rot, mid)[4] < ct_req:
            lo = mid
        else:
            hi = mid
    theta0 = 0.5 * (lo + hi)
    r, lam, dct, alpha, ct, cpi, cp0 = _bemt(rot, theta0)
    cp = cpi + cp0
    p_scale = q * rot.tip_speed
    fm = ct ** 1.5 / math.sqrt(2.0) / cp if cp > 0 else 0.0
    return HoverResult(ct * q, cp * p_scale, cpi * p_scale, cp0 * p_scale, math.degrees(theta0), ct, cp, fm,
                       math.sqrt(max(thrust, 0.0) / (2.0 * rho * rot.area)), thrust / rot.area, r, lam, dct,
                       np.degrees(alpha))


@dataclass
class ForwardFlight:
    speed: np.ndarray                   # m/s
    induced: np.ndarray                 # W (all rotors)
    profile: np.ndarray
    parasite: np.ndarray
    total: np.ndarray
    v_min_power: float
    v_max_range: float
    autorotation_sink: float            # m/s at the minimum-power speed
    vertical_autorotation_sink: float   # m/s, vertical descent


def forward_flight(rot: Rotor, mass: float, rotors: int = 1, flat_plate_area: float = 1.0, rho: float = 1.225,
                   kappa: float = 1.15, v_max: float = 90.0, n: int = 80) -> ForwardFlight:
    weight = mass * G
    t_rotor = weight / max(rotors, 1)
    h = hover(rot, t_rotor, rho)
    vh = h.v_induced
    v = np.linspace(0.0, v_max, n)
    vi = np.sqrt(np.maximum((-v ** 2 + np.sqrt(v ** 4 + 4.0 * vh ** 4)) / 2.0, 0.0))     # Glauert, level flight
    mu = v / rot.tip_speed
    induced = kappa * weight * vi
    profile = rotors * h.profile_power * (1.0 + 4.65 * mu ** 2)
    parasite = 0.5 * rho * v ** 3 * flat_plate_area
    total = induced + profile + parasite
    k_min = int(np.argmin(total))
    with np.errstate(divide="ignore", invalid="ignore"):
        k_rng = int(np.nanargmin(np.where(v > 1.0, total / np.maximum(v, 1e-9), np.inf)))
    return ForwardFlight(v, induced, profile, parasite, total, float(v[k_min]), float(v[k_rng]),
                         # vertical: the ideal autorotation point of the measured inflow curve (≈ 1.71 vh, Leishman)
                         # plus the sink that pays for the profile power
                         float(total[k_min] / weight), float(1.71 * vh + rotors * h.profile_power / weight))
