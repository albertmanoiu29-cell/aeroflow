"""Horizontal-axis wind turbines by blade-element momentum theory: the power coefficient against tip-speed
ratio, the power curve between cut-in and cut-out, and the annual energy from a Weibull wind distribution.

The blade is the Betz-optimum design for a design tip-speed ratio λd and section lift coefficient (Burton et al.,
*Wind Energy Handbook*): inflow angle φ = ⅔ atan(1 / λr), chord c = 8π r (1 − cos φ) / (B CL,d), twist
θ = φ − α_d. The analysis iterates on the axial and tangential induction (a, a′) with Prandtl's tip and hub
losses and Buhl's correction of Glauert's empirical high-thrust branch (a > 0.4). Sections use the propeller
BEM's generic cambered-airfoil model (:func:`core.bem._airfoil`). Above rated wind the blades pitch to hold the
rated power (ideal control); below it the rotor runs at the design tip-speed ratio up to the tip-speed limit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from core.bem import _airfoil

BETZ = 16.0 / 27.0


@dataclass(frozen=True)
class Turbine:
    diameter: float = 80.0              # m
    blades: int = 3
    tsr_design: float = 7.0
    cl_design: float = 0.9
    camber: float = 0.04
    hub_ratio: float = 0.05             # hub radius / tip radius
    pitch_deg: float = 0.0              # collective pitch added to the twist
    rated_power: float = 2.0e6          # W (electrical)
    efficiency: float = 0.93            # drivetrain + generator
    cut_in: float = 3.5                 # m/s
    cut_out: float = 25.0
    max_tip_speed: float = 80.0         # m/s

    @property
    def radius(self) -> float:
        return 0.5 * self.diameter

    @property
    def area(self) -> float:
        return math.pi * self.radius ** 2

    def stations(self, n: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Radius (m), chord (m) and twist (rad) of the Betz-optimum blade."""
        rad = self.radius
        r = np.linspace(self.hub_ratio * rad, 0.99 * rad, n)
        lam_r = self.tsr_design * r / rad
        phi = 2.0 / 3.0 * np.arctan(1.0 / lam_r)
        chord = 8.0 * math.pi * r * (1.0 - np.cos(phi)) / (self.blades * self.cl_design)
        alpha_d = self.cl_design / (0.9 * 2.0 * math.pi) - math.radians(100.0 * self.camber)
        twist = phi - alpha_d
        return r, np.minimum(chord, 0.12 * self.diameter), twist


@dataclass
class RotorPoint:
    tsr: float
    cp: float
    ct: float
    power: float                         # W, aerodynamic
    thrust: float                        # N
    r: np.ndarray = field(repr=False)
    a: np.ndarray = field(repr=False)
    alpha_deg: np.ndarray = field(repr=False)
    dq_dr: np.ndarray = field(repr=False)


def solve(t: Turbine, wind: float, tsr: float, rho: float = 1.225, pitch_deg: float | None = None,
          n: int = 30) -> RotorPoint:
    """Rotor performance at wind speed ``wind`` and tip-speed ratio ``tsr``."""
    wind = max(wind, 0.1)
    rad = t.radius
    omega = tsr * wind / rad
    r, chord, twist = t.stations(n)
    theta = twist + math.radians(t.pitch_deg if pitch_deg is None else pitch_deg)
    b = t.blades
    sigma = b * chord / (2.0 * math.pi * r)
    r_hub = t.hub_ratio * rad
    a = np.full_like(r, 0.3)
    ap = np.zeros_like(r)
    for _ in range(300):
        phi = np.arctan2((1.0 - a) * wind, (1.0 + ap) * omega * r)
        alpha = phi - theta
        cl, cd = _airfoil(alpha, t.camber, 1.4)
        cn = cl * np.cos(phi) + cd * np.sin(phi)
        ct = cl * np.sin(phi) - cd * np.cos(phi)
        sphi = np.maximum(np.abs(np.sin(phi)), 1e-4)
        f_tip = 2 / math.pi * np.arccos(np.clip(np.exp(-b * (rad - r) / (2 * r * sphi)), 0, 1))
        f_hub = 2 / math.pi * np.arccos(np.clip(np.exp(-b * (r - r_hub) / (2 * r_hub * sphi)), 0, 1))
        f = np.maximum(f_tip * f_hub, 1e-4)
        ct_local = sigma * (1.0 - a) ** 2 * cn / sphi ** 2
        a_mom = 1.0 / (4.0 * f * sphi ** 2 / np.maximum(sigma * cn, 1e-9) + 1.0)
        # Buhl's empirical branch for heavily loaded annuli (continuous with momentum theory at a = 0.4)
        disc = np.maximum(ct_local * (50.0 - 36.0 * f) + 12.0 * f * (3.0 * f - 4.0), 0.0)
        a_buhl = (18.0 * f - 20.0 - 3.0 * np.sqrt(disc)) / (36.0 * f - 50.0)
        a_new = np.where(ct_local > 0.96 * f, a_buhl, a_mom)
        a_new = np.clip(a_new, -0.5, 0.95)
        ap_new = np.clip(1.0 / (4.0 * f * sphi * np.cos(phi) / np.where(np.abs(sigma * ct) > 1e-9, sigma * ct, 1e-9) - 1.0),
                         -0.5, 0.5)
        if np.max(np.abs(a_new - a)) < 1e-6 and np.max(np.abs(ap_new - ap)) < 1e-6:
            a, ap = a_new, ap_new
            break
        a = 0.6 * a + 0.4 * a_new
        ap = 0.6 * ap + 0.4 * ap_new
    phi = np.arctan2((1.0 - a) * wind, (1.0 + ap) * omega * r)
    alpha = phi - theta
    cl, cd = _airfoil(alpha, t.camber, 1.4)
    w2 = ((1.0 - a) * wind) ** 2 + ((1.0 + ap) * omega * r) ** 2
    dq = 0.5 * rho * w2 * b * chord * (cl * np.sin(phi) - cd * np.cos(phi)) * r
    dt = 0.5 * rho * w2 * b * chord * (cl * np.cos(phi) + cd * np.sin(phi))
    power = float(np.trapezoid(dq, r)) * omega
    thrust = float(np.trapezoid(dt, r))
    q_area = 0.5 * rho * t.area
    return RotorPoint(tsr, power / (q_area * wind ** 3), thrust / (q_area * wind ** 2), power, thrust, r, a,
                      np.degrees(alpha), dq)


def cp_curve(t: Turbine, rho: float = 1.225, tsr_max: float = 14.0, n: int = 40) -> dict[str, np.ndarray]:
    lams = np.linspace(1.0, tsr_max, n)
    pts = [solve(t, 10.0, lam, rho) for lam in lams]
    return {"tsr": lams, "cp": np.array([p.cp for p in pts]), "ct": np.array([p.ct for p in pts])}


def power_curve(t: Turbine, rho: float = 1.225, n: int = 60) -> dict[str, np.ndarray]:
    """Electrical power (W) and rotor speed (rpm) against wind speed, cut-in to cut-out."""
    winds = np.linspace(0.0, t.cut_out + 2.0, n)
    curve = cp_curve(t, rho)
    k = int(np.argmax(curve["cp"]))
    best_tsr = float(curve["tsr"][k])
    power, rpm = np.zeros(n), np.zeros(n)
    for i, v in enumerate(winds):
        if v < t.cut_in or v > t.cut_out:
            continue
        omega = min(best_tsr * v / t.radius, t.max_tip_speed / t.radius)
        p = solve(t, v, omega * t.radius / v, rho)
        power[i] = min(max(p.power, 0.0) * t.efficiency, t.rated_power)
        rpm[i] = omega * 60.0 / (2.0 * math.pi)
    return {"wind": winds, "power": power, "rpm": rpm, "best_tsr": np.array(best_tsr)}


def weibull_pdf(v: np.ndarray, mean: float, k: float = 2.0) -> np.ndarray:
    """Weibull probability density of the wind speed for a mean speed ``mean`` and shape ``k`` (2 = Rayleigh)."""
    c = mean / math.gamma(1.0 + 1.0 / k)
    v = np.maximum(v, 0.0)
    return (k / c) * (v / c) ** (k - 1.0) * np.exp(-((v / c) ** k))


def annual_energy(wind: np.ndarray, power: np.ndarray, mean: float, k: float = 2.0) -> tuple[float, float]:
    """Annual energy (Wh) and capacity factor for the power curve at a site with this wind distribution."""
    hours = 8766.0
    e = float(np.trapezoid(power * weibull_pdf(wind, mean, k), wind)) * hours
    rated = float(np.max(power)) if np.max(power) > 0 else 1.0
    return e, e / (rated * hours)
