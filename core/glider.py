"""Sailplane performance: the speed polar, MacCready speed-to-fly, cross-country speed and thermalling.

Polar from a parabolic drag polar CD = CD0 + CL² / (π e AR): sink w(V) = V CD / CL at CL = 2 W / (ρ V² S).
MacCready: for an expected climb rate m the best inter-thermal speed maximises the average speed
V_avg = V m / (m + w(V)) (the tangent to the polar from (0, m)); netto air motion is not modelled.
Thermalling: in a turn of bank φ the load factor is 1/cos φ, the circling speed (at CL = 0.9 CLmax) rises as
1/√cos φ and the radius is V² / (g tan φ); in a Gaussian thermal w(r) = w0 exp(−(r/R)²) the achieved climb is
w(r) − w_circle(φ), with its best bank angle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

G = 9.80665


@dataclass(frozen=True)
class Glider:
    mass: float = 450.0                  # kg
    wing_area: float = 10.5              # m²
    span: float = 18.0                   # m
    cd0: float = 0.0085
    oswald: float = 0.95
    cl_max: float = 1.4

    @property
    def aspect_ratio(self) -> float:
        return self.span ** 2 / self.wing_area


def sink(g: Glider, v: np.ndarray | float, rho: float = 1.225, load: float = 1.0) -> np.ndarray:
    v = np.maximum(np.asarray(v, float), 1e-3)
    cl = 2.0 * load * g.mass * G / (rho * v ** 2 * g.wing_area)
    cd = g.cd0 + cl ** 2 / (math.pi * g.oswald * g.aspect_ratio)
    return v * cd / cl


def stall_speed(g: Glider, rho: float = 1.225, load: float = 1.0) -> float:
    return math.sqrt(2.0 * load * g.mass * G / (rho * g.wing_area * g.cl_max))


@dataclass
class PolarPoints:
    v: np.ndarray
    w: np.ndarray
    best_ld: float
    v_best_ld: float
    min_sink: float
    v_min_sink: float


def polar(g: Glider, rho: float = 1.225, v_max: float = 75.0, n: int = 200) -> PolarPoints:
    v = np.linspace(stall_speed(g, rho) * 1.02, v_max, n)
    w = sink(g, v, rho)
    k = int(np.argmax(v / w))
    j = int(np.argmin(w))
    return PolarPoints(v, w, float(v[k] / w[k]), float(v[k]), float(w[j]), float(v[j]))


def speed_to_fly(g: Glider, climb: float, rho: float = 1.225) -> tuple[float, float]:
    """MacCready: (best inter-thermal speed, average cross-country speed) for an expected climb rate."""
    p = polar(g, rho)
    vavg = p.v * climb / (climb + p.w)
    k = int(np.argmax(vavg))
    return float(p.v[k]), float(vavg[k])


def thermal_climb(g: Glider, w0: float, radius: float, rho: float = 1.225) -> tuple[np.ndarray, np.ndarray, float]:
    """Achieved climb (m/s) against bank angle (deg) in a Gaussian thermal; and the best bank angle."""
    banks = np.linspace(10.0, 60.0, 51)
    climbs = []
    for b in banks:
        n = 1.0 / math.cos(math.radians(b))
        v = math.sqrt(2.0 * n * g.mass * G / (rho * g.wing_area * 0.9 * g.cl_max))
        r = v * v / (G * math.tan(math.radians(b)))
        climbs.append(w0 * math.exp(-(r / radius) ** 2) - float(sink(g, v, rho, n)))
    climbs = np.array(climbs)
    return banks, climbs, float(banks[int(np.argmax(climbs))])
