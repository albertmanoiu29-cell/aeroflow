"""Atmospheric entry: the trajectory of a capsule or entry body, its peak heating, g-load and heat-shield sizing.

* **Trajectory**: planar three-degree-of-freedom point mass over a spherical, non-rotating planet, with drag, lift
  (L/D and bank angle σ: the vertical lift is L cos σ) and gravity g0 (R/(R+h))².
* **Atmospheres**: Earth from the US Standard Atmosphere 1976 densities (log-interpolated, 0-150 km); Mars and
  Titan as exponential fits.
* **Heating** at the stagnation point: Sutton-Graves convective q = k √(ρ/Rn) V³ and, for fast Earth entries
  (> 9 km/s), Tauber-Sutton radiative heating.
* **Heat shield**: radiative-equilibrium surface temperature, ablator recession from the heat load and an effective
  heat of ablation, and the insulation thickness that keeps the bond line cool (semi-infinite conduction).
* **Check**: Allen & Eggers' ballistic entry gives the peak deceleration V_E² sin|γ_E| / (2 e H g0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import erfcinv

SIGMA = 5.670374419e-8
G0_EARTH = 9.80665


@dataclass(frozen=True)
class Planet:
    name: str
    radius: float            # m
    g0: float                # m/s²
    sutton_graves_k: float   # convective heating constant (SI)
    rho0: float = 0.0        # exponential model (unused for Earth)
    scale_height: float = 0.0
    radiative: bool = False  # Tauber-Sutton fit available (Earth)

    def density(self, h: float | np.ndarray) -> np.ndarray:
        h = np.asarray(h, float)
        if self.name == "Earth":
            return _earth_density(h)
        return self.rho0 * np.exp(-np.maximum(h, 0.0) / self.scale_height)

    @property
    def effective_scale_height(self) -> float:
        return 7200.0 if self.name == "Earth" else self.scale_height


# US Standard Atmosphere 1976 densities (kg/m³) at 0, 10, …, 150 km
_EARTH_H = np.arange(0.0, 151e3, 10e3)
_EARTH_RHO = np.array([1.225, 4.135e-1, 8.891e-2, 1.841e-2, 3.996e-3, 1.027e-3, 3.097e-4, 8.283e-5, 1.846e-5,
                       3.416e-6, 5.604e-7, 9.708e-8, 2.222e-8, 8.152e-9, 3.831e-9, 2.076e-9])
_EARTH_LOG = np.log(_EARTH_RHO)


def _earth_density(h: np.ndarray) -> np.ndarray:
    hc = np.clip(h, 0.0, 150e3)
    rho = np.exp(np.interp(hc, _EARTH_H, _EARTH_LOG))
    return np.where(h > 150e3, 2.076e-9 * np.exp(-(h - 150e3) / 25e3), rho)


PLANETS = {
    "Earth": Planet("Earth", 6371e3, 9.80665, 1.7415e-4, radiative=True),
    "Mars": Planet("Mars", 3389.5e3, 3.711, 1.9027e-4, 0.020, 11.1e3),
    "Titan": Planet("Titan", 2574.7e3, 1.352, 1.7407e-4, 5.4, 40e3),
}


@dataclass(frozen=True)
class Body:
    name: str
    diameter: float          # m
    mass: float              # kg
    cd: float
    lift_to_drag: float
    nose_radius: float       # m

    @property
    def area(self) -> float:
        return math.pi * self.diameter ** 2 / 4.0

    @property
    def ballistic_coefficient(self) -> float:
        return self.mass / (self.cd * self.area)


#: Presets matching the Supersonic Lab's blunt bodies (and a sphere), with typical sizes.
BODIES = {
    "Blunt capsule": Body("Blunt capsule", 3.9, 5500.0, 1.29, 0.30, 4.7),
    "Sphere-cone heat shield (70°)": Body("Sphere-cone heat shield (70°)", 4.5, 3300.0, 1.65, 0.0, 1.125),
    "Biconic entry body": Body("Biconic entry body", 2.0, 2500.0, 0.55, 1.0, 0.3),
    "Sphere": Body("Sphere", 1.0, 200.0, 0.92, 0.0, 0.5),
}


@dataclass
class EntryState:
    speed: float = 7800.0        # m/s at the entry interface
    flight_path: float = -1.5    # degrees (negative: descending)
    altitude: float = 122e3      # m (entry interface)
    bank: float = 0.0            # degrees (0: lift up)
    end_altitude: float = 10e3   # stop here (parachutes) …
    end_speed: float = 150.0     # … or at this speed


@dataclass
class Trajectory:
    t: np.ndarray
    speed: np.ndarray
    gamma: np.ndarray            # degrees
    altitude: np.ndarray
    downrange: np.ndarray
    density: np.ndarray
    q_conv: np.ndarray           # W/m²
    q_rad: np.ndarray
    g_load: np.ndarray           # in Earth g
    dyn_pressure: np.ndarray     # Pa
    mach: np.ndarray
    outcome: str
    notes: list[str] = field(default_factory=list)

    @property
    def q_total(self) -> np.ndarray:
        return self.q_conv + self.q_rad

    @property
    def heat_load(self) -> float:
        """Integrated stagnation-point heat load, J/m²."""
        y = self.q_total
        return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(self.t)))

    def peak(self, arr: np.ndarray) -> tuple[float, int]:
        i = int(np.argmax(arr))
        return float(arr[i]), i


def tauber_sutton(rho: np.ndarray, v: np.ndarray, rn: float) -> np.ndarray:
    """Earth radiative stagnation heating (W/m²), Tauber & Sutton (1991), valid for about 9-16 km/s."""
    vt = np.array([9000, 9250, 9500, 9750, 10000, 10250, 10500, 10750, 11000, 11500, 12000, 12500, 13000, 13500,
                   14000, 14500, 15000, 15500, 16000], float)
    ft = np.array([1.5, 4.3, 9.7, 19.5, 35, 55, 81, 115, 151, 238, 359, 495, 660, 850, 1065, 1313, 1550, 1780, 2040],
                  float)
    rho = np.maximum(np.asarray(rho, float), 1e-12)
    v = np.asarray(v, float)
    f = np.interp(v, vt, ft, left=0.0, right=ft[-1])
    a = np.minimum(1.072e6 * np.maximum(v, 1.0) ** -1.88 * rho ** -0.325, 1.0)
    a = np.minimum(a, 0.5 if rn > 1.0 else 0.6)     # the fit's upper bounds for large nose radii
    q = 4.736e4 * rn ** a * rho ** 1.22 * f          # W/cm²
    return np.where(v >= 9000.0, q * 1e4, 0.0)


def simulate(planet: Planet, body: Body, st: EntryState, max_time: float = 4000.0) -> Trajectory:
    R, g0 = planet.radius, planet.g0
    beta = body.ballistic_coefficient
    ld = body.lift_to_drag * math.cos(math.radians(st.bank))

    def rhs(_t, y):
        v, gam, h, _s = y
        rho = float(planet.density(h))
        g = g0 * (R / (R + h)) ** 2
        d_acc = 0.5 * rho * v * v / beta
        dv = -d_acc - g * math.sin(gam)
        dg = (d_acc * ld - (g - v * v / (R + h)) * math.cos(gam)) / max(v, 1.0)
        return [dv, dg, v * math.sin(gam), v * math.cos(gam) * R / (R + h)]

    def ground(_t, y):
        return y[2] - st.end_altitude

    def slow(_t, y):
        return y[0] - st.end_speed

    def skip(_t, y):
        return y[2] - (st.altitude + 5e3)

    for ev in (ground, slow, skip):
        ev.terminal = True
    ground.direction = -1
    slow.direction = -1
    skip.direction = 1
    sol = solve_ivp(rhs, (0.0, max_time), [st.speed, math.radians(st.flight_path), st.altitude, 0.0],
                    events=(ground, slow, skip), max_step=1.0, rtol=1e-8, atol=1e-6, dense_output=False)
    t = sol.t
    v, gam, h, s = sol.y
    rho = planet.density(h)
    qc = planet.sutton_graves_k * np.sqrt(rho / body.nose_radius) * v ** 3
    qr = tauber_sutton(rho, v, body.nose_radius) if planet.radiative else np.zeros_like(v)
    d_acc = 0.5 * rho * v * v / beta
    g_load = d_acc * math.sqrt(1.0 + body.lift_to_drag ** 2) / G0_EARTH
    a_sound = _speed_of_sound(planet, h)
    if sol.t_events[2].size:
        outcome = "skipped out of the atmosphere (entry too shallow)"
    elif sol.t_events[0].size:
        outcome = f"reached {st.end_altitude / 1e3:.0f} km"
    elif sol.t_events[1].size:
        outcome = f"slowed to {st.end_speed:.0f} m/s"
    else:
        outcome = "time limit"
    tr = Trajectory(t, v, np.degrees(gam), h, s, rho, qc, qr, g_load, 0.5 * rho * v * v, v / a_sound, outcome)
    if planet.radiative and float(np.max(v)) > 16000:
        tr.notes.append("speed above 16 km/s: the radiative-heating fit is extrapolated")
    return tr


def _speed_of_sound(planet: Planet, h: np.ndarray) -> np.ndarray:
    if planet.name == "Earth":
        from config.settings import isa_atmosphere

        return np.array([isa_atmosphere(float(min(max(x, 0.0), 86e3))).speed_of_sound for x in h])
    gamma_r_t = {"Mars": 1.29 * 191.0 * 210.0, "Titan": 1.4 * 297.0 * 94.0}.get(planet.name, 1.4 * 287.0 * 250.0)
    return np.full_like(np.asarray(h, float), math.sqrt(gamma_r_t))


def allen_eggers_peak_g(planet: Planet, speed: float, gamma_deg: float) -> float:
    """Peak deceleration of a ballistic entry (in Earth g), Allen & Eggers."""
    return speed ** 2 * math.sin(abs(math.radians(gamma_deg))) / (2.0 * math.e * planet.effective_scale_height) \
        / G0_EARTH


def corridor(planet: Planet, body: Body, st: EntryState, g_limit: float = 10.0,
             angles: np.ndarray | None = None) -> tuple[float, float]:
    """Entry corridor: (shallowest angle that does not skip out, steepest angle within ``g_limit``)."""
    angles = np.linspace(-0.3, -20.0, 60) if angles is None else np.asarray(angles, float)

    def fly(a: float) -> tuple[bool, float]:
        tr = simulate(planet, body, EntryState(st.speed, float(a), st.altitude, st.bank, st.end_altitude,
                                               st.end_speed), 3000.0)
        return not tr.outcome.startswith("skipped"), float(np.max(tr.g_load))

    def bisect(lo: float, hi: float, good_hi: bool, test) -> float:
        """Refine the boundary between ``lo`` and ``hi`` (``test`` is True on the ``hi`` side when good_hi)."""
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if test(mid) == good_hi:
                hi = mid
            else:
                lo = mid
        return hi

    results = [(float(a), *fly(float(a))) for a in angles]
    shallow, steep = math.nan, math.nan
    for k, (a, ok, g) in enumerate(results):
        if ok and not math.isfinite(shallow):
            shallow = a if k == 0 else bisect(results[k - 1][0], a, True, lambda x: fly(x)[0])
        if ok and g <= g_limit:
            steep = a
            nxt = results[k + 1] if k + 1 < len(results) else None
            if nxt is not None and nxt[2] > g_limit:
                steep = bisect(nxt[0], a, True, lambda x: fly(x)[1] <= g_limit)
    return shallow, steep


# -- heat shield ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Ablator:
    name: str
    density: float           # kg/m³
    heat_of_ablation: float  # effective, J/kg
    conductivity: float      # W/(m·K) (charred/virgin average)
    heat_capacity: float     # J/(kg·K)
    emissivity: float = 0.85
    max_flux: float = 0.0    # W/m² rated (0: unknown)


ABLATORS = {
    "PICA": Ablator("PICA", 270.0, 30e6, 0.25, 1600.0, 0.9, 15e6),
    "Avcoat": Ablator("Avcoat", 513.0, 35e6, 0.40, 1500.0, 0.9, 10e6),
    "SLA-561V": Ablator("SLA-561V", 256.0, 17e6, 0.06, 1200.0, 0.85, 1.2e6),
    "Carbon phenolic": Ablator("Carbon phenolic", 1450.0, 50e6, 1.2, 1300.0, 0.85, 300e6),
}


@dataclass
class ShieldSizing:
    t_surface_peak: float    # K, radiative equilibrium at the peak heat flux
    recession: float         # m of ablator burnt away
    insulation: float        # m to keep the bond line below its limit
    total: float             # m, with the margin
    areal_mass: float        # kg/m²
    over_rating: bool


def size_shield(tr: Trajectory, ab: Ablator, bondline_limit: float = 523.0, initial: float = 293.0,
                soak: float = 600.0, margin: float = 1.3) -> ShieldSizing:
    q_peak = float(np.max(tr.q_total))
    t_surf = (q_peak / (ab.emissivity * SIGMA)) ** 0.25
    # the part of the heat load not re-radiated is absorbed by ablation
    t_s = (np.maximum(tr.q_total, 0.0) / (ab.emissivity * SIGMA)) ** 0.25
    absorbed = np.maximum(tr.q_total - ab.emissivity * SIGMA * np.minimum(t_s, 3000.0) ** 4, 0.0)
    q_abl = float(np.sum(0.5 * (absorbed[1:] + absorbed[:-1]) * np.diff(tr.t))) + 0.15 * tr.heat_load
    recession = q_abl / (ab.density * ab.heat_of_ablation)
    alpha = ab.conductivity / (ab.density * ab.heat_capacity)
    duration = float(tr.t[-1] - tr.t[0]) + soak
    ratio = (bondline_limit - initial) / max(min(t_surf, 3000.0) - initial, 1.0)
    ratio = min(max(ratio, 1e-6), 0.999)
    insul = 2.0 * math.sqrt(alpha * duration) * float(erfcinv(ratio))
    total = (recession + insul) * margin
    return ShieldSizing(t_surf, recession, insul, total, total * ab.density, ab.max_flux > 0 and q_peak > ab.max_flux)


__all__ = ["ABLATORS", "Ablator", "BODIES", "Body", "EntryState", "PLANETS", "Planet", "ShieldSizing", "Trajectory",
           "allen_eggers_peak_g", "corridor", "simulate", "size_shield", "tauber_sutton"]
