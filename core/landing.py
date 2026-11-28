"""Propulsive landing of a rocket stage: the "suicide burn" (hoverslam).

The stage falls vertically with drag; at the ignition altitude the engine lights at a fixed throttle and the speed
must reach zero exactly at the ground. The ignition altitude is found by bisection on a simulated descent (drag,
gravity, mass falling as the propellant burns). Reported: when to light, how long the burn is, the propellant and
Δv it takes (with its gravity loss), the peak deceleration, and whether the engine can hover at all (a single
engine that cannot throttle below the weight of the empty stage must time the burn exactly).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from core.trajectory import atmosphere

G0 = 9.80665


@dataclass
class Lander:
    dry_mass: float = 25000.0        # kg (empty stage with legs)
    propellant: float = 15000.0      # kg left for landing
    thrust: float = 845e3            # N per engine at full throttle (sea level)
    isp: float = 282.0               # s at sea level
    engines: int = 1
    throttle: float = 0.70           # landing throttle
    min_throttle: float = 0.40
    cd: float = 1.0                  # tail-first drag coefficient
    diameter: float = 3.7            # m


@dataclass
class LandingBurn:
    ignition_altitude: float         # m
    burn_time: float                 # s
    propellant_used: float           # kg
    delta_v: float                   # m/s spent by the engine
    gravity_loss: float              # m/s of it lost to gravity
    peak_g: float                    # deceleration, Earth g
    touchdown_speed: float           # m/s (≈ 0 when solved)
    can_hover: bool                  # minimum thrust below the weight at touchdown
    hover_twr: float                 # thrust-to-weight at the minimum throttle, empty
    enough_propellant: bool
    t: np.ndarray
    altitude: np.ndarray
    speed: np.ndarray                # positive downwards
    accel_g: np.ndarray
    terminal_speed: float            # free-fall terminal speed at the start altitude


def terminal_speed(ld: Lander, mass: float, altitude: float) -> float:
    rho = atmosphere(altitude)[0]
    area = math.pi * ld.diameter ** 2 / 4.0
    return math.sqrt(2.0 * mass * G0 / max(rho * ld.cd * area, 1e-12))


def descend(ld: Lander, h0: float, v0: float, h_ign: float, dt: float = 0.02) -> LandingBurn:
    """Fall from (h0, v0 downwards), light at h_ign, burn until the speed is zero or the ground is reached."""
    area = math.pi * ld.diameter ** 2 / 4.0
    f_full = ld.thrust * ld.engines
    md_full = f_full / (ld.isp * G0)
    h, v, mp, t = h0, v0, ld.propellant, 0.0
    burning = False
    used = dv = g_loss = 0.0
    t_ign = None
    rows = []
    peak = 0.0
    while h > 0.0 and t < 2000.0:
        rho = atmosphere(max(h, 0.0))[0]
        m = ld.dry_mass + mp
        drag = 0.5 * rho * v * abs(v) * ld.cd * area
        if not burning and h <= h_ign + 1e-9:
            burning, t_ign = True, t
        f = f_full * ld.throttle if burning and mp > 0.0 else 0.0
        a_up = (f + drag) / m - G0                       # upward acceleration (v is positive downwards)
        rows.append((t, h, v, (f + drag) / (m * G0)))
        peak = max(peak, (f + drag) / (m * G0))
        step = dt
        if not burning and v > 0.0 and h - v * dt < h_ign:
            step = max((h - h_ign) / v, 1e-6)            # land the step exactly on the ignition altitude
        if f > 0.0:
            md = md_full * ld.throttle
            used += md * step
            mp = max(mp - md * step, 0.0)
            dv += f / m * step
            g_loss += G0 * step
        v_new = v - a_up * step
        if burning and v_new <= 0.0:                     # stopped (hovering point) above the ground
            frac = v / max(v - v_new, 1e-12)
            h -= 0.5 * v * frac * step
            v = 0.0
            t += frac * step
            rows.append((t, h, 0.0, (f + drag) / (m * G0)))
            break
        h_new = h - 0.5 * (v + v_new) * step
        if h_new <= 0.0:                                 # touchdown inside this step: speed at the ground
            frac = h / max(h - h_new, 1e-12)
            v = v + (v_new - v) * frac
            t += frac * step
            h = 0.0
            rows.append((t, 0.0, v, (f + drag) / (m * G0)))
            break
        h, v = h_new, v_new
        t += step
    a = np.asarray(rows)
    m_empty = ld.dry_mass
    hover = ld.thrust * ld.engines * ld.min_throttle / (m_empty * G0)
    return LandingBurn(h_ign, (t - t_ign) if t_ign is not None else 0.0, used, dv, g_loss, peak,
                       v if h <= 0.0 else -h, hover < 1.0, hover, used < ld.propellant - 1e-6, a[:, 0], a[:, 1],
                       a[:, 2], a[:, 3], terminal_speed(ld, ld.dry_mass + ld.propellant, h0))


def suicide_burn(ld: Lander, h0: float = 5000.0, v0: float = 0.0) -> LandingBurn:
    """Ignition altitude for a zero-speed touchdown (bisection on the ignition altitude)."""
    if v0 <= 0.0:
        v0 = terminal_speed(ld, ld.dry_mass + ld.propellant, h0)
    lo, hi = 0.0, h0
    best = descend(ld, h0, v0, hi)
    if best.touchdown_speed > 0.0:                        # even lighting at once does not stop it
        return best
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        r = descend(ld, h0, v0, mid)
        # touchdown_speed > 0: still falling at the ground (lit too late); < 0: stopped above it (too early)
        if r.touchdown_speed > 0.0:
            lo = mid
        else:
            hi = mid
            best = r
        if hi - lo < 0.05:
            break
    return descend(ld, h0, v0, hi)


__all__ = ["Lander", "LandingBurn", "descend", "suicide_burn", "terminal_speed"]
