"""Propeller-wing interaction: how a propeller's slipstream changes the lift and drag of the wing behind it.

Propeller (actuator disk, momentum theory): the thrust T accelerates the stream through the disk by v/2 and far
behind it by v = -V + √(V² + 2T/(ρA)); at a distance x behind the disk the speed-up is (v/2)(1 + x/√(R² + x²)) and
the slipstream has contracted by continuity. The torque leaves a swirl, ω_s = 2Q / (π ρ (V + v/2) R⁴) (rising as the slipstream contracts), that raises
the angle of attack on the side where the blades go up and lowers it on the other.

Wing (Weissinger's vortex lattice: one horseshoe vortex per strip at the quarter chord, flow tangency at the three-
quarter chord): each strip sees its own onset speed V(y) and angle α(y); the lift per span is ρ V(y) Γ(y) (Kutta-
Joukowski with the local speed, as in Veldhuis' propeller-wing studies). The clean wing is solved the same way for
comparison.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

DEG = math.pi / 180.0


@dataclass
class Propeller:
    y: float = 2.0                # spanwise position of the hub, m (mirrored on the other wing)
    diameter: float = 1.9         # m
    thrust: float = 2500.0        # N
    power: float = 150e3          # W shaft power (for the swirl)
    rpm: float = 2400.0
    x_ahead: float = 1.0          # disk ahead of the wing's quarter chord, m
    inboard_up: bool = True       # blades go up on the inboard side (the swirl raises α inboard)

    @property
    def radius(self) -> float:
        return 0.5 * self.diameter

    @property
    def area(self) -> float:
        return math.pi * self.radius ** 2


@dataclass
class Slipstream:
    v_far: float                  # far-wake axial speed increase, m/s
    v_wing: float                 # axial speed increase at the wing, m/s
    radius_wing: float            # slipstream radius at the wing, m
    swirl_rate: float             # ω_s at the wing, rad/s
    efficiency: float             # ideal (Froude) propulsive efficiency
    thrust_coefficient: float     # T / (ρ V² A)


def slipstream(p: Propeller, speed: float, rho: float) -> Slipstream:
    a = p.area
    v = -speed + math.sqrt(speed * speed + 2.0 * p.thrust / (rho * a))
    x = p.x_ahead
    k = 1.0 + x / math.sqrt(p.radius ** 2 + x * x)
    v_w = 0.5 * v * k
    r_w = p.radius * math.sqrt((speed + 0.5 * v) / max(speed + v_w, 1e-9))
    omega = 2.0 * math.pi * p.rpm / 60.0
    q = p.power / max(omega, 1e-9)
    # angular momentum is kept downstream: the swirl rate only rises as the slipstream contracts
    w_s = 2.0 * q / (math.pi * rho * (speed + 0.5 * v) * p.radius ** 4) * (p.radius / r_w) ** 2
    eta = 2.0 / (1.0 + math.sqrt(1.0 + 2.0 * p.thrust / (rho * a * speed * speed)))
    return Slipstream(v, v_w, r_w, w_s, eta, p.thrust / (rho * speed * speed * a))


@dataclass
class WingSpec:
    span: float = 11.0
    root_chord: float = 1.8
    taper: float = 0.6
    alpha: float = 4.0            # degrees (root)
    washout: float = 2.0          # degrees nose-down at the tip
    cl_alpha: float = 2.0 * math.pi
    alpha0: float = -2.0          # zero-lift angle, degrees
    cd0: float = 0.009            # section profile drag (≈ constant)

    def chord(self, y: np.ndarray) -> np.ndarray:
        return self.root_chord * (1.0 - (1.0 - self.taper) * np.abs(y) / (0.5 * self.span))

    @property
    def area(self) -> float:
        return 0.5 * self.span * self.root_chord * (1.0 + self.taper)


@dataclass
class WingLoad:
    y: np.ndarray                 # strip centres
    dy: np.ndarray
    velocity: np.ndarray          # onset speed per strip, m/s
    d_alpha: np.ndarray           # swirl angle change, degrees
    gamma: np.ndarray             # circulation, m²/s
    lift_per_span: np.ndarray     # N/m
    cl_local: np.ndarray          # section lift coefficient on the local dynamic pressure
    alpha_induced: np.ndarray     # degrees
    CL: float                     # on the free-stream q and the wing area
    CDi: float
    CD0: float
    lift: float                   # N
    in_slip: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))


def _horseshoe_w(xc: np.ndarray, yc: np.ndarray, xb: np.ndarray, ya: np.ndarray, yb: np.ndarray,
                 far: float) -> np.ndarray:
    """Downwash (−z velocity) at control points from unit horseshoes: legs from +far to (xb, ya), bound to (xb, yb),
    back to +far. Planar wing, all at z = 0."""
    def seg(x1, y1, x2, y2):
        # velocity w_z at (xc, yc) from a segment (x1,y1)->(x2,y2), unit circulation, planar
        r1x, r1y = xc[:, None] - x1[None, :], yc[:, None] - y1[None, :]
        r2x, r2y = xc[:, None] - x2[None, :], yc[:, None] - y2[None, :]
        cross = r1x * r2y - r1y * r2x
        r1 = np.hypot(r1x, r1y)
        r2 = np.hypot(r2x, r2y)
        r0x, r0y = x2 - x1, y2 - y1
        dot = r0x[None, :] * (r1x / np.maximum(r1, 1e-12) - r2x / np.maximum(r2, 1e-12)) \
            + r0y[None, :] * (r1y / np.maximum(r1, 1e-12) - r2y / np.maximum(r2, 1e-12))
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(np.abs(cross) > 1e-12, dot / (4.0 * math.pi * cross), 0.0)
        return v

    xf = np.full_like(xb, far)
    return seg(xf, ya, xb, ya) + seg(xb, ya, xb, yb) + seg(xb, yb, xf, yb)


def solve_wing(w: WingSpec, speed: float, rho: float, props: list[Propeller] | None = None,
               strips: int = 80) -> WingLoad:
    half = 0.5 * w.span
    th = np.linspace(0.0, math.pi, strips + 1)
    ye = -half * np.cos(th)                                 # cosine-spaced strip edges
    yc = 0.5 * (ye[:-1] + ye[1:])
    dy = np.diff(ye)
    c = w.chord(yc)
    v = np.full(strips, speed)
    dal = np.zeros(strips)
    in_slip = np.zeros(strips, bool)
    for p in props or []:
        s = slipstream(p, speed, rho)
        for side in (1.0, -1.0):
            hub = side * p.y
            r = np.abs(yc - hub)
            inside = r < s.radius_wing
            in_slip |= inside
            v = np.where(inside, v + s.v_wing, v)
            # up-going blades raise α; on the right wing (side +1) "inboard up" means the blade rises at y < hub
            rising = (yc < hub) if side > 0 else (yc > hub)
            if not p.inboard_up:
                rising = ~rising
            sign = np.where(rising, 1.0, -1.0)
            dal = np.where(inside, dal + sign * np.degrees(np.arctan(s.swirl_rate * r / (speed + s.v_wing))), dal)
    twist = -w.washout * np.abs(yc) / half
    alpha_loc = (w.alpha + twist + dal - w.alpha0) * DEG
    xb = np.zeros(strips)                                    # unswept quarter-chord line
    xcp = 0.5 * c                                            # 3/4 chord is c/2 behind the 1/4 chord
    A = _horseshoe_w(xcp, yc, xb, ye[:-1], ye[1:], 1e4 * w.span)
    # Weissinger: induced normal velocity + V(y) sin α(y) = 0 (the induced velocity from Γ points down for lift)
    rhs = v * np.sin(alpha_loc) * (w.cl_alpha / (2.0 * math.pi))
    gamma = np.linalg.solve(-A, rhs)
    w_ind = _trailing_w(yc, ye, gamma)                     # downwash at the lifting line, from the wake
    lift_span = rho * v * gamma
    q = 0.5 * rho * speed * speed
    s_ref = float(np.sum(c * dy))
    lift = float(np.sum(lift_span * dy))
    # the local lift is normal to the local flow: tilted back by the downwash and forward by a swirl upwash
    # (swirl recovery - the wing turns part of the propeller's swirl back into thrust)
    drag_i = float(np.sum(lift_span * (w_ind / v - np.sin(dal * DEG)) * dy))
    cl_local = lift_span / np.maximum(0.5 * rho * v * v * c, 1e-12)
    cd0 = float(np.sum(w.cd0 * 0.5 * rho * v * v * c * dy)) / (q * s_ref)
    return WingLoad(yc, dy, v, dal, gamma, lift_span, cl_local, np.degrees(np.arctan(w_ind / v)), lift / (q * s_ref),
                    drag_i / (q * s_ref), cd0, lift, in_slip)


def _trailing_w(yc: np.ndarray, ye: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """Downwash at the lifting line from the trailing vortex sheet (semi-infinite legs: half the Trefftz value)."""
    # vortex shed at each edge: ΔΓ = Γ_left - Γ_right (zero outside the wing)
    g = np.concatenate(([0.0], gamma, [0.0]))
    shed = g[:-1] - g[1:]                                    # at ye, strength shed into the wake
    d = yc[:, None] - ye[None, :]
    with np.errstate(divide="ignore"):
        k = np.where(np.abs(d) > 1e-12, 1.0 / d, 0.0)
    return -(k @ shed) / (4.0 * math.pi)


@dataclass
class Interaction:
    clean: WingLoad
    powered: WingLoad
    slip: list[Slipstream]

    @property
    def d_cl(self) -> float:
        return self.powered.CL - self.clean.CL

    @property
    def d_cd(self) -> float:
        return (self.powered.CDi + self.powered.CD0) - (self.clean.CDi + self.clean.CD0)


def interaction(w: WingSpec, speed: float, rho: float, props: list[Propeller], strips: int = 80) -> Interaction:
    return Interaction(solve_wing(w, speed, rho, None, strips), solve_wing(w, speed, rho, props, strips),
                       [slipstream(p, speed, rho) for p in props])


__all__ = ["Interaction", "Propeller", "Slipstream", "WingLoad", "WingSpec", "interaction", "slipstream",
           "solve_wing"]
