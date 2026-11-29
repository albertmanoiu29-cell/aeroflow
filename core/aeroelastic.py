"""Static aeroelasticity of a straight tapered wing: loads, bending, deflection, elastic twist, divergence and a
first wing-box mass.

The half wing is a cantilever beam on N strips. Lift per span (strip theory with a lifting-line lift slope and
an elliptic/planform Schrenk shape) L′(y) = q c a_s(y) (α_root + θ(y)), a_s chosen so the rigid wing has the 3-D
lift slope. The lift acts at the aerodynamic centre, a distance e·c ahead of the elastic axis, so the torsion
GJ θ′ = ∫ L′ e c dy twists the wing nose up: θ = C (L′ e c) with the torsional flexibility influence matrix
C_ij = ∫₀^{min(yi, yj)} dy / GJ. The trimmed elastic problem (I − q K) θ = q K α_root is solved with the root
angle adjusted to carry n W / 2; divergence is where I − q K turns singular, q_D = 1 / λmax(K).
Shear, bending moment and deflection integrate from the tip (EI w″ = M). The spar caps carry the bending
moment, A = M / (σ h) with h the box depth (0.9 t), plus 30 % for webs and ribs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

G = 9.80665


@dataclass(frozen=True)
class Wing:
    span: float = 11.0                   # m
    root_chord: float = 1.6
    taper: float = 0.6
    thickness: float = 0.12              # t/c
    ei_root: float = 2.0e6               # N m² (scales with chord⁴ toward the tip)
    gj_root: float = 1.0e6               # N m²
    ea_offset: float = 0.10              # elastic axis aft of the aerodynamic centre, fraction of chord
    allowable_stress: float = 250e6      # Pa (spar caps)
    material_density: float = 2780.0     # kg/m³ (aluminium)

    @property
    def area(self) -> float:
        return 0.5 * self.span * self.root_chord * (1.0 + self.taper)

    @property
    def aspect_ratio(self) -> float:
        return self.span ** 2 / self.area


@dataclass
class AeroelasticResult:
    y: np.ndarray = field(repr=False)
    lift_rigid: np.ndarray = field(repr=False)        # N/m
    lift_elastic: np.ndarray = field(repr=False)
    twist_deg: np.ndarray = field(repr=False)
    shear: np.ndarray = field(repr=False)             # N
    moment: np.ndarray = field(repr=False)            # N m
    deflection: np.ndarray = field(repr=False)        # m
    root_alpha_rigid: float = 0.0
    root_alpha_elastic: float = 0.0
    tip_deflection: float = 0.0
    tip_twist_deg: float = 0.0
    root_moment: float = 0.0
    divergence_speed: float = math.inf                # m/s (EAS at this density)
    box_mass: float = 0.0                             # kg, both halves


def analyse(w: Wing, mass: float, speed: float, rho: float = 1.225, load_factor: float = 1.0,
            n: int = 40) -> AeroelasticResult:
    half = 0.5 * w.span
    edges = np.linspace(0.0, half, n + 1)
    y = 0.5 * (edges[1:] + edges[:-1])
    dy = np.diff(edges)
    eta = y / half
    c = w.root_chord * (1.0 - (1.0 - w.taper) * eta)
    ar = w.aspect_ratio
    a3 = 2.0 * math.pi * ar / (2.0 + math.sqrt(ar * ar + 4.0))       # Helmbold
    # Schrenk: average of the planform and an ellipse of the same area -> per-strip lift slope
    ell = 4.0 * w.area / (math.pi * w.span) * np.sqrt(np.maximum(1.0 - eta ** 2, 0.0))
    shape = 0.5 * (c + ell) / c
    a_s = a3 * shape / (np.sum(shape * c * dy) / np.sum(c * dy))
    q = 0.5 * rho * speed ** 2
    gj = w.gj_root * (c / w.root_chord) ** 4
    ei = w.ei_root * (c / w.root_chord) ** 4
    flex = np.cumsum(dy / gj)                                         # ∫ dy/GJ up to each strip
    cmat = np.minimum.outer(flex, flex)
    lift_per_alpha = c * a_s * dy                                     # q × this × angle = strip lift
    kmat = cmat * (lift_per_alpha * w.ea_offset * c)[None, :]
    lam = float(np.max(np.real(np.linalg.eigvals(kmat))))
    q_div = 1.0 / lam if lam > 0 else math.inf
    half_lift = 0.5 * load_factor * mass * G
    alpha_rigid = half_lift / (q * float(np.sum(lift_per_alpha)))
    # elastic twist per unit root angle: (I - qK) θ1 = qK·1
    a_mat = np.eye(n) - q * kmat
    theta1 = np.linalg.solve(a_mat, q * kmat @ np.ones(n))
    alpha_el = half_lift / (q * float(np.sum(lift_per_alpha * (1.0 + theta1))))
    theta = alpha_el * theta1
    lr = q * c * a_s * alpha_rigid
    le = q * c * a_s * (alpha_el + theta)
    shear = np.cumsum((le * dy)[::-1])[::-1]
    moment = np.cumsum((shear * dy)[::-1])[::-1]
    slope = np.cumsum(moment / ei * dy)
    defl = np.cumsum(slope * dy)
    box_depth = 0.9 * w.thickness * c
    cap_area = np.abs(moment) / (w.allowable_stress * box_depth)
    box_mass = 2.0 * 1.3 * float(np.sum(2.0 * cap_area * w.material_density * dy))
    return AeroelasticResult(y, lr, le, np.degrees(theta), shear, moment, defl, math.degrees(alpha_rigid),
                             math.degrees(alpha_el), float(defl[-1]), float(np.degrees(theta[-1])), float(moment[0]),
                             math.sqrt(2.0 * q_div / rho) if math.isfinite(q_div) else math.inf, box_mass)
