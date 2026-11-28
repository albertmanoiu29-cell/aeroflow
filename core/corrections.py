"""Polar corrections: ground effect for takeoff and landing, and wind-tunnel wall corrections for comparing with (or
reducing) tunnel measurements.

Ground effect (McCormick, *Aerodynamics, Aeronautics and Flight Mechanics*): a wing at height h above the ground
sees its trailing vortices mirrored below the ground, which cuts the induced drag by the factor

    φ = (16 h/b)² / (1 + (16 h/b)²)

and acts as a larger effective aspect ratio AR/φ, which raises the lift slope (Helmbold's formula).

Tunnel walls (Barlow, Rae & Pope, *Low-Speed Wind Tunnel Testing*, closed or open rectangular test section of area
C = B·H): the model and its wake squeeze the flow (solid and wake blockage, ε), and the walls change the
downwash (δ) and the streamline curvature (τ2). Uncorrected data are those measured in the tunnel; corrected
data are what the model would give in free air.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DEG = 180.0 / math.pi


def helmbold_slope(a0: float, aspect_ratio: float) -> float:
    """Wing lift slope (per radian) from the section slope ``a0`` (per radian), any aspect ratio."""
    k = a0 / (math.pi * max(aspect_ratio, 1e-6))
    return a0 / (math.sqrt(1.0 + k * k) + k)


def ground_factor(height: float, span: float) -> float:
    """McCormick's induced-drag factor φ (1 far from the ground, → 0 on it)."""
    r = 16.0 * max(height, 0.0) / max(span, 1e-9)
    return r * r / (1.0 + r * r)


@dataclass
class DragFit:
    cd0: float          # zero-lift (minimum) drag
    k: float            # induced drag factor, CD = CD0 + k (CL - CL_min_drag)²
    cl_min_drag: float
    e: float            # Oswald efficiency implied by k

    def induced(self, cl: np.ndarray) -> np.ndarray:
        return self.k * (np.asarray(cl) - self.cl_min_drag) ** 2


def fit_drag(cl: np.ndarray, cd: np.ndarray, aspect_ratio: float) -> DragFit:
    """Parabolic drag polar fitted to the attached part (|CL| up to 85 % of CL,max)."""
    cl, cd = np.asarray(cl, float), np.asarray(cd, float)
    ok = np.isfinite(cl) & np.isfinite(cd)
    cl, cd = cl[ok], cd[ok]
    if len(cl) < 3:
        k = 1.0 / (math.pi * 0.8 * max(aspect_ratio, 1e-6))
        return DragFit(float(cd.min()) if len(cd) else 0.02, k, 0.0, 0.8)
    lim = 0.85 * float(np.max(np.abs(cl)))
    m = np.abs(cl) <= lim
    if m.sum() < 3:
        m = np.ones_like(cl, bool)
    c2, c1, c0 = np.polyfit(cl[m], cd[m], 2)
    c2 = max(float(c2), 1e-6)
    cl0 = -c1 / (2.0 * c2)
    cd0 = c0 - c2 * cl0 * cl0
    e = 1.0 / (math.pi * max(aspect_ratio, 1e-6) * c2)
    return DragFit(float(max(cd0, 0.0)), c2, float(cl0), float(e))


@dataclass
class CorrectedPolar:
    alpha: np.ndarray
    cl: np.ndarray
    cd: np.ndarray
    cm: np.ndarray
    notes: list[str]

    @property
    def ld(self) -> np.ndarray:
        return self.cl / np.maximum(np.abs(self.cd), 1e-9) * np.sign(self.cd + 1e-30)


def ground_effect(alpha: np.ndarray, cl: np.ndarray, cd: np.ndarray, cm: np.ndarray, aspect_ratio: float,
                  span: float, height: float) -> CorrectedPolar:
    """The free-air polar as it would be at ``height`` (m, wing above the ground) over a span ``span`` (m)."""
    alpha, cl, cd, cm = (np.asarray(v, float) for v in (alpha, cl, cd, cm))
    phi = ground_factor(height, span)
    fit = fit_drag(cl, cd, aspect_ratio)
    # Section slope consistent with the free-air wing slope (invert Helmbold), then the slope at AR / φ.
    a_wing = _lift_slope(alpha, cl)
    a0 = _section_slope(a_wing, aspect_ratio)
    ar_eff = aspect_ratio / max(phi, 1e-6)
    ratio = helmbold_slope(a0, ar_eff) / max(helmbold_slope(a0, aspect_ratio), 1e-9) if a_wing > 0 else 1.0
    alpha0 = _zero_lift(alpha, cl)
    cl_ge = cl.copy()
    attached = _attached(alpha, cl)
    cl_ge[attached] = cl[attached] * ratio
    # beyond the stall, keep the free-air shape shifted by the lift gained at the stall
    if (~attached).any() and attached.any():
        k = int(np.where(attached)[0][-1])
        cl_ge[~attached] = cl[~attached] + (cl_ge[k] - cl[k])
    cdi = fit.induced(cl)
    cd_ge = cd - cdi + phi * fit.induced(cl_ge)
    notes = [f"h/b = {height / max(span, 1e-9):.3f}: induced drag × {phi:.3f} (McCormick)",
             f"effective aspect ratio {aspect_ratio:.2f} → {ar_eff:.2f}; lift slope × {ratio:.3f}",
             f"drag fit: CD0 {fit.cd0:.4f}, e {fit.e:.2f}; zero-lift angle {alpha0:+.2f}° kept"]
    return CorrectedPolar(alpha, cl_ge, cd_ge, cm.copy(), notes)


@dataclass
class Tunnel:
    width: float = 2.1            # m (B)
    height: float = 1.5           # m (H)
    open_jet: bool = False
    model_volume: float = 0.02    # m³ (wing + body)
    ref_area: float = 0.5         # m² (S)
    span: float = 1.5             # m
    tau1: float = 0.86            # solid-blockage shape factor (≈ 0.86 for B/H 1.4, Pope)
    k1: float = 0.93              # body-shape factor (0.90 wing … 0.96 body of revolution)
    delta: float = 0.0            # boundary-correction factor; 0: estimated from the geometry
    tau2: float = 0.10            # streamline-curvature factor (≈ 0.1 for a tail-less wing at c/H ≈ 0.2)

    @property
    def area(self) -> float:
        return self.width * self.height

    def boundary_factor(self) -> float:
        """δ: given, or estimated from the span ratio k = b/B and B/H (closed: ≈ 0.11-0.14, open: ≈ -0.25)."""
        if self.delta:
            return self.delta
        k = min(max(self.span / max(self.width, 1e-9), 0.0), 0.95)
        lam = self.height / max(self.width, 1e-9)
        base = 0.125 + 0.03 * (lam - 0.7) - 0.03 * k * k   # fit to Pope's charts for rectangular sections
        return -0.25 + 0.02 * k if self.open_jet else max(0.08, base)


def tunnel_correct(alpha: np.ndarray, cl: np.ndarray, cd: np.ndarray, cm: np.ndarray, t: Tunnel) -> CorrectedPolar:
    """Measured (uncorrected) tunnel data → free-air coefficients."""
    alpha, cl, cd, cm = (np.asarray(v, float) for v in (alpha, cl, cd, cm))
    c = t.area
    eps_sb = t.k1 * t.tau1 * t.model_volume / c ** 1.5
    eps_wb = t.ref_area / (4.0 * c) * cd
    if t.open_jet:                       # a free jet barely blocks: about a quarter of the closed-wall values
        eps_sb *= 0.25
        eps_wb = eps_wb * 0.0
    eps = eps_sb + eps_wb
    delta = t.boundary_factor()
    sc = t.ref_area / c
    d_alpha_w = delta * sc * cl * DEG                    # degrees
    a = max(_lift_slope(alpha, cl), 1e-6) / DEG          # per degree
    d_cl_sc = d_alpha_w * t.tau2 * a
    alpha_c = alpha + d_alpha_w * (1.0 + t.tau2)
    cl_c = cl * (1.0 - 2.0 * eps) - d_cl_sc
    cd_c = cd * (1.0 - 3.0 * eps_sb - 2.0 * eps_wb) + delta * sc * cl * cl
    cm_c = cm * (1.0 - 2.0 * eps) + 0.25 * d_cl_sc
    notes = [f"test section {t.width:.2f} × {t.height:.2f} m ({'open jet' if t.open_jet else 'closed'}), "
             f"S/C = {sc:.3f}",
             f"solid blockage ε_sb {eps_sb:.4f}; wake blockage ε_wb up to {float(np.max(eps_wb, initial=0)):.4f}",
             f"boundary factor δ {delta:+.3f}, streamline curvature τ2 {t.tau2:.2f}",
             f"angle correction up to {float(np.max(np.abs(d_alpha_w * (1 + t.tau2)), initial=0)):.2f}°"]
    if sc > 0.15 or t.span / max(t.width, 1e-9) > 0.8:
        notes.append("the model is large for this tunnel (S/C > 0.15 or b/B > 0.8): the corrections lose accuracy")
    return CorrectedPolar(alpha_c, cl_c, cd_c, cm_c, notes)


# -- helpers ------------------------------------------------------------------------------------------------------
def _attached(alpha: np.ndarray, cl: np.ndarray) -> np.ndarray:
    if len(cl) == 0:
        return np.zeros(0, bool)
    k = int(np.argmax(cl))
    m = np.zeros_like(cl, bool)
    m[: k + 1] = True
    return m


def _lift_slope(alpha: np.ndarray, cl: np.ndarray) -> float:
    """Per radian, from the linear part (α between the zero-lift angle and 60 % of CL,max)."""
    att = _attached(alpha, cl)
    a, c = alpha[att], cl[att]
    if len(a) < 2:
        return 2.0 * math.pi
    lim = 0.6 * float(np.max(c))
    m = c <= lim
    if m.sum() < 2:
        m = np.ones_like(c, bool)
    slope = np.polyfit(a[m], c[m], 1)[0] if m.sum() >= 2 else 0.1
    return float(slope) * DEG


def _section_slope(a_wing: float, aspect_ratio: float) -> float:
    """Inverse of Helmbold's formula: the section slope whose wing slope is ``a_wing``."""
    lo, hi = a_wing, 40.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if helmbold_slope(mid, aspect_ratio) < a_wing:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _zero_lift(alpha: np.ndarray, cl: np.ndarray) -> float:
    att = _attached(alpha, cl)
    a, c = alpha[att], cl[att]
    if len(a) >= 2 and c.min() <= 0.0 <= c.max():
        order = np.argsort(c)
        return float(np.interp(0.0, c[order], a[order]))
    return float("nan")


__all__ = ["CorrectedPolar", "DragFit", "Tunnel", "fit_drag", "ground_effect", "ground_factor", "helmbold_slope",
           "tunnel_correct"]
