"""Inverse airfoil design: from the pressure distribution you want to the shape that produces it.

The shape is a CST airfoil (:mod:`core.shape_opt`) with ``order + 1`` coefficients per surface; a least-squares
solver (trust-region, finite-difference Jacobian) changes them until the inviscid panel-method pressures at the
design angle match the target on both surfaces. A small pull towards the start shape keeps the problem well
posed (an arbitrary target need not be reachable: closure and the Kutta condition tie the two surfaces together)
and the remaining mismatch is reported.

Target presets: the start airfoil's own distribution, a laminar "rooftop" (flat suction to a chosen point, then a
linear recovery: delays transition) and a softened suction peak (gentler leading edge, later stall).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from core import panel as pm
from core import shape_opt as so

X_FIT = 0.5 * (1.0 - np.cos(np.linspace(0.06, math.pi - 0.06, 40)))     # stations x/c (edges excluded)


def surface_cp(outline: np.ndarray, alpha: float, xs: np.ndarray = X_FIT,
               panels: int = 140) -> tuple[np.ndarray, np.ndarray, float, float]:
    """(Cp upper at xs, Cp lower at xs, CL, CM) from the inviscid panel method."""
    sol = pm.solve(pm.prepare(outline, panels), alpha)
    up, lo = sol.upper, ~sol.upper
    cu = np.interp(xs, *_sort(sol.x[up], sol.cp[up]))
    cl_ = np.interp(xs, *_sort(sol.x[lo], sol.cp[lo]))
    return cu, cl_, sol.cl, sol.cm_quarter


def _sort(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    o = np.argsort(x)
    return x[o], y[o]


# -- targets ----------------------------------------------------------------------------------------------------
def rooftop(xs: np.ndarray, cp_up: np.ndarray, end: float = 0.5) -> np.ndarray:
    """Flat upper-surface suction from 10 % chord to ``end``, then a straight recovery to the trailing edge,
    keeping roughly the same area (lift) under the curve."""
    te = float(cp_up[-1])
    x0, x1 = float(xs[0]), float(xs[-1])

    def curve(s: float) -> np.ndarray:
        out = np.where(xs <= end, -s, -s + (xs - end) / max(x1 - end, 1e-9) * (s + te))
        return np.where(xs <= 0.1, np.interp(xs, [x0, 0.1], [cp_up[0], -s]), out)

    area = _area(-cp_up, xs)
    lo, hi = 0.0, 5.0                      # suction level with the same area under the curve (same lift)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _area(-curve(mid), xs) < area:
            lo = mid
        else:
            hi = mid
    return curve(0.5 * (lo + hi))


def _area(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def soften_peak(xs: np.ndarray, cp_up: np.ndarray, factor: float = 0.7, width: float = 0.25) -> np.ndarray:
    """Reduce the suction near the leading edge (within ``width`` of the chord) by ``factor``, blending smoothly."""
    w = np.clip(1.0 - xs / width, 0.0, 1.0) ** 2
    base = float(np.interp(width, xs, cp_up))
    # only suction stronger than the level at x = width is cut (a peak); nothing near the edge is made stronger
    return np.where(cp_up < base, cp_up + w * (1.0 - factor) * (base - cp_up), cp_up)


# -- design -----------------------------------------------------------------------------------------------------
@dataclass
class InverseResult:
    outline: np.ndarray
    cp_up: np.ndarray
    cp_lo: np.ndarray
    rms: float
    cl: float
    cm: float
    thickness: float
    evaluations: int
    message: str


def design(target_up: np.ndarray, target_lo: np.ndarray, alpha: float, start: np.ndarray, order: int = 5,
           smoothing: float = 0.02, xs: np.ndarray = X_FIT, max_evals: int = 400,
           t_min: float = 0.0) -> InverseResult:
    au, al = so.fit_cst(start, order)
    x0 = np.concatenate([au, al])
    n = order + 1
    count = {"n": 0}

    def shape(v: np.ndarray) -> np.ndarray:
        return so.cst(v[:n], v[n:], 120)

    def residual(v: np.ndarray) -> np.ndarray:
        count["n"] += 1
        out = shape(v)
        try:
            cu, cl_, _, _ = surface_cp(out, alpha, xs)
        except Exception:  # noqa: BLE001 - a self-crossing shape
            return np.full(2 * len(xs) + len(v) + 1, 10.0)
        r = [cu - target_up, cl_ - target_lo, smoothing * (v - x0) * 10.0]
        if t_min > 0.0:
            r.append(np.array([10.0 * max(t_min - so.thickness_of(out), 0.0)]))
        else:
            r.append(np.zeros(1))
        return np.concatenate(r)

    sol = least_squares(residual, x0, method="trf", x_scale=0.02, diff_step=1e-3, max_nfev=max_evals)
    best = shape(sol.x)
    cu, cl_, cl, cm = surface_cp(best, alpha, xs)
    rms = float(np.sqrt(np.mean(np.concatenate([cu - target_up, cl_ - target_lo]) ** 2)))
    return InverseResult(best, cu, cl_, rms, cl, cm, so.thickness_of(best), count["n"], sol.message)


__all__ = ["InverseResult", "X_FIT", "design", "rooftop", "soften_peak", "surface_cp"]
