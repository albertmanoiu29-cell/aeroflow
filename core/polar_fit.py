"""Fitting measured polars (wind-tunnel or flight-test data, see :mod:`core.expdata`): the lift curve's slope,
zero-lift angle and maximum, the parabolic drag polar and the moment slope, with their uncertainties.

* Lift: a straight line through the attached-flow range, found by growing the window around the data's
  middle while the fit stays within 4 % of the local CL range (stall points are left out); CLmax and the stall
  angle are the measured peak.
* Drag: CD = CD0 + k (CL − CL_minD)², least squares on the attached-flow points; with a wing aspect ratio the
  span efficiency is e = 1 / (π AR k).
* Moment: Cm = Cm0 + Cm_α α on the same range; the aerodynamic centre is x_ac/c = 0.25 − dCm/dCL.
Standard errors come from the least-squares covariance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class PolarFit:
    lift_slope: float                    # per degree
    lift_slope_err: float
    alpha0: float                        # zero-lift angle, degrees
    alpha0_err: float
    cl_max: float
    alpha_stall: float
    linear_range: tuple[float, float]    # degrees
    cd0: Optional[float] = None
    k: Optional[float] = None
    cl_min_drag: Optional[float] = None
    oswald: Optional[float] = None
    best_ld: Optional[float] = None
    cm0: Optional[float] = None
    cm_alpha: Optional[float] = None     # per degree
    x_ac: Optional[float] = None

    def cl(self, alpha: np.ndarray) -> np.ndarray:
        return self.lift_slope * (np.asarray(alpha) - self.alpha0)

    def cd(self, cl: np.ndarray) -> Optional[np.ndarray]:
        if self.cd0 is None:
            return None
        return self.cd0 + self.k * (np.asarray(cl) - self.cl_min_drag) ** 2


def _linfit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    a = np.column_stack([x, np.ones_like(x)])
    coef, res, *_ = np.linalg.lstsq(a, y, rcond=None)
    n = len(x)
    s2 = float(res[0]) / (n - 2) if len(res) and n > 2 else 0.0
    cov = s2 * np.linalg.inv(a.T @ a) if n > 2 else np.zeros((2, 2))
    return float(coef[0]), float(coef[1]), math.sqrt(max(cov[0, 0], 0.0)), math.sqrt(max(cov[1, 1], 0.0))


def fit(alpha, cl, cd=None, cm=None, aspect_ratio: Optional[float] = None) -> PolarFit:
    alpha = np.asarray(alpha, float)
    cl = np.asarray(cl, float)
    order = np.argsort(alpha)
    alpha, cl = alpha[order], cl[order]
    cd = None if cd is None else np.asarray(cd, float)[order]
    cm = None if cm is None else np.asarray(cm, float)[order]
    if len(alpha) < 4:
        raise ValueError("At least four points are needed for a fit.")
    k_max = int(np.argmax(cl))
    k_min = int(np.argmin(cl[:k_max + 1]))               # the negative-stall side, below CLmax
    lo, hi = min(k_min, k_max), max(k_min, k_max)
    if hi - lo < 3:
        lo, hi = 0, len(alpha) - 1
    mid = (lo + hi) // 2
    span = max(float(cl[hi] - cl[lo]), 1e-6)
    a, b = max(mid - 1, lo), min(mid + 2, hi)
    while True:
        grown = False
        for na, nb in ((a - 1, b), (a, b + 1)):
            if na < lo or nb > hi:
                continue
            s, c, *_ = _linfit(alpha[na:nb + 1], cl[na:nb + 1])
            if np.max(np.abs(s * alpha[na:nb + 1] + c - cl[na:nb + 1])) < 0.04 * span:
                a, b, grown = na, nb, True
                break
        if not grown:
            break
    sel = slice(a, b + 1)
    s, c, ds, dc = _linfit(alpha[sel], cl[sel])
    a0 = -c / s if abs(s) > 1e-9 else math.nan
    a0_err = math.hypot(dc / s, c * ds / s ** 2) if abs(s) > 1e-9 else math.nan
    out = PolarFit(s, ds, a0, a0_err, float(cl[k_max]), float(alpha[k_max]), (float(alpha[a]), float(alpha[b])))
    if cd is not None and np.isfinite(cd[sel]).sum() >= 3:
        x, y = cl[sel], cd[sel]
        p2, p1, p0 = np.polyfit(x, y, 2)
        if p2 > 0:
            out.k = float(p2)
            out.cl_min_drag = float(-p1 / (2 * p2))
            out.cd0 = float(p0 - p1 ** 2 / (4 * p2))
            if aspect_ratio:
                out.oswald = float(1.0 / (math.pi * aspect_ratio * p2))
        with np.errstate(divide="ignore", invalid="ignore"):
            ld = np.where(cd > 0, cl / cd, -np.inf)
        out.best_ld = float(np.max(ld))
    if cm is not None and np.isfinite(cm[sel]).sum() >= 3:
        ms, m0, *_ = _linfit(alpha[sel], cm[sel])
        out.cm0, out.cm_alpha = m0, ms
        out.x_ac = 0.25 - ms / s if abs(s) > 1e-9 else None
    return out
