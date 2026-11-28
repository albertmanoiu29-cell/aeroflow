"""Automatic shape optimisation: let the program change an airfoil (or a wing's taper and twist) to reach a goal.

Airfoil shapes:
* the continuous **NACA 4-digit family**: camber m, its position p and thickness t (3 variables), or
* **CST** (Kulfan's class-shape transformation): y = √x (1 - x) Σ A_i B_i(x) per surface with 4 Bernstein
  coefficients each (8 variables), started from a least-squares fit of the start airfoil.

Every candidate is analysed with the viscous panel method (:func:`core.panel.polar`). Objectives: the best L/D (least
drag) at a design lift coefficient, the best endurance factor CL^1.5/CD, or the highest CL,max; constraints (minimum
thickness, a pitching-moment limit) enter as penalties. The search is Nelder-Mead (derivative-free, robust to the
small noise of the boundary-layer transition model).

Wing: taper and washout of a lifting-line wing (:mod:`core.lifting_line`) at a fixed span and area, for the least
total drag at the cruise lift coefficient, with the stall kept away from the tips (ailerons).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy.optimize import minimize

from core import panel as pm

OBJECTIVES = ("Best L/D at the design CL", "Best endurance (CL^1.5/CD)", "Highest CL,max")


# -- shapes -----------------------------------------------------------------------------------------------------
def naca4(m: float, p: float, t: float, points: int = 120) -> np.ndarray:
    """Closed NACA 4-digit outline for continuous m, p, t (fractions of the chord)."""
    beta = np.linspace(0.0, math.pi, points)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    p = min(max(p, 0.05), 0.95)
    if m > 0:
        yc = np.where(x < p, m / p ** 2 * (2 * p * x - x ** 2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2))
        dy = np.where(x < p, 2 * m / p ** 2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    else:
        yc, dy = np.zeros_like(x), np.zeros_like(x)
    th = np.arctan(dy)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    upper = np.column_stack([xu[::-1], yu[::-1]])          # TE -> LE
    lower = np.column_stack([xl[1:], yl[1:]])              # LE -> TE
    return np.vstack([upper, lower])


def _bernstein(n: int, x: np.ndarray) -> np.ndarray:
    k = np.arange(n + 1)
    comb = np.array([math.comb(n, i) for i in k], float)
    return comb[None, :] * x[:, None] ** k[None, :] * (1.0 - x[:, None]) ** (n - k)[None, :]


def cst(au: np.ndarray, al: np.ndarray, points: int = 120) -> np.ndarray:
    beta = np.linspace(0.0, math.pi, points)
    x = 0.5 * (1.0 - np.cos(beta))
    c = np.sqrt(x) * (1.0 - x)
    yu = c * (_bernstein(len(au) - 1, x) @ np.asarray(au))
    yl = c * (_bernstein(len(al) - 1, x) @ np.asarray(al))
    upper = np.column_stack([x[::-1], yu[::-1]])
    lower = np.column_stack([x[1:], yl[1:]])
    return np.vstack([upper, lower])


def fit_cst(outline: np.ndarray, order: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares CST coefficients (order+1 per surface) of a closed unit-chord outline."""
    p = np.asarray(outline, float)
    le = int(np.argmin(p[:, 0]))
    a, b = p[: le + 1], p[le:]
    up, lo = (a, b) if a[:, 1].mean() > b[:, 1].mean() else (b, a)
    out = []
    for surf in (up, lo):
        x = np.clip(surf[:, 0], 1e-6, 1 - 1e-6)
        m = (x > 0.002) & (x < 0.998)
        x, y = x[m], surf[m, 1]
        c = np.sqrt(x) * (1.0 - x)
        A = c[:, None] * _bernstein(order, x)
        out.append(np.linalg.lstsq(A, y, rcond=None)[0])
    return out[0], out[1]


def thickness_of(outline: np.ndarray) -> float:
    p = np.asarray(outline, float)
    le = int(np.argmin(p[:, 0]))
    a, b = p[: le + 1], p[le:]
    xs = np.linspace(0.01, 0.99, 197)
    ya = np.interp(xs, *_sorted(a))
    yb = np.interp(xs, *_sorted(b))
    return float(np.max(np.abs(ya - yb)))


def _sorted(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    o = np.argsort(s[:, 0])
    return s[o, 0], s[o, 1]


# -- evaluation -------------------------------------------------------------------------------------------------
@dataclass
class Goal:
    objective: str = OBJECTIVES[0]
    cl_design: float = 0.5
    reynolds: float = 3e6
    t_min: float = 0.10          # minimum thickness / chord
    cm_min: float = -0.10        # most nose-down quarter-chord moment allowed at the design CL
    mach: float = 0.0


@dataclass
class Evaluation:
    outline: np.ndarray
    score: float                 # minimised (lower is better)
    value: float                 # the objective in its natural sense (L/D, CL^1.5/CD or CL,max)
    cd: float
    cl: float
    cm: float
    alpha: float
    thickness: float
    cl_max: float
    ok: bool
    note: str = ""
    polar: Optional[pm.Polar] = None


def evaluate(outline: np.ndarray, g: Goal, panels: int = 120) -> Evaluation:
    t = thickness_of(outline)
    try:
        nodes = pm.prepare(outline, panels)
        hi = 20.0 if g.objective == OBJECTIVES[2] else 12.0
        pol = pm.polar(nodes, np.arange(-3.0, hi + 0.01, 1.0), g.reynolds, mach=g.mach)
    except Exception as exc:  # noqa: BLE001 - a self-intersecting candidate
        return Evaluation(outline, 1e3, math.nan, math.nan, math.nan, math.nan, math.nan, t, math.nan, False, str(exc))
    a, cl, cd, cm = pol.alpha, pol.cl, pol.cd, pol.cm
    k_max = int(np.argmax(cl))
    clmax = float(cl[k_max])
    penalty = 0.0
    if t < g.t_min:
        penalty += 200.0 * (g.t_min - t)
    if g.objective == OBJECTIVES[2]:
        i = k_max
        value = clmax
        score = -clmax
        cd_d, cl_d, cm_d, al_d = float(cd[i]), clmax, float(cm[i]), float(a[i])
    else:
        att = slice(0, k_max + 1)
        ca, cla, cda, cma = a[att], cl[att], cd[att], cm[att]
        target = g.cl_design if g.objective == OBJECTIVES[0] else None
        if target is not None:
            if not (cla.min() <= target <= cla.max()):
                return Evaluation(outline, 1e2 + abs(target - clmax), math.nan, math.nan, math.nan, math.nan,
                                  math.nan, t, clmax, False, "the design CL is beyond this shape's CL,max", pol)
            order = np.argsort(cla)
            al_d = float(np.interp(target, cla[order], ca[order]))
            cd_d = float(np.interp(al_d, ca, cda))
            cm_d = float(np.interp(al_d, ca, cma))
            cl_d = target
            value = cl_d / cd_d
            score = cd_d * 100.0                                # least drag at the design lift
        else:
            f = np.where(cla > 0, cla ** 1.5 / np.maximum(cda, 1e-6), 0.0)
            i = int(np.argmax(f))
            value = float(f[i])
            score = -value / 100.0
            cd_d, cl_d, cm_d, al_d = float(cda[i]), float(cla[i]), float(cma[i]), float(ca[i])
        if cm_d < g.cm_min:
            penalty += 10.0 * (g.cm_min - cm_d)
    ok = penalty == 0.0
    return Evaluation(outline, score + penalty, value, cd_d, cl_d, cm_d, al_d, t, clmax, ok,
                      "" if ok else "a constraint is active", pol)


# -- optimisers -------------------------------------------------------------------------------------------------
@dataclass
class OptResult:
    start: Evaluation
    best: Evaluation
    history: list = field(default_factory=list)   # objective value of the best so far, per evaluation
    params: np.ndarray = field(default_factory=lambda: np.zeros(0))
    description: str = ""
    cancelled: bool = False


class Cancelled(Exception):
    pass


def optimise_airfoil(start: np.ndarray, g: Goal, family: str = "NACA", start_params: Optional[tuple] = None,
                     max_evals: int = 160, progress: Optional[Callable[[int, Evaluation, Evaluation], None]] = None,
                     cancel: Optional[Callable[[], bool]] = None) -> OptResult:
    """``family`` 'NACA' (start_params = (m, p, t)) or 'CST' (fitted to ``start``)."""
    if family == "NACA":
        x0 = np.asarray(start_params if start_params is not None else (0.02, 0.4, 0.12), float)
        scale = np.array([0.02, 0.15, 0.03])
        lo, hi = np.array([0.0, 0.15, max(g.t_min * 0.8, 0.04)]), np.array([0.09, 0.7, 0.25])

        def shape(v: np.ndarray) -> np.ndarray:
            m, p, t = np.clip(v, lo, hi)
            return naca4(m, p, t)

        def describe(v: np.ndarray) -> str:
            m, p, t = np.clip(v, lo, hi)
            return f"NACA-family: camber {m * 100:.2f} % at {p * 100:.0f} %, thickness {t * 100:.1f} % " \
                   f"(≈ NACA {round(m * 100):d}{round(p * 10):d}{round(t * 100):02d})"
    else:
        au, al = fit_cst(start)
        x0 = np.concatenate([au, al])
        scale = np.full(len(x0), 0.03)
        lo, hi = x0 - 0.25, x0 + 0.25

        def shape(v: np.ndarray) -> np.ndarray:
            v = np.clip(v, lo, hi)
            n = len(v) // 2
            return cst(v[:n], v[n:])

        def describe(v: np.ndarray) -> str:
            v = np.clip(v, lo, hi)
            n = len(v) // 2
            return "CST upper " + " ".join(f"{c:+.4f}" for c in v[:n]) + " / lower " + \
                " ".join(f"{c:+.4f}" for c in v[n:])

    first = evaluate(shape(x0 / 1.0), g)
    state = {"best": first, "n": 0, "x": x0.copy()}
    history: list[float] = []

    def f(z: np.ndarray) -> float:
        if cancel is not None and cancel():
            raise Cancelled
        v = x0 + z * scale
        outside = float(np.sum(np.maximum(lo - v, 0) + np.maximum(v - hi, 0)))
        ev = evaluate(shape(v), g)
        s = ev.score + 50.0 * outside
        state["n"] += 1
        if s < state["best"].score:
            ev.score = s
            state["best"] = ev
            state["x"] = np.clip(v, lo, hi)
        history.append(state["best"].value)
        if progress is not None:
            progress(state["n"], ev, state["best"])
        return s

    cancelled = False
    try:
        minimize(f, np.zeros_like(x0), method="Nelder-Mead",
                 options={"maxfev": max_evals, "xatol": 1e-3, "fatol": 1e-5, "initial_simplex": _simplex(len(x0))})
    except Cancelled:
        cancelled = True
    return OptResult(first, state["best"], history, state["x"], describe(state["x"]), cancelled)


def _simplex(n: int) -> np.ndarray:
    s = np.zeros((n + 1, n))
    for i in range(n):
        s[i + 1, i] = 1.0
    return s


# -- wing -------------------------------------------------------------------------------------------------------
@dataclass
class WingGoal:
    span: float = 10.0
    area: float = 16.0
    cl_cruise: float = 0.5
    section_cl_alpha: float = 6.0       # per radian
    section_alpha0: float = -2.1        # degrees
    section_cl_max: float = 1.45
    section_cd0: float = 0.0075
    max_stall_station: float = 0.6      # the first stall must be inboard of this fraction of the half span


@dataclass
class WingResult:
    taper: float
    washout: float
    root_chord: float
    e: float
    cd: float
    stall_station: float
    start: tuple[float, float, float, float]    # (taper, washout, cd, stall station) of the start


def optimise_wing(g: WingGoal, taper0: float = 1.0, washout0: float = 0.0) -> WingResult:
    from core import lifting_line as ll

    def wing(taper: float, washout: float) -> ll.Wing:
        c_r = 2.0 * g.area / (g.span * (1.0 + taper))
        return ll.Wing(g.span, c_r, taper, washout, g.section_cl_alpha, g.section_alpha0, g.section_cl_max,
                       g.section_cd0)

    def analyse(taper: float, washout: float) -> tuple[float, float, float]:
        w = wing(taper, washout)
        alphas = np.arange(-4.0, 24.01, 0.5)
        p = ll.polar(w, alphas)
        cl_ok = p.cl[: int(np.argmax(p.cl)) + 1]
        if g.cl_cruise > cl_ok.max():
            return 1.0, 0.0, 1.0
        a = float(np.interp(g.cl_cruise, cl_ok, alphas[: len(cl_ok)]))
        s = ll.solve(w, a)
        cd = s.cdi + g.section_cd0
        station = p.stall_y / (0.5 * g.span) if math.isfinite(p.stall_y) else 0.0
        return cd, station, s.e

    def f(v: np.ndarray) -> float:
        taper, washout = float(np.clip(v[0], 0.15, 1.0)), float(np.clip(v[1], -3.0, 8.0))
        cd, st, _ = analyse(taper, washout)
        pen = 0.01 * max(st - g.max_stall_station, 0.0) + 0.01 * (abs(v[0] - taper) + abs(v[1] - washout))
        return cd + pen

    cd0, st0, _ = analyse(taper0, washout0)
    res = minimize(f, np.array([taper0, washout0]), method="Nelder-Mead",
                   options={"maxfev": 120, "xatol": 1e-3, "fatol": 1e-7,
                            "initial_simplex": np.array([[taper0, washout0], [taper0 - 0.3, washout0],
                                                         [taper0, washout0 + 2.0]])})
    taper, washout = float(np.clip(res.x[0], 0.15, 1.0)), float(np.clip(res.x[1], -3.0, 8.0))
    cd, st, e = analyse(taper, washout)
    return WingResult(taper, washout, 2.0 * g.area / (g.span * (1.0 + taper)), e, cd, st, (taper0, washout0, cd0, st0))


__all__ = ["Cancelled", "Evaluation", "Goal", "OBJECTIVES", "OptResult", "WingGoal", "WingResult", "cst", "evaluate",
           "fit_cst", "naca4", "optimise_airfoil", "optimise_wing", "thickness_of"]
