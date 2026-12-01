"""2-D airfoil analysis with the Hess-Smith panel method (constant-strength source panels plus one uniform
vortex strength, Kutta condition at the trailing edge), and an engineering drag estimate.

Inviscid results (Cp, CL, Cm) are close to wind-tunnel data in the attached-flow range. Stall is estimated
with the Valarezo-Chin criterion (the flow separates once the pressure rise from the suction peak to the
trailing edge exceeds a Reynolds-number-dependent limit). The profile drag is a flat-plate skin-friction estimate with a thickness form factor
(laminar / turbulent by Reynolds number), with the standard induced-drag-free 2-D polar shape.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def prepare(outline: np.ndarray, panels: int = 160) -> np.ndarray:
    """Nodes for the panel method: clockwise from the trailing edge along the lower surface to the leading
    edge and back along the upper surface, closed (first node = last node), cosine-spaced in x."""
    p = np.asarray(outline, dtype=float)
    if np.allclose(p[0], p[-1]):
        p = p[:-1]
    x, y = p[:, 0], p[:, 1]
    if 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) > 0.0:     # counter-clockwise: reverse
        p = p[::-1]
    p = np.roll(p, -int(np.argmax(p[:, 0])), axis=0)                          # start at the trailing edge
    le = int(np.argmin(p[:, 0]))
    lower, upper = p[:le + 1], np.vstack([p[le:], p[:1]])
    # resample each surface with cosine spacing (fine at both edges)
    n = max(panels // 2, 8)
    beta = np.linspace(0.0, math.pi, n + 1)
    xs = 0.5 * (1.0 - np.cos(beta))
    x0, x1 = float(p[le, 0]), float(p[0, 0])
    xs = x0 + (x1 - x0) * xs

    def along(surf: np.ndarray, xq: np.ndarray) -> np.ndarray:
        order = np.argsort(surf[:, 0])
        sx, sy = surf[order, 0], surf[order, 1]
        return np.interp(xq, sx, sy)

    yl = along(lower, xs)
    yu = along(upper, xs)
    low = np.column_stack([xs[::-1], yl[::-1]])            # TE -> LE
    up = np.column_stack([xs[1:], yu[1:]])                 # LE -> TE
    nodes = np.vstack([low, up])
    nodes[-1] = nodes[0] = [x1, 0.5 * (yl[-1] + yu[-1])]   # a closed (sharp) trailing edge
    return nodes


@dataclass
class PanelSolution:
    alpha_deg: float
    cl: float
    cm_quarter: float
    x: np.ndarray            # control points
    y: np.ndarray
    cp: np.ndarray
    upper: np.ndarray        # mask of upper-surface control points
    vt: np.ndarray = None    # signed surface speed (along the clockwise node order), V = 1
    q: np.ndarray = None     # source strength per panel (for field velocities)
    gamma: float = 0.0       # vortex strength (the same on every panel)


def solve(nodes: np.ndarray, alpha_deg: float) -> PanelSolution:
    """Hess-Smith solution at one angle of attack (free stream speed 1, chord = the x extent)."""
    xn, yn = nodes[:, 0], nodes[:, 1]
    n = len(nodes) - 1
    xc, yc = 0.5 * (xn[:-1] + xn[1:]), 0.5 * (yn[:-1] + yn[1:])
    dx, dy = np.diff(xn), np.diff(yn)
    length = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)
    # geometry between control point i and the nodes of panel j
    rx0 = xc[:, None] - xn[None, :-1]
    ry0 = yc[:, None] - yn[None, :-1]
    rx1 = xc[:, None] - xn[None, 1:]
    ry1 = yc[:, None] - yn[None, 1:]
    r0 = np.hypot(rx0, ry0)
    r1 = np.hypot(rx1, ry1)
    beta = np.arctan2(ry1 * rx0 - rx1 * ry0, rx1 * rx0 + ry1 * ry0)       # angle panel j subtends at i
    np.fill_diagonal(beta, math.pi)
    lnr = np.log(r1 / r0)
    np.fill_diagonal(lnr, 0.0)
    d = th[:, None] - th[None, :]
    s, c = np.sin(d), np.cos(d)
    tp = 1.0 / (2.0 * math.pi)
    an_src = tp * (s * lnr + c * beta)          # normal velocity at i from a unit source on j
    at_src = tp * (s * beta - c * lnr)          # tangential
    an_vor = tp * (c * lnr - s * beta)          # unit vortex on j
    at_vor = tp * (s * lnr + c * beta)
    a = math.radians(alpha_deg)
    m = np.zeros((n + 1, n + 1))
    rhs = np.zeros(n + 1)
    m[:n, :n] = an_src
    m[:n, n] = an_vor.sum(axis=1)
    rhs[:n] = -np.sin(a - th)
    # Kutta: equal tangential speed (opposite directions) on the first and last panels
    m[n, :n] = at_src[0] + at_src[-1]
    m[n, n] = at_vor[0].sum() + at_vor[-1].sum()
    rhs[n] = -math.cos(a - th[0]) - math.cos(a - th[-1])
    sol = np.linalg.solve(m, rhs)
    q, gam = sol[:n], sol[n]
    vt = at_src @ q + gam * at_vor.sum(axis=1) + np.cos(a - th)
    cp = 1.0 - vt * vt
    chord = float(xn.max() - xn.min())
    cl = 2.0 * gam * float(length.sum()) / chord
    # moment about the quarter chord from the pressure forces (nose-up positive)
    nx, ny = -np.sin(th), np.cos(th)                     # outward normals (clockwise nodes)
    fx, fy = -cp * length * nx, -cp * length * ny
    x0 = float(xn.min()) + 0.25 * chord
    cm = float(np.sum(-(xc - x0) * fy + yc * fx)) / chord ** 2
    le = int(np.argmin(xc))
    upper = np.arange(n) > le
    return PanelSolution(alpha_deg, cl, cm, xc, yc, cp, upper, vt, q, float(gam))


def field_velocity(nodes: np.ndarray, sol: PanelSolution, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flow velocity (u, v) at points (x, y) off the surface, free stream speed 1 at ``sol.alpha_deg``."""
    xn, yn = nodes[:, 0], nodes[:, 1]
    th = np.arctan2(np.diff(yn), np.diff(xn))
    x = np.asarray(x, float)[:, None]
    y = np.asarray(y, float)[:, None]
    rx0, ry0 = x - xn[None, :-1], y - yn[None, :-1]
    rx1, ry1 = x - xn[None, 1:], y - yn[None, 1:]
    beta = np.arctan2(ry1 * rx0 - rx1 * ry0, rx1 * rx0 + ry1 * ry0)
    lnr = 0.5 * np.log((rx1 * rx1 + ry1 * ry1) / np.maximum(rx0 * rx0 + ry0 * ry0, 1e-300))
    # panel-frame velocities of unit sources (−ln r1/r0, β)/2π and the vortex (β, ln r1/r0)/2π
    us = (-lnr * sol.q + beta * sol.gamma) / (2.0 * math.pi)
    un = (beta * sol.q + lnr * sol.gamma) / (2.0 * math.pi)
    c, s = np.cos(th), np.sin(th)
    a = math.radians(sol.alpha_deg)
    u = math.cos(a) + np.sum(us * c - un * s, axis=1)
    v = math.sin(a) + np.sum(us * s + un * c, axis=1)
    return u, v


def thickness(nodes: np.ndarray) -> float:
    """Maximum thickness / chord."""
    le = int(np.argmin(nodes[:, 0]))
    low, up = nodes[:le + 1], nodes[le:]
    xs = np.linspace(nodes[:, 0].min(), nodes[:, 0].max(), 200)
    yl = np.interp(xs, low[::-1, 0], low[::-1, 1])
    yu = np.interp(xs, up[:, 0], up[:, 1])
    return float(np.max(yu - yl)) / float(np.ptp(nodes[:, 0]))


def profile_drag(reynolds: float, t_c: float, cl: float = 0.0) -> float:
    """Skin friction on both surfaces with a thickness form factor; laminar below Re 5×10⁵, mixed above
    (Prandtl-Schlichting with the laminar run subtracted). A mild lift term (∝ CL²) gives the bucket shape."""
    re = max(reynolds, 1e3)
    if re < 5e5:
        cf = 1.328 / math.sqrt(re)
    else:
        cf = 0.455 / math.log10(re) ** 2.58 - 1700.0 / re
    form = 1.0 + 2.0 * t_c + 60.0 * t_c ** 4
    return 2.0 * cf * form * (1.0 + 0.25 * cl * cl)


#: Boundary-layer "decambering": measured lift slopes are about 0.9 × the inviscid ones at chord Reynolds numbers
#: of 10⁶-10⁷ (Abbott & von Doenhoff), so the viscous estimate scales the inviscid lift by this factor.
VISCOUS_LIFT_FACTOR = 0.9


def stall_delta_cp(reynolds: float) -> float:
    """Valarezo-Chin limit of Cp_TE - Cp_min at stall (low Mach), against the chord Reynolds number."""
    lr = math.log10(min(max(reynolds, 1e5), 2e7))
    return float(np.interp(lr, [5.0, 6.0, math.log10(3e6), 7.0, math.log10(2e7)], [6.0, 10.0, 12.5, 14.0, 14.5]))


@dataclass
class Polar:
    alpha: np.ndarray
    cl: np.ndarray           # viscous estimate (VISCOUS_LIFT_FACTOR × inviscid)
    cl_inviscid: np.ndarray
    cd: np.ndarray
    cm: np.ndarray
    delta_cp: np.ndarray     # Cp_TE - Cp_min (the suction peak's pressure recovery)
    t_c: float
    cl_alpha: float          # per radian
    alpha_zero_lift: float   # degrees
    stall_alpha: float       # degrees (nan if not reached in the sweep)
    cl_max: float            # viscous estimate; nan if not reached
    stall_negative: float    # degrees, the negative-α stall (nan if not reached)
    layers: list = None      # boundary layers per angle (viscous polar)
    m_crit: np.ndarray = None  # critical Mach number per angle
    mach: float = 0.0


def karman_tsien(cp0: np.ndarray | float, mach: float) -> np.ndarray | float:
    """Kármán-Tsien: incompressible Cp -> Cp at free-stream Mach ``mach`` (subcritical)."""
    if mach <= 1e-6:
        return cp0
    b = math.sqrt(max(1.0 - mach * mach, 1e-6))
    return cp0 / (b + mach * mach / (1.0 + b) * np.asarray(cp0) / 2.0)


def sonic_cp(mach: float, gamma: float = 1.4) -> float:
    """Cp where the local flow reaches Mach 1."""
    if mach <= 1e-6:
        return -math.inf
    return 2.0 / (gamma * mach * mach) * (((2.0 + (gamma - 1.0) * mach * mach) / (gamma + 1.0))
                                          ** (gamma / (gamma - 1.0)) - 1.0)


def critical_mach(cp_min0: float) -> float:
    """Free-stream Mach number at which the suction peak ``cp_min0`` (incompressible) first turns sonic."""
    if cp_min0 >= 0.0:
        return 1.0
    lo, hi = 0.01, 0.999
    for _ in range(80):
        m = 0.5 * (lo + hi)
        if karman_tsien(cp_min0, m) > sonic_cp(m):
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


def wave_drag(mach: float, m_crit: float) -> float:
    """Lock's empirical wave drag beyond the critical Mach number: 20 (M − M_crit)⁴."""
    return 20.0 * max(mach - m_crit, 0.0) ** 4


def kirchhoff_factor(f: float) -> float:
    """Lift fraction with trailing-edge separation at x/c = f (Kirchhoff flow, as in Beddoes-Leishman)."""
    f = min(max(f, 0.0), 1.0)
    return ((1.0 + math.sqrt(f)) / 2.0) ** 2


def polar(nodes: np.ndarray, alphas: np.ndarray, reynolds: float, viscous: bool = True,
          trip_upper: float | None = None, trip_lower: float | None = None, mach: float = 0.0) -> Polar:
    """Lift, drag and moment across ``alphas``. With ``viscous`` (the default) an integral boundary layer
    (:mod:`core.boundary_layer`) gives the profile drag (Squire-Young), transition and turbulent separation;
    separation reduces the lift through the Kirchhoff relation (trailing-edge stall), and the Valarezo-Chin
    pressure-recovery limit adds leading-edge stall. Without ``viscous``: the older skin-friction estimate."""
    from core import boundary_layer as bl

    alphas = np.asarray(alphas, float)
    tc = thickness(nodes)
    sols = [solve(nodes, float(a)) for a in alphas]
    cl_inv = np.array([s.cl for s in sols])
    cm = np.array([s.cm_quarter for s in sols])
    dcp = np.array([0.5 * (s.cp[0] + s.cp[-1]) - float(s.cp.min()) for s in sols])
    lim = stall_delta_cp(reynolds)
    k = np.argsort(np.abs(alphas))[:2]
    a0 = float(alphas[k[0]] - math.degrees(cl_inv[k[0]] / ((cl_inv[k[1]] - cl_inv[k[0]]) /
                                                          math.radians(alphas[k[1]] - alphas[k[0]]))))         if len(alphas) > 1 and abs(cl_inv[k[1]] - cl_inv[k[0]]) > 1e-12 else 0.0
    layers: list = []
    if viscous:
        cl = np.empty_like(cl_inv)
        cd = np.empty_like(cl_inv)
        for i, s in enumerate(sols):
            b = bl.analyse(s, reynolds, trip_upper, trip_lower)
            layers.append(b)
            up = alphas[i] >= a0
            f = b.upper.separation_x if up else b.lower.separation_x
            if dcp[i] > lim:                                   # leading-edge stall: the suction peak collapses
                f = min(f, max(0.0, 1.0 - (dcp[i] - lim) / (0.3 * lim)))
            cl[i] = VISCOUS_LIFT_FACTOR * cl_inv[i] * kirchhoff_factor(f)
            cd[i] = b.cd + 0.08 * (1.0 - min(f, 1.0)) ** 1.5           # separated wake (beyond Squire-Young)
    else:
        cl = VISCOUS_LIFT_FACTOR * cl_inv
        cd = np.array([profile_drag(reynolds, tc, c) for c in cl]) + 0.015 * np.clip(dcp / lim, 0.0, 1.5) ** 6
    slope = float((cl[k[1]] - cl[k[0]]) / math.radians(alphas[k[1]] - alphas[k[0]])) if len(alphas) > 1 else 0.0
    st, clm, neg = math.nan, math.nan, math.nan
    pos = alphas > a0
    if viscous:
        if pos.sum() > 2:
            i = int(np.argmax(np.where(pos, cl, -np.inf)))
            if i < len(alphas) - 1:                            # a real maximum inside the sweep
                st, clm = float(alphas[i]), float(cl[i])
        if (~pos).sum() > 2:
            i = int(np.argmin(np.where(~pos, cl, np.inf)))
            if i > 0:
                neg = float(alphas[i])
    else:
        for i in range(1, len(alphas)):
            if pos[i] and pos[i - 1] and dcp[i - 1] < lim <= dcp[i]:
                f = (lim - dcp[i - 1]) / (dcp[i] - dcp[i - 1])
                st = float(alphas[i - 1] + f * (alphas[i] - alphas[i - 1]))
                clm = float(cl[i - 1] + f * (cl[i] - cl[i - 1]))
                break
        for i in range(len(alphas) - 1, 0, -1):
            if not pos[i] and not pos[i - 1] and dcp[i] < lim <= dcp[i - 1]:
                f = (lim - dcp[i]) / (dcp[i - 1] - dcp[i])
                neg = float(alphas[i] + f * (alphas[i - 1] - alphas[i]))
                break
    m_crit = np.array([critical_mach(float(sv.cp.min())) for sv in sols])
    if mach > 1e-3:                               # subsonic compressibility (Prandtl-Glauert on the loads)
        beta = math.sqrt(max(1.0 - mach * mach, 0.04))
        cl, cl_inv, cm = cl / beta, cl_inv / beta, cm / beta
        cd = cd + np.array([wave_drag(mach, mc) for mc in m_crit])
        slope /= beta
    out = Polar(alphas, cl, cl_inv, cd, cm, dcp, tc, slope, a0, st, clm / math.sqrt(max(1.0 - mach * mach, 0.04))
                if mach > 1e-3 and clm == clm else clm, neg)
    out.layers = layers
    out.m_crit = m_crit
    out.mach = mach
    return out


__all__ = ["prepare", "solve", "PanelSolution", "thickness", "profile_drag", "polar", "Polar", "stall_delta_cp",
           "kirchhoff_factor", "karman_tsien", "sonic_cp", "critical_mach", "wave_drag"]
