"""Transonic airfoils: the transonic small-disturbance (TSD) equation solved with Murman-Cole type-dependent
differencing, which captures shock waves, plus the drag-rise picture against Mach number.

    [(1 − M²) φx − (γ+1)/2 M² φx²]x + φyy = 0          (conservative form)

φ is the disturbance potential (in units of U∞ c), Cp = −2 φx. Boundary conditions are thin-airfoil ones
applied on the slit y = 0±: φy = dyu/dx − α on the upper side, dyl/dx − α below. Ahead of the airfoil the two
half-planes are continuous; across the wake φ jumps by the circulation Γ (the Kutta condition), CL = 2Γ. The
far field is the compressible vortex φ = −Γ/(2π) atan2(−βy, −x). Elliptic points use central differences,
hyperbolic points (local Mach > 1) backward ones, with Murman's shock-point operator so the shocks satisfy the
conservation law. Line relaxation (columns, upstream to downstream).

Limits: the small-disturbance assumptions (thin airfoils, small angles, isentropic shocks: strong shocks,
M_local ≳ 1.3, are overpredicted); no boundary layer. Shocks sit ahead of full-potential / Euler solutions and the
wave drag (surface pressure drag with shocks present) is roughly half of Euler values: use the trend and the
drag-divergence Mach number, not the absolute drag.
"""

from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass, field

import numpy as np

GAMMA = 1.4


def naca4(code: str, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Upper and lower surface heights of a NACA 4-digit section (unit chord) at stations ``x``."""
    code = code.strip().upper().replace("NACA", "").strip()
    if len(code) != 4 or not code.isdigit():
        raise ValueError(f"Not a NACA 4-digit code: {code!r}")
    m, p, t = int(code[0]) / 100.0, int(code[1]) / 10.0, int(code[2:]) / 100.0
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    if m > 0 and p > 0:
        yc = np.where(x < p, m / p ** 2 * (2 * p * x - x ** 2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2))
    else:
        yc = np.zeros_like(x)
    return yc + yt, yc - yt


@dataclass
class TSDResult:
    mach: float
    alpha_deg: float
    cl: float
    cd_wave: float
    cp_min: float
    cp_star: float
    supersonic_points: int
    iterations: int
    residual: float
    x: np.ndarray = field(repr=False)
    cp_upper: np.ndarray = field(repr=False)
    cp_lower: np.ndarray = field(repr=False)
    shock_x: float = math.nan            # upper-surface shock position (x/c), nan if none


def _x_grid(n_air: int, x_up: float = 6.0, x_down: float = 6.0, ratio: float = 1.18) -> tuple[np.ndarray, int, int]:
    dx = 1.0 / n_air
    air = (np.arange(n_air) + 0.5) * dx                          # mid-cell stations: never exactly at the LE
    up, h = [], dx
    x = air[0]
    while x > -x_up:
        x -= h
        up.append(x)
        h *= ratio
    down, h, x = [], dx, air[-1]
    while x < 1.0 + x_down:
        x += h
        down.append(x)
        h *= ratio
    xs = np.concatenate([np.array(up[::-1]), air, np.array(down)])
    i_le = len(up)
    return xs, i_le, i_le + n_air - 1


def _y_grid(h: float, n_half: int, ratio: float = 1.2) -> np.ndarray:
    yp = [0.5 * h]
    step = h
    for _ in range(n_half - 1):
        yp.append(yp[-1] + step)
        step *= ratio
    yp = np.array(yp)
    return np.concatenate([-yp[::-1], yp])


def _flux(k1, k2, u):
    return k1 * u - k2 * u * u


def _sweep(phi, xs, ys, jn, i_le, i_te, su, sl, gam, k1, k2, omega):
    """One line-relaxation sweep over the columns (upstream to downstream) in delta form: each column solves
    M Δ = −R with R the exact Murman-Cole residual and M a diagonally dominant approximation of its Jacobian,
    so the converged solution satisfies the conservative equations whatever M is. Returns the largest change."""
    nx, ny = phi.shape
    hs = ys[jn] - ys[jn - 1]
    span_n = 0.5 * (ys[jn + 1] - ys[jn]) + 0.5 * hs
    span_m = 0.5 * (ys[jn - 1] - ys[jn - 2]) + 0.5 * hs
    lo = np.zeros(ny)
    di = np.zeros(ny)
    up = np.zeros(ny)
    rhs = np.zeros(ny)
    cp_ = np.zeros(ny)
    dp_ = np.zeros(ny)
    change = 0.0
    for i in range(1, nx - 1):
        dxm = xs[i] - xs[i - 1]
        dxp = xs[i + 1] - xs[i]
        dxc = 0.5 * (xs[i + 1] - xs[i - 1])
        on_air = i_le <= i <= i_te
        for j in range(ny):
            if j == 0 or j == ny - 1:
                lo[j] = 0.0
                up[j] = 0.0
                di[j] = 1.0
                rhs[j] = 0.0
                continue
            u_p = (phi[i + 1, j] - phi[i, j]) / dxp
            u_m = (phi[i, j] - phi[i - 1, j]) / dxm
            a_p = k1 - 2.0 * k2 * u_p
            a_m = k1 - 2.0 * k2 * u_m
            hyp_i = (k1 - 2.0 * k2 * (phi[i + 1, j] - phi[i - 1, j]) / (xs[i + 1] - xs[i - 1])) < 0.0
            hyp_m = False
            if i >= 2:
                hyp_m = (k1 - 2.0 * k2 * (phi[i, j] - phi[i - 2, j]) / (xs[i] - xs[i - 2])) < 0.0
            res = 0.0
            d = 0.0
            if not hyp_i:
                res += (_flux(k1, k2, u_p) - _flux(k1, k2, u_m)) / dxc
                d -= (abs(a_p) / dxp + abs(a_m) / dxm) / dxc
            if hyp_m:
                dxm2 = xs[i - 1] - xs[i - 2]
                dxc_m = 0.5 * (xs[i] - xs[i - 2])
                u_m2 = (phi[i - 1, j] - phi[i - 2, j]) / dxm2
                res += (_flux(k1, k2, u_m) - _flux(k1, k2, u_m2)) / dxc_m
                d -= abs(a_m) / dxm / dxc_m
            if hyp_i and not hyp_m:
                d -= abs(a_m) / dxm / dxc               # sonic point: damping only
            # y operator with the slit between rows jn-1 and jn
            c_lo = 0.0
            c_up = 0.0
            if j != jn and j != jn - 1:
                span = 0.5 * (ys[j + 1] - ys[j - 1])
                c_lo = 1.0 / ((ys[j] - ys[j - 1]) * span)
                c_up = 1.0 / ((ys[j + 1] - ys[j]) * span)
                res += c_lo * (phi[i, j - 1] - phi[i, j]) + c_up * (phi[i, j + 1] - phi[i, j])
                d -= c_lo + c_up
            elif j == jn:
                c_up = 1.0 / ((ys[jn + 1] - ys[jn]) * span_n)
                res += c_up * (phi[i, jn + 1] - phi[i, jn])
                d -= c_up
                if on_air:
                    res -= su[i - i_le] / span_n
                else:
                    jump = gam if i > i_te else 0.0
                    c_lo = 1.0 / (hs * span_n)
                    res -= c_lo * (phi[i, jn] - phi[i, jn - 1] - jump)
                    d -= c_lo
            else:
                c_lo = 1.0 / ((ys[jn - 1] - ys[jn - 2]) * span_m)
                res -= c_lo * (phi[i, jn - 1] - phi[i, jn - 2])
                d -= c_lo
                if on_air:
                    res += sl[i - i_le] / span_m
                else:
                    jump = gam if i > i_te else 0.0
                    c_up = 1.0 / (hs * span_m)
                    res += c_up * (phi[i, jn] - phi[i, jn - 1] - jump)
                    d -= c_up
            lo[j] = c_lo
            up[j] = c_up
            di[j] = d
            rhs[j] = -res
        # Thomas algorithm for the corrections, then relax (over-relaxed only well inside subsonic flow)
        cp_[0] = up[0] / di[0]
        dp_[0] = rhs[0] / di[0]
        for j in range(1, ny):
            m = di[j] - lo[j] * cp_[j - 1]
            cp_[j] = up[j] / m
            dp_[j] = (rhs[j] - lo[j] * dp_[j - 1]) / m
        corr = dp_[ny - 1]
        for j in range(ny - 1, -1, -1):
            if j < ny - 1:
                corr = dp_[j] - cp_[j] * corr
            a_loc = k1 - 2.0 * k2 * (phi[i + 1, j] - phi[i - 1, j]) / (xs[i + 1] - xs[i - 1])
            w = 1.0 + (omega - 1.0) * min(max(a_loc / k1 * 2.0 - 0.5, 0.0), 1.0)
            delta = w * corr
            phi[i, j] += delta
            if not (abs(delta) <= change):
                change = abs(delta)
    return change


try:
    if os.environ.get("AEROFLOW_NO_NUMBA", "").strip() in ("", "0", "false", "False"):
        from numba import njit

        _flux = njit(cache=True, inline="always")(_flux)
        _sweep = njit(cache=True)(_sweep)
except Exception:  # noqa: BLE001 - numba missing or broken: the plain-Python sweep works, slowly
    pass


@functools.lru_cache(maxsize=64)
def _subsonic_drag_error(code: str, alpha_deg: float, n_air: int) -> float:
    """β × the surface-pressure drag at Mach 0.5, where the exact answer is zero (the discretisation's leading-edge
    suction deficit), to subtract from the pressure drag at higher Mach numbers."""
    r = solve(code, 0.5, alpha_deg, n_air)
    eps = 1e-4
    yu_p, yl_p = naca4(code, np.clip(r.x + eps, 0, 1))
    yu_m, yl_m = naca4(code, np.clip(r.x - eps, 0, 1))
    a = math.radians(alpha_deg)
    su = np.clip((yu_p - yu_m) / (2 * eps), -0.6, 0.6) - a
    sl = np.clip((yl_p - yl_m) / (2 * eps), -0.6, 0.6) - a
    return float(np.sum(r.cp_upper * su - r.cp_lower * sl) / n_air) * math.sqrt(0.75)


def solve(code: str = "0012", mach: float = 0.8, alpha_deg: float = 0.0, n_air: int = 50,
          max_iter: int = 3000, tol: float = 1e-6, omega: float = 1.7) -> TSDResult:
    if not 0.05 <= mach < 0.98:
        raise ValueError("The small-disturbance solver covers Mach 0.05 to 0.98.")
    alpha = math.radians(alpha_deg)
    beta = math.sqrt(1.0 - mach ** 2)
    xs, i_le, i_te = _x_grid(n_air)
    ys = _y_grid(0.5 / n_air, 28)
    ny = len(ys)
    jn = ny // 2                       # first row above the slit (row jn-1 is the first below)
    xa = xs[i_le:i_te + 1]
    eps = 1e-4
    yu_p, yl_p = naca4(code, np.clip(xa + eps, 0, 1))
    yu_m, yl_m = naca4(code, np.clip(xa - eps, 0, 1))
    su = np.clip((yu_p - yu_m) / (2 * eps), -0.6, 0.6) - alpha
    sl = np.clip((yl_p - yl_m) / (2 * eps), -0.6, 0.6) - alpha
    phi = np.zeros((len(xs), ny))
    gam = 0.0
    k1 = 1.0 - mach ** 2
    k2 = 0.5 * (GAMMA + 1.0) * mach ** 2
    hs = ys[jn] - ys[jn - 1]
    change = math.inf
    it = 0
    for it in range(1, max_iter + 1):
        gam_old = gam
        far = -gam / (2 * math.pi) * np.arctan2(-beta * ys[None, :], -xs[:, None])
        phi[0, :] = far[0, :]
        phi[:, 0] = far[:, 0]
        phi[:, -1] = far[:, -1]
        change = _sweep(phi, xs, ys, jn, i_le, i_te, su, sl, gam, k1, k2, omega)
        phi[-1] = phi[-2]
        upper_te = phi[i_te, jn] - 0.5 * hs * su[-1]
        lower_te = phi[i_te, jn - 1] + 0.5 * hs * sl[-1]
        gam = 0.5 * gam_old + 0.5 * (upper_te - lower_te)
        if not math.isfinite(change):
            raise ArithmeticError("The transonic solution diverged; lower the Mach number or the angle.")
        if it > 30 and change < tol and abs(gam - gam_old) < tol:
            break
    # surface pressures (φx on the rows next to the slit)
    pu = phi[i_le - 1:i_te + 2, jn] - 0.5 * hs * np.r_[su[0], su, su[-1]]
    pl = phi[i_le - 1:i_te + 2, jn - 1] + 0.5 * hs * np.r_[sl[0], sl, sl[-1]]
    xe = xs[i_le - 1:i_te + 2]
    cpu = -2.0 * (pu[2:] - pu[:-2]) / (xe[2:] - xe[:-2])
    cpl = -2.0 * (pl[2:] - pl[:-2]) / (xe[2:] - xe[:-2])
    cl = 2.0 * gam
    # wave drag from the entropy rise through the shocks (Oswatitsch, weak normal shocks in TSD form):
    # CD = (γ+1) M⁴ / 6 ∫ [φx]³ dy over every shock crossing
    uc = (phi[2:] - phi[:-2]) / (xs[2:] - xs[:-2])[:, None]
    u_star = k1 / (2.0 * k2)
    dy = np.gradient(ys)
    cd = 0.0
    hyp = uc > u_star
    for j in range(ny):
        for k in np.nonzero(hyp[:-1, j] & ~hyp[1:, j])[0]:
            a, b = max(k - 1, 0), min(k + 3, uc.shape[0] - 1)
            jump = float(np.max(uc[a:k + 1, j]) - np.min(uc[k + 1:b + 1, j]))
            if jump > 0:
                cd += jump ** 3 * dy[j]
    cd *= (GAMMA + 1.0) * mach ** 4 / 6.0
    if cd > 0.0 and mach > 0.5:                # (0.5 is the baseline itself)
        # with shocks, report the surface-pressure drag instead (about 1.5× the entropy estimate, nearer Euler
        # results), less its subsonic leading-edge error, which scales with 1/β (Prandtl-Glauert)
        cd_p = float(np.sum(cpu * su - cpl * sl) / n_air)
        cd = max(cd, cd_p - _subsonic_drag_error(code, alpha_deg, n_air) / beta)
    cp_star = -2.0 * u_star
    shock = math.nan
    jumps = np.diff(cpu)
    if jumps.size and np.any(cpu < cp_star):
        k = int(np.argmax(jumps))
        if jumps[k] > 0.1 and cpu[k] < cp_star:
            shock = float(0.5 * (xa[k] + xa[k + 1]))
    return TSDResult(mach, alpha_deg, cl, float(cd), float(min(cpu.min(), cpl.min())), cp_star, int(np.sum(hyp)), it,
                     float(change), xa, cpu, cpl, shock)


def korn_mdd(t_c: float, cl: float, kappa: float = 0.87) -> float:
    """Drag-divergence Mach number by the Korn equation (κ ≈ 0.87 conventional, 0.95 supercritical)."""
    return kappa - t_c - 0.1 * cl


def mach_sweep(code: str = "0012", alpha_deg: float = 0.0, machs: np.ndarray | None = None, n_air: int = 40):
    machs = np.linspace(0.5, 0.86, 10) if machs is None else machs
    out = {"mach": [], "cl": [], "cd": []}
    for m in machs:
        r = solve(code, float(m), alpha_deg, n_air=n_air, max_iter=1500, tol=1e-5)
        out["mach"].append(m)
        out["cl"].append(r.cl)
        out["cd"].append(r.cd_wave)
    return {k: np.array(v) for k, v in out.items()}
