"""In-flight icing of an airfoil: droplet collection, rime or glaze growth at the leading edge, the iced shape and
the aerodynamic penalty. A first estimate in the spirit of the classic hand methods, not a LEWICE replacement.

* **Collection** by droplet trajectories: droplets start upstream with the air, are dragged along by the panel
  method's potential flow (Schiller-Naumann drag, inertia parameter K = ρw d² V / (18 μ c)) and either hit the
  section or miss it. The local collection efficiency is β = dy0/ds (spacing far upstream over spacing on the
  surface); the outermost hits are the impingement limits and E is the caught water over the frontal height.
* **Freezing fraction** (Messinger balance at the stagnation point, surface at 0 °C):
  n = [h (Tf − Tr) + ṁ cw (Tf − T∞) − ṁ V²/2] / (ṁ Lf), clipped to 0…1; n = 1 is rime, n < 1 glaze, whose
  unfrozen water runs back and freezes near the impingement limits (horns).
* **Penalty**: maximum-lift loss and drag rise from the ice height k/c, fitted to the trends of Bragg, Broeren &
  Blumenthal (2005): ΔCLmax/CLmax ≈ 0.2 + 0.11 log10((k/c)/10⁻⁴), CD_iced / CD ≈ 1 + 50 √(k/c).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

RHO_W = 1000.0
LF = 334e3                 # J/kg, latent heat of fusion
CW = 4218.0                # J/(kg K), supercooled water
CP_AIR = 1005.0
TF = 273.15


@dataclass
class IcingResult:
    k_inertia: float
    collection_efficiency: float         # total E
    beta0: float                         # local efficiency at the stagnation point
    impingement_limit: float             # s/c either side of the stagnation point
    freezing_fraction: float
    ice_type: str                        # rime / mixed / glaze
    max_thickness: float                 # m
    ice_mass_per_span: float             # kg/m
    k_over_c: float
    clmax_loss: float                    # fraction of CLmax
    drag_factor: float
    clean: np.ndarray = field(repr=False)          # outline (x, y) in m
    iced: np.ndarray = field(repr=False)
    s_over_c: np.ndarray = field(repr=False)
    beta: np.ndarray = field(repr=False)


def _air(temp_c: float, pressure: float) -> tuple[float, float, float]:
    t = temp_c + TF
    rho = pressure / (287.05 * t)
    mu = 1.458e-6 * t ** 1.5 / (t + 110.4)
    k = 2.64638e-3 * t ** 1.5 / (t + 245.4 * 10 ** (-12 / t))
    return rho, mu, k


def surface_coordinate(outline: np.ndarray) -> np.ndarray:
    """Arc length s/c of each outline point from the leading edge, positive over the upper surface."""
    p = np.asarray(outline, float)
    le = int(np.argmin(p[:, 0]))
    seg = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    s = seg - seg[le]
    up = p[min(le + 1, len(p) - 1), 1] >= p[max(le - 1, 0), 1]       # the outline runs up after the LE
    return s if up else -s


def _crossing_s(poly, p: np.ndarray, s_nodes: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Surface coordinate where the step a → b (a outside, b inside) crosses the outline."""
    for _ in range(20):                                       # bisection to the surface
        m = 0.5 * (a + b)
        if poly.contains_point(m):
            b = m
        else:
            a = m
    d = p[1:] - p[:-1]
    t = np.clip(np.einsum("ij,ij->i", a - p[:-1], d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-30), 0.0, 1.0)
    k = int(np.argmin(np.hypot(*(p[:-1] + t[:, None] * d - a).T)))
    return float(s_nodes[k] + t[k] * (s_nodes[k + 1] - s_nodes[k]))


def _trajectories(outline: np.ndarray, k: float, re_per_slip: float, n: int = 120,
                  alpha_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Droplets released 3 chords upstream: a coarse pass finds the band of starting heights that hits, a fine pass
    fills it with ``n`` droplets. Returns the hit positions s/c and starting heights y0/c of the fine pass (sorted
    by s) and the surface coordinate of every outline point."""
    from matplotlib.path import Path as MPath

    from core import panel

    nodes = panel.prepare(outline, 140)
    sol = panel.solve(nodes, alpha_deg)
    p = np.asarray(outline, float)
    s_nodes = surface_coordinate(p)
    poly = MPath(p)
    a = math.radians(alpha_deg)

    def run(y0: np.ndarray) -> np.ndarray:
        m = len(y0)
        pos = np.column_stack([np.full(m, -3.0), y0])
        vel = np.tile([math.cos(a), math.sin(a)], (m, 1))
        alive = np.ones(m, bool)
        hit_s = np.full(m, np.nan)
        for _ in range(4000):
            idx = np.nonzero(alive)[0]
            if idx.size == 0:
                break
            x = pos[idx]
            dt = np.where(x[:, 0] < -0.4, 0.02, np.where(x[:, 0] < 0.2, 0.002, 0.005))[:, None]
            u, v = panel.field_velocity(nodes, sol, x[:, 0], x[:, 1])
            air = np.column_stack([u, v])
            slip = np.linalg.norm(air - vel[idx], axis=1)
            f = 1.0 + 0.15 * (re_per_slip * slip) ** 0.687            # Schiller-Naumann drag correction
            decay = np.exp(-f[:, None] * dt / max(k, 1e-9))           # exact for the local air: stable for any K
            vel[idx] = air + (vel[idx] - air) * decay
            new = x + vel[idx] * dt
            inside = poly.contains_points(new)
            for j, i in enumerate(idx):
                if inside[j]:
                    hit_s[i] = _crossing_s(poly, p, s_nodes, x[j], new[j])
                    alive[i] = False
            pos[idx] = new
            alive[idx[new[:, 0] > 1.1]] = False
        return hit_s

    centre = -3.0 * math.tan(a)
    coarse = centre + np.linspace(-0.3, 0.3, 61)
    hits = np.isfinite(run(coarse))
    if not hits.any():
        return np.array([]), np.array([]), s_nodes
    step = coarse[1] - coarse[0]
    lo, hi = coarse[hits].min() - step, coarse[hits].max() + step
    y0 = np.linspace(lo, hi, n)
    hit_s = run(y0)
    ok = np.isfinite(hit_s)
    order = np.argsort(hit_s[ok])
    return hit_s[ok][order], y0[ok][order], s_nodes


def accrete(outline: np.ndarray, chord: float, speed: float, lwc_g_m3: float, mvd_um: float, temp_c: float,
            minutes: float, pressure: float = 70e3, t_c: float = 0.12) -> IcingResult:
    """Ice on an airfoil of unit-chord ``outline`` scaled to ``chord`` after ``minutes`` in the cloud."""
    rho, mu, k_air = _air(temp_c, pressure)
    d = mvd_um * 1e-6
    lwc = lwc_g_m3 * 1e-3
    kin = RHO_W * d * d * speed / (18.0 * mu * chord)
    s_hit, y_hit, s_of_nodes = _trajectories(outline, kin, rho * speed * d / mu)
    if len(s_hit) >= 3:
        # each droplet carries the water of its starting strip (dy0) to where it hits: a histogram on a uniform
        # grid along the surface (mass-conserving), lightly smoothed, then read at the outline's points
        dy0 = float(np.median(np.diff(np.sort(y_hit))))
        e_total = len(y_hit) * dy0 / t_c
        s_lo, s_hi = float(s_hit.min()), float(s_hit.max())
        edges = np.linspace(s_lo - 0.002, s_hi + 0.002, 25)
        water, _ = np.histogram(s_hit, bins=edges)
        beta_bins = np.convolve(water * dy0, [0.25, 0.5, 0.25], mode="same") / np.diff(edges)
        centres = 0.5 * (edges[1:] + edges[:-1])
        beta_nodes = np.interp(s_of_nodes, centres, beta_bins, left=0.0, right=0.0)
    else:                                    # tiny droplets: they all follow the air around the section
        e_total, s_lo, s_hi, beta_nodes = 0.0, 0.0, 0.0, np.zeros_like(s_of_nodes)
    s_lim = max(abs(s_lo), abs(s_hi))
    beta0 = float(np.max(beta_nodes)) if beta_nodes.size else 0.0
    # stagnation-point heat balance
    tr = temp_c + TF + 0.89 * speed ** 2 / (2.0 * CP_AIR)
    r_le = 1.1019 * t_c ** 2 * chord
    re_le = rho * speed * 2.0 * r_le / mu
    h = 1.14 * k_air / (2.0 * r_le) * math.sqrt(max(re_le, 1.0)) * 0.71 ** 0.4
    m_imp = max(lwc * speed * beta0, 1e-9)
    n = (h * (TF - tr) + m_imp * (CW * (TF - (temp_c + TF)) - 0.5 * speed ** 2)) / (m_imp * LF)
    n = float(min(max(n, 0.0), 1.0))
    ice_type = "rime" if n > 0.95 else ("mixed" if n > 0.6 else "glaze")
    rho_ice = 880.0 if ice_type == "rime" else 917.0
    seconds = minutes * 60.0
    p = np.asarray(outline, float)
    seg = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))] * chord
    s = s_of_nodes
    beta = beta_nodes
    # glaze: the unfrozen water freezes as horns near 0.6 s_lim on both sides
    runback = (1.0 - n) * beta0 * np.exp(-(((np.abs(s) - 0.6 * s_lim) / (0.18 * max(s_lim, 1e-3))) ** 2))
    growth = lwc * speed * (n * beta + 0.55 * runback) * seconds / rho_ice            # m of ice
    # outward normals of the closed outline
    tang = np.gradient(p, axis=0)
    nrm = np.column_stack([tang[:, 1], -tang[:, 0]])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    area = 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
    if area > 0:            # counter-clockwise: the (ty, −tx) normal points inward
        nrm = -nrm
    clean = p * chord
    iced = clean + nrm * growth[:, None]
    thick = float(np.max(growth))
    mass = float(np.trapezoid(growth * rho_ice, seg))
    kc = thick / chord
    loss = float(min(max(0.2 + 0.11 * math.log10(max(kc, 1e-6) / 1e-4), 0.0), 0.6)) if kc > 1e-6 else 0.0
    return IcingResult(kin, e_total, beta0, s_lim, n, ice_type, thick, mass, kc, loss, 1.0 + 50.0 * math.sqrt(kc),
                       clean, iced, s, beta)
