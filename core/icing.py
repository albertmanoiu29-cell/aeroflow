"""In-flight icing of an airfoil: droplet collection, rime or glaze growth at the leading edge, the iced shape and
the aerodynamic penalty. A first estimate in the spirit of the classic hand methods, not a LEWICE replacement.

* **Collection** (Langmuir & Blodgett): inertia parameter K = ρw d² V / (18 μ t) on the frontal height t (the airfoil as
  an equivalent cylinder), modified K0 =
  1/8 + (λ/λs)(K − 1/8) with the droplet-range ratio λ/λs from the droplet Reynolds number; total collection
  efficiency E = 1.4 (K0 − 1/8)^0.84 / (1 + 1.4 (K0 − 1/8)^0.84). The local efficiency β(s) falls from β0 at
  the stagnation point to zero at the impingement limits.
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


def accrete(outline: np.ndarray, chord: float, speed: float, lwc_g_m3: float, mvd_um: float, temp_c: float,
            minutes: float, pressure: float = 70e3, t_c: float = 0.12) -> IcingResult:
    """Ice on an airfoil of unit-chord ``outline`` scaled to ``chord`` after ``minutes`` in the cloud."""
    rho, mu, k_air = _air(temp_c, pressure)
    d = mvd_um * 1e-6
    lwc = lwc_g_m3 * 1e-3
    kin = RHO_W * d * d * speed / (18.0 * mu * t_c * chord)
    re_d = rho * speed * d / mu
    lam_ratio = 1.0 / (0.8388 + 0.001483 * re_d + 0.1847 * math.sqrt(max(re_d, 0.0)))      # Langmuir's fit
    k0 = 0.125 + lam_ratio * (kin - 0.125)
    x = max(k0 - 0.125, 0.0) ** 0.84
    e_total = 1.4 * x / (1.0 + 1.4 * x)
    s_lim = 0.03 + 0.3 * e_total ** 2                                        # impingement limits (s/c)
    # local efficiency: β = β0 (1 − (s/s_lim)²), its integral over the surface equals E × the frontal height
    beta0 = e_total * t_c / (4.0 / 3.0 * s_lim)
    beta0 = min(beta0, 0.95)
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
    # surface coordinate from the leading edge (negative on the lower side)
    p = np.asarray(outline, float)
    le = int(np.argmin(p[:, 0]))
    seg = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))] * chord
    s = (seg - seg[le])
    s = s * (1.0 if p[min(le + 1, len(p) - 1), 1] >= p[max(le - 1, 0), 1] else -1.0)
    s = s / chord
    beta = beta0 * np.clip(1.0 - (s / s_lim) ** 2, 0.0, None)
    # glaze: the unfrozen water freezes as horns near 0.6 s_lim on both sides
    runback = (1.0 - n) * beta0 * np.exp(-(((np.abs(s) - 0.6 * s_lim) / (0.18 * s_lim)) ** 2))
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
    mass = float(np.trapz(growth * rho_ice, seg))
    kc = thick / chord
    loss = float(min(max(0.2 + 0.11 * math.log10(max(kc, 1e-6) / 1e-4), 0.0), 0.6)) if kc > 1e-6 else 0.0
    return IcingResult(kin, e_total, beta0, s_lim, n, ice_type, thick, mass, kc, loss, 1.0 + 50.0 * math.sqrt(kc),
                       clean, iced, s, beta)
