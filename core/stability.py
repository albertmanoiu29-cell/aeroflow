"""Stability derivatives from the aircraft's geometry, the longitudinal and lateral-directional modes, and their
flying-qualities levels.

Derivatives are first-pass (DATCOM-style) estimates: Helmbold lift slopes with sweep, tail volume terms for
Cm_q / Cn_r / Cn_β, dihedral and fin contributions to Cl_β, lifting-line Cl_p, and the CL-proportional cross
terms Cl_r = CL/4, Cn_p = −CL/8. The small-perturbation equations in stability axes (Nelson, *Flight Stability
and Automatic Control*, ch. 4-5) give 4 × 4 longitudinal [u w q θ] and lateral [β p r φ] systems whose
eigenvalues are the short-period and phugoid, and the roll, spiral and Dutch-roll modes. Levels follow
MIL-F-8785C for Class I (light aircraft), flight-phase Category B (cruise, climb, descent) unless chosen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

G = 9.80665


@dataclass(frozen=True)
class Aircraft:
    mass: float = 1100.0
    wing_area: float = 16.2
    span: float = 11.0
    mac: float = 1.5
    sweep_deg: float = 0.0
    taper: float = 0.7
    dihedral_deg: float = 2.0
    cd0: float = 0.027
    oswald: float = 0.8
    static_margin: float = 0.12          # fraction of the MAC
    htail_area: float = 2.0
    htail_arm: float = 4.6               # m, wing a.c. to tail a.c.
    vtail_area: float = 1.1
    vtail_arm: float = 4.8
    vtail_height: float = 0.9            # m, fin a.c. above the roll axis
    ixx: float = 1285.0                  # kg m²
    iyy: float = 1825.0
    izz: float = 2667.0

    @property
    def aspect_ratio(self) -> float:
        return self.span ** 2 / self.wing_area


def _lift_slope(ar: float, sweep_deg: float = 0.0) -> float:
    t = math.tan(math.radians(sweep_deg))
    return 2.0 * math.pi * ar / (2.0 + math.sqrt(ar * ar * (1.0 + t * t) + 4.0))


def derivatives(ac: Aircraft, speed: float, rho: float = 1.225) -> dict[str, float]:
    q = 0.5 * rho * speed ** 2
    s, b, c = ac.wing_area, ac.span, ac.mac
    ar = ac.aspect_ratio
    cl0 = ac.mass * G / (q * s)
    cla = _lift_slope(ar, ac.sweep_deg)
    k = 1.0 / (math.pi * ac.oswald * ar)
    a_t = _lift_slope(4.0)
    a_v = _lift_slope(1.6)
    eta = 0.9
    vh = ac.htail_area * ac.htail_arm / (s * c)
    vv = ac.vtail_area * ac.vtail_arm / (s * b)
    deda = 2.0 * cla / (math.pi * ar)
    lam = ac.taper
    d = {
        "CL": cl0, "CD": ac.cd0 + k * cl0 ** 2, "CL_alpha": cla,
        "CD_alpha": 2.0 * k * cl0 * cla,
        "Cm_alpha": -cla * ac.static_margin,
        "Cm_q": -2.0 * eta * vh * a_t * ac.htail_arm / c,
        "Cm_alphadot": -2.0 * eta * vh * a_t * ac.htail_arm / c * deda,
        "CY_beta": -eta * ac.vtail_area / s * a_v - 0.2,
        "Cn_beta": eta * vv * a_v - 0.025,                    # fuselage: typical light-aircraft value
        "Cl_beta": (-cla * math.radians(ac.dihedral_deg) / 6.0 * (1 + 2 * lam) / (1 + lam)
                    - cl0 * math.tan(math.radians(ac.sweep_deg)) / 4.0
                    - eta * ac.vtail_area * ac.vtail_height / (s * b) * a_v),
        # lifting-line roll damping (Prandtl, elliptic loading); strip theory overestimates it by ~50 %
        "Cl_p": -math.pi * ar / (4.0 * (ar + 4.0)),
        "Cn_p": -cl0 / 8.0,
        "Cl_r": cl0 / 4.0 + eta * ac.vtail_area * ac.vtail_height * ac.vtail_arm / (s * b * b) * 2 * a_v,
        "Cn_r": -2.0 * eta * vv * a_v * ac.vtail_arm / b - ac.cd0 / 4.0,
    }
    return d


@dataclass
class Mode:
    name: str
    eigen: complex
    wn: float = math.nan                 # rad/s
    zeta: float = math.nan
    tau: float = math.nan                # s (first-order modes)
    t_double: float = math.nan           # s (unstable first-order)
    level: int = 1


@dataclass
class StabilityResult:
    derivs: dict
    longitudinal: list[Mode]
    lateral: list[Mode]
    eig_long: np.ndarray = field(repr=False)
    eig_lat: np.ndarray = field(repr=False)
    a_lat: np.ndarray = field(repr=False)


def _osc(name: str, lam: complex) -> Mode:
    wn = abs(lam)
    return Mode(name, lam, wn, -lam.real / wn if wn > 0 else math.nan)


def _first(name: str, lam: complex) -> Mode:
    m = Mode(name, lam)
    if lam.real < 0:
        m.tau = -1.0 / lam.real
    elif lam.real > 0:
        m.t_double = math.log(2.0) / lam.real
    return m


def analyse(ac: Aircraft, speed: float, rho: float = 1.225, category: str = "B") -> StabilityResult:
    d = derivatives(ac, speed, rho)
    q = 0.5 * rho * speed ** 2
    s, b, c, m, u0 = ac.wing_area, ac.span, ac.mac, ac.mass, speed
    xu = -2.0 * d["CD"] * q * s / (m * u0)
    zu = -2.0 * d["CL"] * q * s / (m * u0)
    xw = -(d["CD_alpha"] - d["CL"]) * q * s / (m * u0)
    zw = -(d["CL_alpha"] + d["CD"]) * q * s / (m * u0)
    mw = d["Cm_alpha"] * q * s * c / (u0 * ac.iyy)
    mwd = d["Cm_alphadot"] * c / (2 * u0) * q * s * c / (u0 * ac.iyy)
    mq = d["Cm_q"] * c / (2 * u0) * q * s * c / ac.iyy
    a_long = np.array([[xu, xw, 0.0, -G], [zu, zw, u0, 0.0],
                       [mwd * zu, mw + mwd * zw, mq + mwd * u0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    yb = q * s * d["CY_beta"] / m
    lb = q * s * b * d["Cl_beta"] / ac.ixx
    nb = q * s * b * d["Cn_beta"] / ac.izz
    f = q * s * b * b / (2 * u0)
    lp, lr = f * d["Cl_p"] / ac.ixx, f * d["Cl_r"] / ac.ixx
    np_, nr = f * d["Cn_p"] / ac.izz, f * d["Cn_r"] / ac.izz
    a_lat = np.array([[yb / u0, 0.0, -1.0, G / u0], [lb, lp, lr, 0.0], [nb, np_, nr, 0.0], [0.0, 1.0, 0.0, 0.0]])
    el, ea = np.linalg.eigvals(a_long), np.linalg.eigvals(a_lat)

    long_modes: list[Mode] = []
    osc = sorted([z for z in el if z.imag > 1e-9], key=abs)
    reals = sorted([z for z in el if abs(z.imag) <= 1e-9], key=lambda z: z.real)
    if len(osc) == 2:
        long_modes = [_osc("Short period", osc[1]), _osc("Phugoid", osc[0])]
    else:
        if osc:
            long_modes.append(_osc("Phugoid", osc[0]))
        for z in reals:
            long_modes.append(_first("Short period (overdamped)" if z.real < -1 else "Pitch / speed (real)", z))
    lat_modes: list[Mode] = []
    for z in ea:
        if z.imag > 1e-9:
            lat_modes.append(_osc("Dutch roll", z))
    reals = sorted([z for z in ea if abs(z.imag) <= 1e-9], key=lambda z: z.real)
    if reals:
        lat_modes.append(_first("Roll", reals[0]))
    for z in reals[1:]:
        lat_modes.append(_first("Spiral", z))
    for mo in long_modes + lat_modes:
        mo.level = level(mo, category)
    return StabilityResult(d, long_modes, lat_modes, el, ea, a_lat)


def level(mo: Mode, category: str = "B") -> int:
    """MIL-F-8785C flying-qualities level (1 best, 4 = worse than Level 3) for a Class I aircraft."""
    n = mo.name
    if n.startswith("Short period"):
        z = mo.zeta
        if math.isnan(z):
            return 1 if mo.tau and mo.tau < 1.0 else 2
        lo1, lo2 = (0.35, 0.25) if category in ("A", "C") else (0.30, 0.20)
        return 1 if lo1 <= z <= 2.0 else (2 if lo2 <= z <= 2.0 else (3 if z >= 0.15 else 4))
    if n == "Phugoid":
        z = mo.zeta
        return 1 if z > 0.04 else (2 if z > 0 else (3 if (math.log(2) / max(-mo.eigen.real, 1e-9)) > 55 else 4))
    if n == "Dutch roll":
        z, w = mo.zeta, mo.wn
        l1 = (0.19, 0.35, 1.0) if category == "A" else (0.08, 0.15, 0.4)
        if z >= l1[0] and z * w >= l1[1] and w >= l1[2]:
            return 1
        if z >= 0.02 and z * w >= 0.05 and w >= 0.4:
            return 2
        return 3 if z >= 0 and w >= 0.4 else 4
    if n == "Roll":
        t = mo.tau if not math.isnan(mo.tau) else math.inf
        return 1 if t <= 1.4 else (2 if t <= 3.0 else (3 if t <= 10.0 else 4))
    if n == "Spiral":
        if mo.eigen.real <= 0:
            return 1
        t2 = mo.t_double
        lim = (12.0, 8.0, 4.0) if category == "A" else (20.0, 12.0, 4.0)
        return 1 if t2 >= lim[0] else (2 if t2 >= lim[1] else (3 if t2 >= lim[2] else 4))
    return 1


def lateral_response(res: StabilityResult, beta0_deg: float = 5.0, t_end: float = 20.0, n: int = 400):
    """Free response to an initial sideslip: time (s), sideslip and bank angle (deg)."""
    from scipy.linalg import expm

    t = np.linspace(0.0, t_end, n)
    x0 = np.array([math.radians(beta0_deg), 0.0, 0.0, 0.0])
    step = expm(res.a_lat * (t[1] - t[0]))
    xs = [x0]
    for _ in t[1:]:
        xs.append(step @ xs[-1])
    xs = np.degrees(np.array(xs))
    return t, xs[:, 0], xs[:, 3]
