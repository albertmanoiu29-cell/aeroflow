"""Unsteady aerodynamics of a 2-D section: oscillating airfoils with dynamic stall, gust response and flutter.

* **Theodorsen** (1935): the lift of a thin airfoil pitching and plunging harmonically, with the lift-deficiency
  function C(k) = H1(k) / (H1(k) + i H0(k)) (Hankel functions of the second kind) at reduced frequency k = ωb/U.
* **Dynamic stall**: Kirchhoff/Helmholtz lift with a separation point f that lags its static value (a first-order
  Goman-Khrabrov / Leishman-Beddoes type model): τ1 ḟ = f_st(α - τ2 α̇) - f. It gives the overshoot of CL,max, the
  hysteresis loop and the moment stall.
* **Gusts**: Wagner's (step in α) and Küssner's (gust entry) indicial functions in R.T. Jones' exponential form, a
  Duhamel integral for any gust shape, and Pratt's gust-load formula for a whole aircraft.
* **Flutter**: the two-degree-of-freedom typical section (plunge h, pitch α) with Theodorsen aerodynamics, solved with
  the k-method (V-g diagram): flutter where the required structural damping g crosses zero. Divergence from the
  static balance. Notation as in Hodges & Pierce, *Introduction to Structural Dynamics and Aeroelasticity*.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import hankel2

DEG = math.pi / 180.0


# -- Theodorsen --------------------------------------------------------------------------------------------------
def theodorsen(k: np.ndarray | float) -> np.ndarray | complex:
    """C(k) for k > 0 (C(0) = 1)."""
    k = np.asarray(k, float)
    kk = np.maximum(k, 1e-8)
    h1, h0 = hankel2(1, kk), hankel2(0, kk)
    c = h1 / (h1 + 1j * h0)
    c = np.where(k <= 1e-8, 1.0 + 0j, c)
    return complex(c) if c.ndim == 0 else c


# -- oscillating airfoil -----------------------------------------------------------------------------------------
@dataclass
class Section:
    cl_alpha: float = 2.0 * math.pi    # per radian (attached)
    alpha0: float = 0.0                # zero-lift angle, degrees
    alpha1: float = 14.0               # static stall break: f = 0.7 here (degrees from α0)
    s1: float = 3.0                    # f(α) shape below the break (degrees)
    s2: float = 2.3                    # and above it
    cd0: float = 0.01
    tau1: float = 3.0                  # separation-point lag, semichords of travel (≈ 3 for NACA 0012)
    tau2: float = 1.5                  # angle-rate delay, semichords

    def f_static(self, alpha_deg: np.ndarray | float) -> np.ndarray:
        """Separation point from the leading edge (1 = attached, 0 = fully separated), Leishman's fit."""
        x = np.abs(np.asarray(alpha_deg, float) - self.alpha0)
        below = 1.0 - 0.3 * np.exp((x - self.alpha1) / self.s1)
        above = 0.04 + 0.66 * np.exp((self.alpha1 - x) / self.s2)
        return np.clip(np.where(x <= self.alpha1, below, above), 0.0, 1.0)

    def cn(self, alpha_deg: np.ndarray, f: np.ndarray) -> np.ndarray:
        """Kirchhoff normal force: CN = CNα sin(α - α0) ((1 + √f) / 2)²."""
        return self.cl_alpha * np.sin((np.asarray(alpha_deg) - self.alpha0) * DEG) * ((1 + np.sqrt(f)) / 2) ** 2

    @staticmethod
    def cm(cn: np.ndarray, f: np.ndarray) -> np.ndarray:
        """Quarter-chord moment from the centre-of-pressure travel with separation."""
        return cn * (-0.135 * (1.0 - f) + 0.04 * np.sin(math.pi * f ** 2))

    def static(self, alpha_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        f = self.f_static(alpha_deg)
        cn = self.cn(alpha_deg, f)
        a = np.asarray(alpha_deg) * DEG
        return cn * np.cos(a), cn * np.sin(a) + self.cd0, self.cm(cn, f)


@dataclass
class Oscillation:
    alpha_mean: float = 10.0           # degrees
    alpha_amp: float = 8.0             # degrees
    plunge_amp: float = 0.0            # h / b (plunge amplitude in semichords)
    k: float = 0.1                     # reduced frequency ω b / U
    pivot: float = -0.5                # pitch axis, semichords aft of mid-chord (-0.5: quarter chord)
    cycles: int = 4


@dataclass
class LoopResult:
    s: np.ndarray                      # time in semichords travelled, U t / b
    alpha: np.ndarray                  # geometric angle (degrees)
    alpha_eff: np.ndarray              # including plunge-induced angle (degrees)
    cl_qs: np.ndarray                  # quasi-steady (static curve)
    cl_theo: np.ndarray                # attached, Theodorsen
    cl_ds: np.ndarray                  # dynamic stall model
    cm_ds: np.ndarray
    cm_static: np.ndarray
    damping: float                     # pitch damping factor -∮CM dα / (π Δα²) over the last cycle (< 0: stall flutter)
    cl_max_static: float
    cl_max_dynamic: float
    last: slice = field(default_factory=lambda: slice(None))


def oscillate(sec: Section, osc: Oscillation, steps_per_cycle: int = 720) -> LoopResult:
    """Harmonic pitch (and plunge) of the section; time s in semichords travelled (s = U t / b).

    α = α_m + α1 sin(ks), h = h1 sin(ks) (positive down). Theodorsen's attached lift, in the e^{iks} form with
    A = -i α1 and H = -i h1:  CL = CLα C(k) (A + ikH + ik(½ - a)A) + π(-k²H + ikA + a k² A).
    The circulatory part defines an equivalent angle α_E; the separation point lags behind f_st(α_E) (pressure lag
    τ2, boundary-layer lag τ1), and the Kirchhoff law turns α_E and the lagged f into CN and CM.
    """
    k = max(osc.k, 1e-4)
    n = steps_per_cycle * osc.cycles
    s = np.linspace(0.0, 2.0 * math.pi / k * osc.cycles, n + 1)
    ph = np.exp(1j * k * s)
    alpha = osc.alpha_mean + osc.alpha_amp * np.sin(k * s)
    A = -1j * osc.alpha_amp * DEG
    H = -1j * osc.plunge_amp
    a = osc.pivot
    ck = theodorsen(k)
    cl_circ = sec.cl_alpha * (osc.alpha_mean - sec.alpha0) * DEG \
        + (sec.cl_alpha * ck * (A + 1j * k * H + 1j * k * (0.5 - a) * A) * ph).real
    cl_nc = (math.pi * (-k * k * H + 1j * k * A + a * k * k * A) * ph).real
    cl_theo = cl_circ + cl_nc
    alpha_eff = osc.alpha_mean + np.degrees(((A + 1j * k * H) * ph).real)    # geometric + plunge-induced
    alpha_e = sec.alpha0 + np.degrees(np.arcsin(np.clip(cl_circ / sec.cl_alpha, -1.0, 1.0)))
    ds = s[1] - s[0]

    def lag(x: np.ndarray, tau: float) -> np.ndarray:
        out = np.empty_like(x)
        out[0] = x[0]
        d = math.exp(-ds / max(tau, 1e-6))
        for i in range(1, len(x)):
            out[i] = x[i] + (out[i - 1] - x[i]) * d
        return out

    # start the lags from the cycle's own periodic state: run one extra cycle and drop it
    alpha_f = lag(alpha_e, sec.tau2)
    f = lag(sec.f_static(alpha_f), sec.tau1)
    cn = sec.cn(alpha_e, f) + cl_nc
    cl_ds = cn * np.cos(alpha * DEG)
    alpha_dot = (1j * k * A * ph).real                                        # rad per semichord
    cm_ds = sec.cm(cn - cl_nc, f) - math.pi / 4.0 * alpha_dot
    cl_qs, _, cm_st = sec.static(alpha_eff)
    last = slice(n - steps_per_cycle, n + 1)
    da = osc.alpha_amp * DEG
    if da > 1e-9:
        x = alpha[last] * DEG
        y = cm_ds[last]
        work = -float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))
        damping = work / (math.pi * da * da)
    else:
        damping = float("nan")
    static_max = float(np.max(sec.static(np.linspace(sec.alpha0 - 5.0, sec.alpha0 + 40.0, 901))[0]))
    return LoopResult(s, alpha, alpha_eff, cl_qs, cl_theo, cl_ds, cm_ds, cm_st, damping, static_max,
                      float(np.max(cl_ds[last])), last)


# -- indicial responses and gusts -----------------------------------------------------------------------------------
def wagner(s: np.ndarray) -> np.ndarray:
    """Lift build-up after a step change in angle of attack (R.T. Jones' approximation), s in semichords."""
    s = np.asarray(s, float)
    return np.where(s < 0, 0.0, 1.0 - 0.165 * np.exp(-0.0455 * s) - 0.335 * np.exp(-0.3 * s))


def kussner(s: np.ndarray) -> np.ndarray:
    """Lift build-up as the airfoil enters a sharp-edged gust (Sears & Sparks' fit), s in semichords."""
    s = np.asarray(s, float)
    return np.where(s < 0, 0.0, 1.0 - 0.5 * np.exp(-0.13 * s) - 0.5 * np.exp(-1.0 * s))


@dataclass
class GustResponse:
    s: np.ndarray            # semichords
    t: np.ndarray            # seconds
    w: np.ndarray            # gust velocity (m/s) at the leading edge
    cl_qs: np.ndarray        # quasi-steady: CLα w / U
    cl: np.ndarray           # with the Küssner lag
    peak_qs: float
    peak: float


def gust(speed: float, chord: float, w_max: float, length_chords: float, shape: str = "1-cos",
         cl_alpha: float = 2.0 * math.pi, extra_chords: float = 20.0) -> GustResponse:
    """Lift of a section flying through a gust ('1-cos' of total length H, or 'sharp')."""
    b = 0.5 * chord
    total = (length_chords * 2.0 if shape == "1-cos" else 0.0) + extra_chords * 2.0
    s = np.linspace(0.0, max(total, 10.0), 4001)
    if shape == "sharp":
        w = np.full_like(s, w_max)
    else:
        L = max(length_chords * 2.0, 1e-6)               # gust length in semichords
        w = np.where(s <= L, 0.5 * w_max * (1.0 - np.cos(2.0 * math.pi * s / L)), 0.0)
    dw = np.diff(np.concatenate(([0.0], w)))
    # Duhamel: CL(s) = CLα/U Σ ψ(s - σ) dw(σ)
    psi = kussner(s)
    cl = cl_alpha / max(speed, 1e-9) * np.convolve(dw, psi)[: len(s)]
    cl_qs = cl_alpha * w / max(speed, 1e-9)
    t = s * b / max(speed, 1e-9)
    return GustResponse(s, t, w, cl_qs, cl, float(np.max(np.abs(cl_qs))), float(np.max(np.abs(cl))))


def pratt_load_factor(speed_eas: float, gust_eas: float, wing_loading: float, chord: float,
                      lift_slope: float, rho0: float = 1.225, rho: float = 1.225) -> tuple[float, float, float]:
    """Pratt's gust formula: (Δn, gust alleviation factor Kg, mass ratio μg) for a whole aircraft.

    ``wing_loading`` in N/m², speeds equivalent air speeds in m/s, ``lift_slope`` of the aircraft per radian."""
    g = 9.80665
    mu = 2.0 * wing_loading / (rho * chord * lift_slope * g)
    kg = 0.88 * mu / (5.3 + mu)
    dn = rho0 * speed_eas * lift_slope * kg * gust_eas / (2.0 * wing_loading)
    return dn, kg, mu


# -- flutter ------------------------------------------------------------------------------------------------------
@dataclass
class TypicalSection:
    mu: float = 20.0          # mass ratio m / (π ρ b²)
    a: float = -0.2           # elastic axis, semichords aft of mid-chord
    x_alpha: float = 0.1      # CG behind the elastic axis, semichords
    r2: float = 0.24          # (radius of gyration about the elastic axis / b)²
    sigma: float = 0.4        # ω_h / ω_α
    zeta: float = 0.0         # structural damping ratio (both modes)
    b: float = 0.5            # semichord, m
    f_alpha: float = 10.0     # pitch natural frequency, Hz

    @property
    def omega_alpha(self) -> float:
        return 2.0 * math.pi * self.f_alpha


@dataclass
class FlutterResult:
    k: np.ndarray             # reduced frequencies
    speed: np.ndarray         # (2, n) U / (b ω_α)
    damping: np.ndarray       # (2, n) required structural damping g
    freq: np.ndarray          # (2, n) ω / ω_α
    flutter_speed: float      # U_F / (b ω_α) (nan if none in range)
    flutter_freq: float       # ω_F / ω_α
    divergence_speed: float   # U_D / (b ω_α) (nan if the elastic axis is ahead of the quarter chord)
    flutter_mode: int = -1   # 0: the branch that starts at the lower frequency, 1: the higher

    def dimensional(self, sec: TypicalSection) -> dict[str, float]:
        s = sec.b * sec.omega_alpha
        return {"flutter_speed": self.flutter_speed * s, "flutter_hz": self.flutter_freq * sec.f_alpha,
                "divergence_speed": self.divergence_speed * s}


def _theodorsen_terms(k: float, a: float) -> tuple[complex, complex, complex, complex]:
    """Hodges & Pierce's aerodynamic coefficients l_h, l_α, m_h, m_α at reduced frequency k."""
    c = theodorsen(k)
    lh = 1.0 - 2j * c / k
    la = -a - 1j / k - 2.0 * c / k ** 2 - 2j * (0.5 - a) * c / k
    mh = -a + 2j * (0.5 + a) * c / k
    ma = 0.125 + a * a - 1j * (0.5 - a) / k + 2.0 * (0.5 + a) * c / k ** 2 + 2j * (0.5 + a) * (0.5 - a) * c / k
    return lh, la, mh, ma


def flutter(sec: TypicalSection, k_values: np.ndarray | None = None) -> FlutterResult:
    """k-method: for each k solve det = 0 for Ω = (ω_α/ω)²(1 + i g); U/(bω_α) = 1/(k √Re Ω)."""
    ks = np.geomspace(2.0, 0.01, 400) if k_values is None else np.asarray(k_values, float)
    mu, a, xa, r2, sg = sec.mu, sec.a, sec.x_alpha, sec.r2, sec.sigma
    speed = np.full((2, len(ks)), np.nan)
    damp = np.full((2, len(ks)), np.nan)
    freq = np.full((2, len(ks)), np.nan)
    prev: np.ndarray | None = None
    for j, k in enumerate(ks):
        lh, la, mh, ma = _theodorsen_terms(float(k), a)
        a1, b1 = mu + lh, mu * sg * sg
        a2, b2 = mu * r2 + ma, mu * r2
        c12 = (mu * xa + la) * (mu * xa + mh)
        roots = np.roots([b1 * b2, -(a1 * b2 + a2 * b1), a1 * a2 - c12])
        if prev is None and len(roots) == 2:                # branch 0: the lower frequency (larger Ω)
            roots = sorted(roots, key=lambda z: -z.real)
        if prev is not None and len(roots) == 2:            # keep the branches continuous
            if abs(roots[0] - prev[0]) + abs(roots[1] - prev[1]) > abs(roots[1] - prev[0]) + abs(roots[0] - prev[1]):
                roots = roots[::-1]
        prev = roots
        for m, om in enumerate(roots[:2]):
            if om.real <= 0:
                continue
            w_ratio = 1.0 / math.sqrt(om.real)                 # ω / ω_α
            freq[m, j] = w_ratio
            speed[m, j] = w_ratio / k
            damp[m, j] = om.imag / om.real
    # with structural damping ζ the mode flutters when the required g reaches 2ζ
    g_avail = 2.0 * sec.zeta
    vf, wf, mode = math.nan, math.nan, -1
    for m in range(2):
        g = damp[m] - g_avail
        v = speed[m]
        ok = np.isfinite(g) & np.isfinite(v)
        idx = np.where(ok[:-1] & ok[1:] & (g[:-1] < 0) & (g[1:] >= 0))[0]
        for i in idx:
            t = -g[i] / (g[i + 1] - g[i])
            v_c = v[i] + t * (v[i + 1] - v[i])
            if not math.isfinite(vf) or v_c < vf:
                vf, wf, mode = v_c, freq[m, i] + t * (freq[m, i + 1] - freq[m, i]), m
    div = math.sqrt(mu * r2 / (1.0 + 2.0 * a)) if 1.0 + 2.0 * a > 1e-9 else math.nan
    return FlutterResult(ks, speed, damp, freq, vf, wf, div, mode)


__all__ = ["FlutterResult", "GustResponse", "LoopResult", "Oscillation", "Section", "TypicalSection", "flutter",
           "gust", "kussner", "oscillate", "pratt_load_factor", "theodorsen", "wagner"]
