"""Control surfaces: flap effectiveness and hinge moments of a section (panel method on the airfoil with its flap
deflected), and the elevator, aileron and rudder power of an aircraft (tail volume and strip theory).

Section (per unit span, pressures from :mod:`core.panel`):
* Cl_δ, Cm_δ and the flap effectiveness τ = Cl_δ / Cl_α (thin-airfoil theory: τ = 1 - (θf - sin θf)/π with
  cos θf = 2E - 1, E = flap chord ratio);
* hinge-moment coefficients Ch = H / (q c_f²) with derivatives Ch_α and Ch_δ, for a hinge at the flap's leading
  edge or set back (aerodynamic balance: a set-back hinge cuts the hinge moment and the stick force).

Inviscid theory over-predicts both: real plain flaps lose effectiveness past about 10-15° (η) and the boundary layer
cuts hinge moments to roughly 0.6-0.85 of theory (input ``hinge_factor``).

Aircraft:
* elevator: Cm_δe = -η_t V_H a_t τ_e (and the stick force through the gearing);
* ailerons: Cl_δa = 2 a τ /(S b) ∫ c y dy over the aileron span, roll damping Cl_p = -4 a /(S b²) ∫ c y² dy over
  the half span, steady roll rate p b / 2V = -Cl_δa δa / Cl_p;
* rudder: Cn_δr = -η_v V_V a_v τ_r, the steady sideslip it can hold, and the minimum control speed with one engine
  out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from core import panel as pm

DEG = math.pi / 180.0


def thin_airfoil_tau(chord_ratio: float) -> float:
    """Flap effectiveness of thin-airfoil theory (∂α_0L/∂δ, magnitude)."""
    th = math.acos(min(max(2.0 * chord_ratio - 1.0, -1.0), 1.0))
    return 1.0 - (th - math.sin(th)) / math.pi


def viscous_eta(delta_deg: float | np.ndarray) -> np.ndarray:
    """Plain-flap lift-effectiveness correction (fit to DATCOM's figure for sealed plain flaps)."""
    d = np.abs(np.asarray(delta_deg, float))
    return np.clip(np.where(d <= 10.0, 0.85, 0.85 - (d - 10.0) * 0.0175), 0.4, 0.85)


@dataclass
class FlapCase:
    alpha: float
    delta: float
    cl: float
    cm: float               # quarter chord of the whole airfoil
    ch: float               # hinge moment about the hinge, + = trailing edge down
    nodes: np.ndarray       # deflected outline (panel nodes)
    cp: np.ndarray
    xc: np.ndarray
    flap: np.ndarray        # mask of flap panels


def deflect(nodes: np.ndarray, chord_ratio: float, delta_deg: float) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Rotate the panels behind x = 1 - E about the hinge on the camber line (positive: trailing edge down)."""
    x0, x1 = float(nodes[:, 0].min()), float(nodes[:, 0].max())
    c = x1 - x0
    xf = x1 - chord_ratio * c
    # camber line at the hinge: midway between the two surfaces
    lower = nodes[: int(np.argmin(nodes[:, 0])) + 1]
    upper = nodes[int(np.argmin(nodes[:, 0])):]
    yl = np.interp(xf, *_sorted(lower))
    yu = np.interp(xf, *_sorted(upper))
    yh = 0.5 * (yl + yu)
    out = nodes.copy()
    m = nodes[:, 0] > xf
    d = delta_deg * DEG
    dx, dy = nodes[m, 0] - xf, nodes[m, 1] - yh
    out[m, 0] = xf + dx * math.cos(d) + dy * math.sin(d)
    out[m, 1] = yh - dx * math.sin(d) + dy * math.cos(d)
    flap_panel = m[:-1] & m[1:]
    return out, flap_panel, (xf, yh)


def _sorted(surf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    o = np.argsort(surf[:, 0])
    return surf[o, 0], surf[o, 1]


def flap_case(nodes: np.ndarray, chord_ratio: float, alpha_deg: float, delta_deg: float,
              setback: float = 0.0) -> FlapCase:
    """One solve with the flap deflected; ``setback`` = hinge behind the flap leading edge, fraction of c_f."""
    defl, flap, (xf, yh) = deflect(nodes, chord_ratio, delta_deg)
    sol = pm.solve(defl, alpha_deg)
    xn, yn = defl[:, 0], defl[:, 1]
    xc, yc = 0.5 * (xn[:-1] + xn[1:]), 0.5 * (yn[:-1] + yn[1:])
    dx, dy = np.diff(xn), np.diff(yn)
    length = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)
    nx, ny = -np.sin(th), np.cos(th)
    fx, fy = -sol.cp * length * nx, -sol.cp * length * ny
    chord = float(nodes[:, 0].max() - nodes[:, 0].min())
    cf = chord_ratio * chord
    d = delta_deg * DEG
    xh = xf + setback * cf * math.cos(d)
    yhh = yh - setback * cf * math.sin(d)
    m_nose_up = float(np.sum(((xc - xh) * fy - (yc - yhh) * fx)[flap]))
    ch = -m_nose_up / (cf * cf)
    return FlapCase(alpha_deg, delta_deg, sol.cl, sol.cm_quarter, ch, defl, sol.cp, xc, flap)


@dataclass
class SectionDerivatives:
    chord_ratio: float
    setback: float
    cl_alpha: float          # per degree
    cl_delta: float          # per degree (inviscid)
    tau: float               # Cl_δ / Cl_α (panel)
    tau_theory: float        # thin-airfoil theory
    cm_delta: float          # per degree
    ch_alpha: float          # per degree (after the hinge factor)
    ch_delta: float          # per degree (after the hinge factor)
    ch0: float               # at α = δ = 0 (cambered sections)
    hinge_factor: float

    def ch(self, alpha_deg: float, delta_deg: float) -> float:
        return self.ch0 + self.ch_alpha * alpha_deg + self.ch_delta * delta_deg

    def cl(self, alpha_deg: float, delta_deg: float, cl0: float = 0.0) -> float:
        """Section lift with the viscous loss of flap effectiveness at large deflections."""
        return cl0 + self.cl_alpha * alpha_deg + self.cl_delta * float(viscous_eta(delta_deg)) * delta_deg


def section_derivatives(nodes: np.ndarray, chord_ratio: float, setback: float = 0.0,
                        hinge_factor: float = 0.8, step: float = 2.0) -> SectionDerivatives:
    base = flap_case(nodes, chord_ratio, 0.0, 0.0, setback)
    a = flap_case(nodes, chord_ratio, step, 0.0, setback)
    d = flap_case(nodes, chord_ratio, 0.0, step, setback)
    cla = (a.cl - base.cl) / step
    cld = (d.cl - base.cl) / step
    return SectionDerivatives(chord_ratio, setback, cla, cld, cld / max(cla, 1e-9), thin_airfoil_tau(chord_ratio),
                              (d.cm - base.cm) / step, hinge_factor * (a.ch - base.ch) / step,
                              hinge_factor * (d.ch - base.ch) / step, hinge_factor * base.ch, hinge_factor)


# -- aircraft ---------------------------------------------------------------------------------------------------
@dataclass
class Planform:
    span: float = 10.0
    root_chord: float = 1.6
    taper: float = 0.5

    @property
    def area(self) -> float:
        return 0.5 * self.span * self.root_chord * (1.0 + self.taper)

    @property
    def aspect_ratio(self) -> float:
        return self.span ** 2 / self.area

    def chord(self, y: np.ndarray) -> np.ndarray:
        return self.root_chord * (1.0 - (1.0 - self.taper) * np.abs(y) / (0.5 * self.span))


def wing_lift_slope(aspect_ratio: float, a0: float = 2.0 * math.pi, sweep_deg: float = 0.0) -> float:
    """Helmbold / DATCOM lift slope per radian."""
    k = a0 / (math.pi * aspect_ratio)
    cs = math.cos(sweep_deg * DEG)
    return a0 * cs / (math.sqrt(1.0 + (k * cs) ** 2) + k * cs)


@dataclass
class RollPower:
    cl_delta_a: float        # per radian of aileron (each side deflected δa, opposite)
    cl_p: float              # per radian of p b / 2V
    pb_2v_per_deg: float     # steady helix angle per degree of aileron

    def roll_rate(self, delta_deg: float, speed: float, span: float) -> float:
        """Steady roll rate in degrees per second."""
        return math.degrees(self.pb_2v_per_deg * delta_deg * 2.0 * speed / span)


def aileron_power(wing: Planform, y_in: float, y_out: float, tau: float, eta: float = 0.85) -> RollPower:
    """Strip theory with the wing's 3-D lift slope; ailerons between fractions ``y_in`` and ``y_out`` of the half span."""
    a = wing_lift_slope(wing.aspect_ratio)
    half = 0.5 * wing.span
    y = np.linspace(y_in * half, y_out * half, 200)
    ya = np.linspace(0.0, half, 400)
    i1 = float(np.trapezoid(wing.chord(y) * y, y)) if hasattr(np, "trapezoid") else float(np.trapezoid(wing.chord(y) * y, y))
    i2 = float(np.trapezoid(wing.chord(ya) * ya ** 2, ya)) if hasattr(np, "trapezoid") \
        else float(np.trapezoid(wing.chord(ya) * ya ** 2, ya))
    s, b = wing.area, wing.span
    cl_da = 2.0 * a * tau * eta * i1 / (s * b)
    cl_p = -4.0 * a * i2 / (s * b * b)
    return RollPower(cl_da, cl_p, -cl_da / cl_p * DEG)


def elevator_power(tail_volume: float, tail_aspect_ratio: float, tau: float, eta_t: float = 0.9) -> float:
    """Cm per degree of elevator."""
    return -eta_t * tail_volume * wing_lift_slope(tail_aspect_ratio) * tau * DEG


def rudder_power(fin_volume: float, fin_aspect_ratio: float, tau: float, eta_v: float = 0.95) -> float:
    """Cn per degree of rudder (positive rudder: trailing edge left, nose left → negative Cn)."""
    a_v = wing_lift_slope(2.0 * fin_aspect_ratio)          # end-plate effect of the fuselage: effective AR ≈ 2×
    return -eta_v * fin_volume * a_v * tau * DEG


def min_control_speed(thrust: float, arm: float, rho: float, area: float, span: float, cn_dr_per_deg: float,
                      delta_max_deg: float) -> float:
    """V_mc: speed at which full rudder just balances the yaw of one engine of ``thrust`` N at ``arm`` m."""
    cap = abs(cn_dr_per_deg) * delta_max_deg
    return math.sqrt(2.0 * thrust * arm / max(rho * area * span * cap, 1e-12))


__all__ = ["FlapCase", "Planform", "RollPower", "SectionDerivatives", "aileron_power", "deflect", "elevator_power",
           "flap_case", "min_control_speed", "rudder_power", "section_derivatives", "thin_airfoil_tau", "viscous_eta",
           "wing_lift_slope"]
