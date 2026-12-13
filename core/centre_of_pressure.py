"""Centre of pressure of a rocket-like body from its shape alone (valid at 0° angle of attack).

The model is sliced across its length (the nose is upstream, at -X).

* **Body** (nose, transitions, boat-tail): Barrowman's body terms, which are slender-body theory,
  ``dCN/dx = (2 / A_ref) dA/dx`` with ``A(x)`` the body cross-section. A cone gives 2/3 of its length,
  and a boat-tail gives its small negative lift.
* **Fins**, when a classic fin set is found (2-8 thin fins at the tail): their root chord, tip chord,
  sweep and span are measured from the slices and fed to Barrowman's fin equations, with body
  interference.
* **Anything else** (pods, wings, struts): Munk-Jones slender-body theory on the whole cross-section.
  The normal force grows with the apparent mass ``m = π (w/2)²`` of each separate part (``w`` its
  width across the pitch plane), and the running maximum is used because shrinking sections shed
  their load into the wake.

Checked against hand Barrowman calculations in the tests.

After an OpenFOAM run at an angle of attack (or an OpenFOAM polar), :func:`cfd_centre_of_pressure` locates the
CP from the computed normal force and pitching moment instead, which also captures what the shape methods
cannot: pods, wing-body interference, thick fins, flow separation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from core.geometry_manager import GeometryModel

_BINS = 36                       # 10° angular sectors for the radius profile of each slice


@dataclass(frozen=True)
class CentreOfPressure:
    x_m: float                   # model X coordinate of the CP
    from_nose_m: float           # distance behind the nose (the most upstream point)
    length_m: float              # body length along X
    method: str                  # "Barrowman", "slender-body" or "OpenFOAM"
    fins: int = 0                # fins found (Barrowman)
    spread_m: float = 0.0        # OpenFOAM: uncertainty from the force spread over the averaging window (±)


def cfd_centre_of_pressure(alpha_deg: Sequence[float], cl: Sequence[float], cd: Sequence[float],
                           cm: Sequence[float], ref_length_m: float, moment_ref_x: float, nose_x: float,
                           length_m: float, cl_band: Sequence[float] = (), cd_band: Sequence[float] = (),
                           cm_band: Sequence[float] = ()) -> Optional[CentreOfPressure]:
    """CP from OpenFOAM forces: where the normal force acts, measured rather than estimated from the shape.

    The normal force (perpendicular to the body axis X) is ``CN = CL cos α + CD sin α`` and the pitching moment
    ``Cm`` is about ``moment_ref_x``, so the CP sits at ``x_ref - Cm L / CN``. With two or more angles the slope
    ``dCm/dCN`` over the attached-flow points (|α| <= 8°) is used: the stability CP (neutral point), which also
    cancels any lift or moment the body has at 0° (camber, mesh asymmetry). A single run needs |α| >= 0.5°.
    ``None`` when the normal force is too small to locate. The bands (half-spread of each coefficient over
    the averaging window) give ``spread_m``."""
    a = np.radians(np.asarray(alpha_deg, dtype=float))
    cl_, cd_, cm_ = (np.asarray(v, dtype=float) for v in (cl, cd, cm))
    if not (len(a) == len(cl_) == len(cd_) == len(cm_)) or not len(a) or length_m <= 0.0:
        return None
    cn = cl_ * np.cos(a) + cd_ * np.sin(a)

    def band(vals: Sequence[float]) -> np.ndarray:
        b = np.asarray(vals, dtype=float)
        return b if b.shape == a.shape else np.zeros_like(a)

    d_cn = np.hypot(np.cos(a) * band(cl_band), np.sin(a) * band(cd_band))
    d_cm = band(cm_band)
    use = np.abs(np.degrees(a)) <= 8.0
    if use.sum() < 2:
        use = np.ones_like(a, dtype=bool)
    if use.sum() >= 2 and np.ptp(cn[use]) > 1e-4:
        slope, _ = np.polyfit(cn[use], cm_[use], 1)                     # dCm/dCN
        span = np.ptp(cn[use])
        d_slope = float(np.sqrt(np.sum(d_cm[use] ** 2 + (slope * d_cn[use]) ** 2)) / span)
        method = f"OpenFOAM, {int(use.sum())} angles"
    else:
        k = int(np.argmax(np.abs(np.where(use, a, 0.0))))
        if abs(np.degrees(a[k])) < 0.5 or abs(cn[k]) < 1e-4:
            return None
        slope = cm_[k] / cn[k]
        d_slope = float(np.hypot(d_cm[k] / cn[k], cm_[k] * d_cn[k] / cn[k] ** 2))
        method = f"OpenFOAM, α {np.degrees(a[k]):g}°"
    x = moment_ref_x - float(slope) * ref_length_m
    return CentreOfPressure(x_m=x, from_nose_m=x - nose_x, length_m=length_m, method=method,
                            spread_m=d_slope * ref_length_m)


def _slice(tri: np.ndarray, x: float, centre: np.ndarray, xmin: Optional[np.ndarray] = None,
           xmax: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    """Points (y, z) where the triangle edges cross the plane ``x``, and per-triangle segment index.

    With ``xmin`` (sorted ascending, ``tri`` in the same order) and ``xmax`` only the candidates are scanned."""
    if xmin is None or xmax is None:
        xs = tri[:, :, 0]
        xmin, xmax = xs.min(axis=1), xs.max(axis=1)
    n = int(np.searchsorted(xmin, x))
    t = tri[:n][xmax[:n] > x]
    pts, owner = [], []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        pa, pb = t[:, a], t[:, b]
        ok = (pa[:, 0] - x) * (pb[:, 0] - x) < 0
        s = ((x - pa[ok, 0]) / (pb[ok, 0] - pa[ok, 0]))[:, None]
        pts.append(pa[ok, 1:] + s * (pb[ok, 1:] - pa[ok, 1:]) - centre)
        owner.append(np.nonzero(ok)[0])
    return np.concatenate(pts) if pts else np.zeros((0, 2)), np.concatenate(owner) if owner else np.zeros(0, int)


def _union_mass(p: np.ndarray, owner: np.ndarray) -> float:
    """Σ π (w/2)² over the separate Y-intervals covered by the slice segments."""
    if not len(p):
        return 0.0
    order = np.argsort(owner, kind="stable")
    o, y = owner[order], p[order, 0]
    starts = np.r_[0, np.nonzero(np.diff(o))[0] + 1]
    lo, hi = np.minimum.reduceat(y, starts), np.maximum.reduceat(y, starts)
    k = np.argsort(lo)
    mass, a0, b0 = 0.0, lo[k[0]], hi[k[0]]
    for a, b in zip(lo[k[1:]], hi[k[1:]]):
        if a > b0:
            mass += math.pi * (0.5 * (b0 - a0)) ** 2
            a0, b0 = a, b
        else:
            b0 = max(b0, b)
    return mass + math.pi * (0.5 * (b0 - a0)) ** 2


def _sector_radii(p: np.ndarray) -> np.ndarray:
    """Largest radius in each 10° sector (0 where the slice has no point)."""
    r = np.hypot(p[:, 0], p[:, 1])
    k = ((np.arctan2(p[:, 1], p[:, 0]) + math.pi) / (2 * math.pi) * _BINS).astype(int) % _BINS
    out = np.zeros(_BINS)
    np.maximum.at(out, k, r)
    return out


def _count_fins(radii: np.ndarray, r_body: float, span: float) -> int:
    """Number of separate angular groups of sectors that reach well past the body."""
    hot = radii > r_body + 0.5 * span
    if hot.all() or not hot.any():
        return 0
    k = int(np.argmin(hot))                   # start the scan in a gap, so a group is not split
    hot = np.roll(hot, -k)
    return int(np.sum(hot & ~np.roll(hot, 1)))


def centre_of_pressure(model: GeometryModel, stations: int = 240) -> Optional[CentreOfPressure]:
    """CP of ``model`` (nose upstream at -X, pitch about Y).

    ``None`` when it does not exist or the method does not apply: an empty model, a wing (wider than
    long), or a closed body without fins (no net normal force)."""
    tri = np.asarray(model.vertices, dtype=float)[np.asarray(model.faces)]
    if not len(tri):
        return None
    order = np.argsort(tri[:, :, 0].min(axis=1))
    tri = tri[order]
    xmin, xmax = tri[:, :, 0].min(axis=1), tri[:, :, 0].max(axis=1)
    x0, x1 = float(tri[:, :, 0].min()), float(tri[:, :, 0].max())
    length = x1 - x0
    if length <= 0.0:
        return None
    yz = tri[:, :, 1:].reshape(-1, 2)
    width = yz.max(axis=0) - yz.min(axis=0)
    if float(np.max(width)) > length:                 # a wing, not a slender body: slender theory does not apply
        return None
    # stations offset by a fraction of a step, so none lands exactly on a vertex plane (flat bases, fin edges)
    x = x0 + length * (np.arange(stations) + 0.5037) / stations
    dx = length / stations
    # body axis: the median slice centre (nose and plain body slices are centred; an odd fin count is not)
    mids = [0.5 * (p.min(axis=0) + p.max(axis=0)) for p in (_slice(tri, float(xi), np.zeros(2), xmin, xmax)[0]
                                                             for xi in x[::8]) if len(p)]
    centre = np.median(mids, axis=0) if mids else np.zeros(2)
    radii = np.zeros((stations, _BINS))
    mass = np.zeros(stations)
    for i, xi in enumerate(x):
        p, owner = _slice(tri, float(xi), centre, xmin, xmax)
        if len(p):
            radii[i] = _sector_radii(p)
            mass[i] = _union_mass(p, owner)
    filled = np.where(radii > 0, radii, np.nan)
    r_body = np.nan_to_num(np.nanmedian(filled, axis=1))   # fins fill a few sectors; the body fills most
    span = radii.max(axis=1) - r_body                 # how far the fins reach past the body
    xm = x - 0.5 * dx                                 # a growth happens between two stations

    def slender() -> CentreOfPressure:
        m = np.maximum.accumulate(mass)
        dm = np.diff(np.r_[0.0, m])
        xc = float(np.sum(xm * dm) / m[-1]) if m[-1] > 0 else x0 + 0.5 * length
        return CentreOfPressure(xc, xc - x0, length, "slender-body")

    s_max = float(span.max())
    i_tip = int(np.argmax(span))
    rb_ref = float(np.max(r_body))
    if s_max < 0.15 * rb_ref or rb_ref <= 0.0:       # no fins: body alone
        area = math.pi * r_body ** 2
        da = np.diff(np.r_[0.0, area])
        if area.max() <= 0:
            return slender()
        cn = 2.0 * da                                 # per A_ref; A_ref cancels in the CP
        if np.sum(cn) < 0.05 * area.max():            # closed body (sphere, egg): no net normal force, only a
            return None                               # moment, so there is no centre of pressure
        xc = float(np.sum(xm * cn) / np.sum(cn))
        return CentreOfPressure(xc, xc - x0, length, "Barrowman")

    # fin region: the run of stations around the deepest fin section where the fins stick out
    on = span > 0.08 * s_max
    lo = i_tip
    while lo > 0 and on[lo - 1]:
        lo -= 1
    hi = i_tip
    while hi < stations - 1 and on[hi + 1]:
        hi += 1
    n_fins = _count_fins(radii[i_tip], float(r_body[i_tip]), s_max)
    fins_ok = 2 <= n_fins <= 8 and on.sum() == hi - lo + 1           # one fin set, no pods or wings elsewhere
    near_tip = np.nonzero(span[lo:hi + 1] >= 0.95 * s_max)[0]
    cr = (hi - lo + 1) * dx
    ct = len(near_tip) * dx
    if not fins_ok or cr <= 2 * dx:
        return slender()

    # body terms: nose and transitions up to the fins, then the boat-tail
    area = math.pi * r_body ** 2
    da = np.diff(np.r_[0.0, area])
    cn_body = 2.0 * da / (math.pi * rb_ref ** 2)                     # per body cross-section
    d = 2.0 * float(np.median(r_body[lo:hi + 1]))                    # body diameter at the fins
    s = s_max
    x_root = x0 + lo * dx                                            # root leading edge
    x_tip = x_root + near_tip[0] * dx                                # tip leading edge (sweep)
    xr = x_tip - x_root
    lf = math.hypot(s, xr + 0.5 * ct - 0.5 * cr)                     # mid-chord line length
    n_eff = {2: 2.0, 3: 3.0, 4: 4.0}.get(n_fins, 0.5 * n_fins * 2.0)   # beyond 4 fins: grows like N/2 pairs
    cn_fins = (1.0 + 0.5 * d / (s + 0.5 * d)) * (4.0 * n_eff * (s / d) ** 2) \
        / (1.0 + math.sqrt(1.0 + (2.0 * lf / (cr + ct)) ** 2))
    x_fins = x_root + xr * (cr + 2 * ct) / (3 * (cr + ct)) + (cr + ct - cr * ct / (cr + ct)) / 6.0
    total = float(np.sum(cn_body)) + cn_fins
    xc = (float(np.sum(xm * cn_body)) + cn_fins * x_fins) / total
    return CentreOfPressure(xc, xc - x0, length, "Barrowman", n_fins)
