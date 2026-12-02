"""Built-in internal-flow geometries: closed fluid volumes with flat inlet and outlet caps (and, for machines, the
impeller blades and its rotating zone), ready for an internal OpenFOAM run.

Simple ducts are swept analytically; housings made of several parts (a pump or compressor: inlet pipe + impeller
chamber + spiral volute + outlet pipe) are defined as a signed-distance field (the union is the minimum of the parts'
fields; flat caps come from cutting planes) and turned into one watertight surface by VTK's marching cubes, so no
boolean-geometry library is needed. Impeller blades are separate closed bodies inside the housing: OpenFOAM meshes
the fluid around them, and inside the rotating zone they are the rotating walls. Units: metres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from core.geometry_manager import GeometryModel


@dataclass(frozen=True)
class Cap:
    """A flat inlet or outlet: a point on its plane, the outward normal and a radius that encloses it."""
    point: tuple[float, float, float]
    normal: tuple[float, float, float]
    radius: float


@dataclass
class InternalGeometry:
    model: GeometryModel
    inlet: np.ndarray                     # face masks
    outlet: np.ndarray
    rotor: Optional[dict] = None          # centre, axis, radius, length, rpm (an impeller zone)
    fluid: str = "Water"
    speed: float = 2.0                    # m/s at the inlet
    note: str = ""


# -- surface helpers ---------------------------------------------------------------------------------------------
def _oriented(v: np.ndarray, f: np.ndarray, name: str) -> GeometryModel:
    """A closed model with outward normals (trimesh fixes the winding of watertight meshes)."""
    import trimesh

    m = trimesh.Trimesh(v, f, process=True)
    trimesh.repair.fix_normals(m)
    return GeometryModel(np.asarray(m.vertices, float), np.asarray(m.faces, np.int64), name, None, (name,))


def _merge(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    vs, fs, off = [], [], 0
    for v, f in parts:
        vs.append(v)
        fs.append(f + off)
        off += len(v)
    return np.vstack(vs), np.vstack(fs)


def _cap_mask(model: GeometryModel, cap: Cap) -> np.ndarray:
    tri = model.vertices[model.faces]
    c = tri.mean(axis=1)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    p, nn = np.asarray(cap.point, float), np.asarray(cap.normal, float)
    on_plane = np.abs((c - p) @ nn) < 1e-3 * max(cap.radius, 1e-3) + 1e-6
    inside = np.linalg.norm((c - p) - ((c - p) @ nn)[:, None] * nn, axis=1) < 1.05 * cap.radius
    return on_plane & inside & (np.abs(n @ nn) > 0.99)


def _tube_sweep(path: np.ndarray, radius: Callable[[float], float] | float, n: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Closed tube along a polyline with flat end caps (rotation-minimising frames)."""
    path = np.asarray(path, float)
    m = len(path)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    s /= max(s[-1], 1e-12)
    t = np.gradient(path, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    a = np.array([0.0, 0.0, 1.0]) if abs(t[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(t[0], a)
    u /= np.linalg.norm(u)
    us = [u]
    for k in range(1, m):                         # parallel transport of the frame
        u = us[-1] - (us[-1] @ t[k]) * t[k]
        u /= np.linalg.norm(u)
        us.append(u)
    us = np.array(us)
    ws = np.cross(t, us)
    ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
    r = np.array([radius(si) if callable(radius) else radius for si in s])
    ring = (path[:, None, :] + r[:, None, None] * (np.cos(ang)[None, :, None] * us[:, None, :]
                                                    + np.sin(ang)[None, :, None] * ws[:, None, :]))
    v = ring.reshape(-1, 3)
    faces = []
    for k in range(m - 1):
        for j in range(n):
            a0, a1 = k * n + j, k * n + (j + 1) % n
            b0, b1 = a0 + n, a1 + n
            faces += [(a0, b0, a1), (a1, b0, b1)]
    c0, c1 = len(v), len(v) + 1
    v = np.vstack([v, path[0], path[-1]])
    for j in range(n):
        faces.append((c0, (j + 1) % n, j))
        faces.append((c1, (m - 1) * n + j, (m - 1) * n + (j + 1) % n))
    return v, np.asarray(faces, np.int64)


def _sdf_surface(sdf: Callable[[np.ndarray], np.ndarray], lo, hi, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """The zero level of ``sdf`` (negative inside) as a triangle surface (VTK marching cubes)."""
    import pyvista as pv

    lo, hi = np.asarray(lo, float) - 0.3719 * cell, np.asarray(hi, float)   # no grid point exactly on a cap plane
    dims = np.maximum(np.ceil((hi - lo) / cell).astype(int) + 2, 8)
    grid = pv.ImageData(dimensions=tuple(int(d) for d in dims), spacing=(cell, cell, cell), origin=tuple(lo))
    pts = np.asarray(grid.points)
    vals = np.empty(len(pts))
    for k in range(0, len(pts), 400_000):
        vals[k:k + 400_000] = sdf(pts[k:k + 400_000])
    grid.point_data["d"] = vals
    surf = grid.contour([0.0], scalars="d").triangulate().clean()
    f = np.asarray(surf.faces).reshape(-1, 4)[:, 1:]
    return np.asarray(surf.points, float), f.astype(np.int64)


def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-30), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def _polyline_dist(p: np.ndarray, path: np.ndarray) -> np.ndarray:
    d = np.full(len(p), np.inf)
    for a, b in zip(path[:-1], path[1:]):
        d = np.minimum(d, _seg_dist(p, a, b))
    return d


# -- ducts ----------------------------------------------------------------------------------------------------
def _from_sweep(name: str, path: np.ndarray, radius, fluid: str, speed: float, note: str) -> InternalGeometry:
    v, f = _tube_sweep(path, radius)
    m = _oriented(v, f, name)
    r0 = radius(0.0) if callable(radius) else radius
    r1 = radius(1.0) if callable(radius) else radius
    t0 = path[1] - path[0]
    t1 = path[-1] - path[-2]
    inlet = _cap_mask(m, Cap(tuple(path[0]), tuple(-t0 / np.linalg.norm(t0)), r0))
    outlet = _cap_mask(m, Cap(tuple(path[-1]), tuple(t1 / np.linalg.norm(t1)), r1))
    return InternalGeometry(m, inlet, outlet, None, fluid, speed, note)


def straight_pipe() -> InternalGeometry:
    path = np.column_stack([np.linspace(0, 0.5, 30), np.zeros(30), np.zeros(30)])
    return _from_sweep("Straight pipe (D 50 mm)", path, 0.025, "Water", 1.0,
                       "Developing pipe flow: compare the pressure drop with Darcy-Weisbach (Tools ▸ Pipe system).")


def elbow() -> InternalGeometry:
    r, rb, leg = 0.025, 0.075, 0.15
    a = np.linspace(0, math.pi / 2, 30)
    straight1 = np.column_stack([np.linspace(-leg, 0, 12), np.zeros(12), np.zeros(12)])
    arc = np.column_stack([rb * np.sin(a), rb * (1 - np.cos(a)), np.zeros_like(a)])
    straight2 = np.column_stack([np.full(12, rb), np.linspace(rb, rb + leg, 12), np.zeros(12)])
    path = np.vstack([straight1[:-1], arc, straight2[1:]])
    return _from_sweep("90° pipe elbow", path, r, "Water", 2.0,
                       "Secondary flow (Dean vortices) and the separation on the inside of the bend.")


def u_bend() -> InternalGeometry:
    r, rb, leg = 0.02, 0.06, 0.15
    a = np.linspace(-math.pi / 2, math.pi / 2, 40)
    s1 = np.column_stack([np.linspace(-leg, 0, 12), np.full(12, -rb), np.zeros(12)])
    arc = np.column_stack([rb * np.cos(a), rb * np.sin(a), np.zeros_like(a)])
    s2 = np.column_stack([np.linspace(0, -leg, 12), np.full(12, rb), np.zeros(12)])
    return _from_sweep("180° return bend", np.vstack([s1[:-1], arc, s2[1:]]), r, "Water", 2.0,
                       "A U-bend as in heat exchangers: strong swirl leaves the bend.")


def venturi() -> InternalGeometry:
    def rad(s: float) -> float:
        if s < 0.25:
            return 0.03
        if s < 0.4:
            t = (s - 0.25) / 0.15
            return 0.03 - 0.015 * (3 * t * t - 2 * t ** 3)
        if s < 0.45:
            return 0.015
        if s < 0.8:
            t = (s - 0.45) / 0.35
            return 0.015 + 0.015 * (3 * t * t - 2 * t ** 3)
        return 0.03
    path = np.column_stack([np.linspace(0, 0.6, 80), np.zeros(80), np.zeros(80)])
    return _from_sweep("Venturi meter", path, rad, "Water", 1.0,
                       "Pressure falls in the throat and recovers in the diffuser: the flow meter principle.")


def sudden_expansion() -> InternalGeometry:
    path = np.column_stack([np.linspace(0, 0.6, 121), np.zeros(121), np.zeros(121)])
    return _from_sweep("Sudden expansion (D 30 → 60 mm)", path, lambda s: 0.015 if s < 0.25 else 0.03, "Water", 2.0,
                       "Recirculation behind the step; the Borda-Carnot loss (1 − A1/A2)² ½ρV².")


def t_junction() -> InternalGeometry:
    r, L = 0.025, 0.25

    def sdf(p):
        main = np.maximum(np.hypot(p[:, 1], p[:, 2]) - r, np.abs(p[:, 0]) - L)
        branch = np.maximum(np.hypot(p[:, 0], p[:, 2]) - r, np.maximum(-p[:, 1], p[:, 1] - L))
        return np.minimum(main, branch)

    v, f = _sdf_surface(sdf, (-L - 0.01, -r - 0.01, -r - 0.01), (L + 0.01, L + 0.01, r + 0.01), 0.0025)
    m = _oriented(v, f, "T-junction (flow splits)")
    inlet = _cap_mask(m, Cap((-L, 0, 0), (-1, 0, 0), r))
    outlet = _cap_mask(m, Cap((L, 0, 0), (1, 0, 0), r)) | _cap_mask(m, Cap((0, L, 0), (0, 1, 0), r))
    return InternalGeometry(m, inlet, outlet, None, "Water", 2.0,
                            "The flow divides between the straight run and the branch (two outlets).")


# -- machines: housing (SDF) + blades + rotating zone ---------------------------------------------------------
def _centrifugal(name: str, r_eye: float, r2: float, b: float, r_out: float, blades: int, rpm: float, fluid: str,
                 speed: float, note: str, cell: float) -> InternalGeometry:
    """Axial inlet pipe (+z) → impeller chamber (disc) → spiral volute → tangential outlet pipe (+x)."""
    l_in = 3.0 * r_eye
    # a vaneless gap around the wheel: the rotating zone must keep a few cells away from the stationary housing
    # (OpenFOAM leaks flow through stationary walls that border rotating cells)
    r_ch = 1.25 * r2                              # chamber radius
    h_ch = 2.2 * b                                # chamber height
    # volute: a spiral of growing section around the chamber, then a straight outlet along +x
    th = np.linspace(0.15 * math.pi, 2.0 * math.pi, 48)
    sec = 0.25 * r_out + 0.75 * r_out * (th - th[0]) / (th[-1] - th[0])
    rc = r_ch + 0.6 * sec
    spiral = np.column_stack([rc * np.sin(th), -rc * np.cos(th), np.zeros_like(th)])
    end = spiral[-1]
    l_out = 4.0 * r_out
    out_path = np.array([end, end + np.array([l_out, 0.0, 0.0])])
    x_out = end[0] + l_out

    def sdf(p):
        rad_xy = np.hypot(p[:, 0], p[:, 1])
        inlet_pipe = np.maximum(rad_xy - r_eye, np.maximum(-p[:, 2], p[:, 2] - (0.5 * h_ch + l_in)))
        chamber = np.maximum(rad_xy - r_ch, np.abs(p[:, 2]) - 0.5 * h_ch)
        ang = np.mod(np.arctan2(p[:, 0], -p[:, 1]), 2 * math.pi)
        local = np.interp(np.clip(ang, th[0], th[-1]), th, sec)
        volute = _polyline_dist(p, spiral) - local
        volute = np.where(ang < th[0] - 0.05, np.maximum(volute, rad_xy - r_ch), volute)   # tongue
        outlet = np.maximum(_polyline_dist(p, out_path) - r_out, p[:, 0] - x_out)
        return np.minimum.reduce([inlet_pipe, chamber, volute, outlet])

    ext = r_ch + 2.0 * r_out
    lo = (-ext - cell, -ext - cell, -max(h_ch, 2 * r_out) - cell)
    hi = (max(x_out, ext) + cell, ext + cell, 0.5 * h_ch + l_in + cell)
    v, f = _sdf_surface(sdf, lo, hi, cell)
    housing = (v, f)
    # backswept blades: thin closed strips between the eye and the tip, with axial clearance
    parts = [housing]
    t_bl = max(0.04 * r2, 0.0015)
    hb = b
    for k in range(blades):
        base = 2 * math.pi * k / blades
        rr = np.linspace(0.85 * r_eye, 0.98 * r2, 12)
        ang = base - 0.6 * (rr - rr[0]) / (rr[-1] - rr[0])                 # ~35° backsweep at the tip
        mid = np.column_stack([rr * np.cos(ang), rr * np.sin(ang)])
        tang = np.gradient(mid, axis=0)
        nrm = np.column_stack([-tang[:, 1], tang[:, 0]])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        a_side, b_side = mid + 0.5 * t_bl * nrm, mid - 0.5 * t_bl * nrm
        ring = np.vstack([a_side, b_side[::-1]])                            # closed outline of the blade section
        nr = len(ring)
        vb = np.vstack([np.column_stack([ring, np.full(nr, -0.5 * hb)]), np.column_stack([ring, np.full(nr, 0.5 * hb)])])
        fb = []
        for j in range(nr):
            a0, a1 = j, (j + 1) % nr
            fb += [(a0, a1, a1 + nr), (a0, a1 + nr, a0 + nr)]
        for j in range(1, nr - 1):                                          # caps (fan triangulation of the outline)
            fb += [(0, j + 1, j), (nr, nr + j, nr + j + 1)]
        bm = _oriented(vb, np.asarray(fb, np.int64), "blade")
        parts.append((bm.vertices, bm.faces))
    hv = _oriented(*housing, name)
    v_all, f_all = _merge([(hv.vertices, hv.faces)] + parts[1:])
    model = GeometryModel(v_all, f_all, name, None, (name,))
    inlet = _cap_mask(model, Cap((0.0, 0.0, 0.5 * h_ch + l_in), (0.0, 0.0, 1.0), r_eye))
    outlet = _cap_mask(model, Cap((x_out, end[1], end[2]), (1.0, 0.0, 0.0), r_out))
    rotor = {"centre": (0.0, 0.0, 0.0), "axis": (0.0, 0.0, 1.0), "radius": 1.06 * r2, "length": 1.3 * b, "rpm": rpm}
    return InternalGeometry(model, inlet, outlet, rotor, fluid, speed, note)


def centrifugal_pump() -> InternalGeometry:
    return _centrifugal("Centrifugal pump (water, 1450 rpm)", r_eye=0.03, r2=0.08, b=0.02, r_out=0.025, blades=6,
                        rpm=1450.0, fluid="Water", speed=1.0,
                        note="Water enters the eye, the six backswept blades (rotating zone) fling it outwards and "
                             "the volute collects it into the outlet. Switch the impeller off to compare.", cell=0.004)


def turbo_compressor() -> InternalGeometry:
    return _centrifugal("Turbocharger compressor (air, 90 000 rpm)", r_eye=0.018, r2=0.025, b=0.006, r_out=0.014,
                        blades=10, rpm=90000.0, fluid="Air", speed=30.0,
                        note="Air drawn axially into the compressor wheel, pressurised and delivered through the "
                             "volute. A demonstration geometry: real wheels have twisted, splittered blades. Solved incompressible: fine for the flow pattern, not for pressure ratios above ~1.2 (use the Turbocharger tool for maps).",
                        cell=0.0014)


def axial_fan_duct() -> InternalGeometry:
    """A pipe with an axial fan (twisted flat blades) in a rotating zone at its middle."""
    r, L = 0.05, 0.4
    path = np.column_stack([np.linspace(0, L, 30), np.zeros(30), np.zeros(30)])
    v, f = _tube_sweep(path, r, 48)
    duct = _oriented(v, f, "duct")
    parts = [(duct.vertices, duct.faces)]
    hub = _tube_sweep(np.column_stack([np.linspace(0.17, 0.23, 6), np.zeros(6), np.zeros(6)]), 0.012, 24)
    hm = _oriented(*hub, "hub")
    parts.append((hm.vertices, hm.faces))
    for k in range(5):
        base = 2 * math.pi * k / 5
        rr = np.linspace(0.012, 0.9 * r, 8)
        pitch = np.radians(35.0) * (0.03 / np.maximum(rr, 0.02))          # more twist near the hub
        chord, t = 0.04, 0.002
        corners = []
        for ri, pa in zip(rr, pitch):
            for sx, st in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
                x = 0.2 + sx * chord * math.sin(pa) + st * t * math.cos(pa)
                tang = sx * chord * math.cos(pa) - st * t * math.sin(pa)
                corners.append((x, ri * math.cos(base) - tang * math.sin(base), ri * math.sin(base) + tang * math.cos(base)))
        vb = np.asarray(corners)
        fb = []
        for i in range(len(rr) - 1):
            for j in range(4):
                a0, a1 = 4 * i + j, 4 * i + (j + 1) % 4
                fb += [(a0, a1, a1 + 4), (a0, a1 + 4, a0 + 4)]
        n_last = 4 * (len(rr) - 1)
        fb += [(0, 2, 1), (0, 3, 2), (n_last, n_last + 1, n_last + 2), (n_last, n_last + 2, n_last + 3)]
        bm = _oriented(vb, np.asarray(fb, np.int64), "fan blade")
        parts.append((bm.vertices, bm.faces))
    v_all, f_all = _merge(parts)
    model = GeometryModel(v_all, f_all, "Axial fan in a duct (air, 3000 rpm)", None, ("axial fan",))
    inlet = _cap_mask(model, Cap((0.0, 0.0, 0.0), (-1.0, 0.0, 0.0), r))
    outlet = _cap_mask(model, Cap((L, 0.0, 0.0), (1.0, 0.0, 0.0), r))
    # turning about −x: with this blade pitch the fan pushes the air towards +x (the outlet)
    rotor = {"centre": (0.2, 0.0, 0.0), "axis": (-1.0, 0.0, 0.0), "radius": 0.95 * r, "length": 0.075, "rpm": 3000.0}
    return InternalGeometry(model, inlet, outlet, rotor, "Air", 5.0,
                            "A ducted fan: five twisted blades in a rotating zone push the air along the duct.")


BUILT_IN: dict[str, Callable[[], InternalGeometry]] = {
    "Straight pipe": straight_pipe,
    "90° pipe elbow": elbow,
    "180° return bend": u_bend,
    "Venturi meter": venturi,
    "Sudden expansion": sudden_expansion,
    "T-junction (two outlets)": t_junction,
    "Centrifugal pump (with impeller)": centrifugal_pump,
    "Turbocharger compressor (with wheel)": turbo_compressor,
    "Axial fan in a duct": axial_fan_duct,
}


def build(name: str) -> InternalGeometry:
    return BUILT_IN[name]()


# -- picking: a clicked face grows to the flat region around it ------------------------------------------------------
def flat_region(model: GeometryModel, seed_face: int, angle_tol_deg: float = 2.0) -> np.ndarray:
    """All faces connected to ``seed_face`` that lie in its plane (an inlet or outlet cap clicked in the view)."""
    f = np.asarray(model.faces)
    v = np.asarray(model.vertices)
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    n0 = n[seed_face]
    p0 = tri[seed_face].mean(axis=0)
    ext = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
    ok = (n @ n0 > math.cos(math.radians(angle_tol_deg))) & (np.abs((tri.mean(axis=1) - p0) @ n0) < 1e-4 * ext + 1e-9)
    # connectivity through shared vertices, restricted to the candidate faces
    from collections import defaultdict

    by_vertex = defaultdict(list)
    for k in np.nonzero(ok)[0]:
        for vi in f[k]:
            by_vertex[vi].append(k)
    mask = np.zeros(len(f), bool)
    stack = [seed_face]
    mask[seed_face] = True
    while stack:
        k = stack.pop()
        for vi in f[k]:
            for j in by_vertex[vi]:
                if not mask[j]:
                    mask[j] = True
                    stack.append(j)
    return mask


def nearest_face(model: GeometryModel, point) -> int:
    """The triangle closest to ``point`` (exact point-to-triangle distance, vectorised)."""
    p = np.asarray(point, float).reshape(3)
    tri = np.asarray(model.vertices, float)[np.asarray(model.faces)]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac, ap = b - a, c - a, p - a
    n = np.cross(ab, ac)
    nn = np.maximum(np.einsum("ij,ij->i", n, n), 1e-30)
    # barycentric coordinates of the projection, clamped into the triangle (edges handled by clamping)
    proj = p - (np.einsum("ij,ij->i", ap, n) / nn)[:, None] * n
    v0, v1, v2 = ab, ac, proj - a
    d00, d01, d11 = (np.einsum("ij,ij->i", x, y) for x, y in ((v0, v0), (v0, v1), (v1, v1)))
    d20, d21 = np.einsum("ij,ij->i", v2, v0), np.einsum("ij,ij->i", v2, v1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-30)
    v = np.clip((d11 * d20 - d01 * d21) / den, 0.0, 1.0)
    w = np.clip((d00 * d21 - d01 * d20) / den, 0.0, 1.0)
    s_ = v + w
    v, w = np.where(s_ > 1, v / np.maximum(s_, 1e-30), v), np.where(s_ > 1, w / np.maximum(s_, 1e-30), w)
    q = a + v[:, None] * ab + w[:, None] * ac
    return int(np.argmin(np.linalg.norm(q - p, axis=1)))
