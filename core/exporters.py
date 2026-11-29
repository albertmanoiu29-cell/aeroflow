"""Export to other aerodynamics tools.

* **AVL** (Drela & Youngren's vortex-lattice program; XFLR5 imports it too): a geometry file with the wing,
  horizontal tail and fin as surfaces with NACA sections.
* **Airfoil .dat** (Selig format: XFOIL, XFLR5, the UIUC database).
* **SU2**: a 2-D O-grid around an airfoil (quadrilaterals, markers ``airfoil`` and ``farfield``) and a matching
  Euler / RANS configuration file, ready for ``SU2_CFD``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class AvlPlane:
    name: str = "AeroFlow aircraft"
    mach: float = 0.0
    wing_code: str = "2412"
    span: float = 10.0
    root_chord: float = 1.6
    taper: float = 0.6
    sweep_deg: float = 0.0               # leading edge
    dihedral_deg: float = 4.0
    wing_x: float = 2.4                  # root leading edge (m)
    wing_z: float = 0.0
    htail_span: float = 3.4
    htail_chord: float = 0.9
    htail_x: float = 7.0
    htail_z: float = 0.1
    vtail_height: float = 1.5
    vtail_chord: float = 1.1
    vtail_x: float = 6.8
    cg_x: float | None = None

    @property
    def area(self) -> float:
        return 0.5 * self.span * self.root_chord * (1.0 + self.taper)

    @property
    def mac(self) -> float:
        lam = self.taper
        return 2.0 / 3.0 * self.root_chord * (1 + lam + lam * lam) / (1 + lam)


def _section(x: float, y: float, z: float, chord: float, code: str, ainc: float = 0.0) -> str:
    return (f"SECTION\n#Xle    Yle    Zle     Chord   Ainc\n{x:.4f} {y:.4f} {z:.4f} {chord:.4f} {ainc:.2f}\n"
            f"NACA\n{code}\n")


def avl_text(p: AvlPlane) -> str:
    half = 0.5 * p.span
    tip_x = p.wing_x + half * math.tan(math.radians(p.sweep_deg))
    tip_z = p.wing_z + half * math.tan(math.radians(p.dihedral_deg))
    cg = p.cg_x if p.cg_x is not None else p.wing_x + 0.25 * p.mac
    out = [f"{p.name}\n#Mach\n{p.mach:.3f}\n#IYsym IZsym Zsym\n0 0 0.0\n#Sref Cref Bref\n"
           f"{p.area:.4f} {p.mac:.4f} {p.span:.4f}\n#Xref Yref Zref\n{cg:.4f} 0.0 {p.wing_z:.4f}\n",
           "#" + "=" * 60 + "\nSURFACE\nWing\n#Nchord Cspace Nspan Sspace\n10 1.0 24 1.0\nYDUPLICATE\n0.0\n",
           _section(p.wing_x, 0.0, p.wing_z, p.root_chord, p.wing_code),
           _section(tip_x, half, tip_z, p.root_chord * p.taper, p.wing_code),
           "#" + "=" * 60 + "\nSURFACE\nHorizontal tail\n8 1.0 10 1.0\nYDUPLICATE\n0.0\n",
           _section(p.htail_x, 0.0, p.htail_z, p.htail_chord, "0010"),
           _section(p.htail_x + 0.15 * p.htail_chord, 0.5 * p.htail_span, p.htail_z, 0.65 * p.htail_chord, "0010"),
           "#" + "=" * 60 + "\nSURFACE\nFin\n8 1.0 8 1.0\n",
           _section(p.vtail_x, 0.0, 0.0, p.vtail_chord, "0010"),
           _section(p.vtail_x + 0.35 * p.vtail_chord, 0.0, p.vtail_height, 0.6 * p.vtail_chord, "0010")]
    return "".join(out)


def write_avl(path: str | Path, plane: AvlPlane) -> Path:
    path = Path(path)
    path.write_text(avl_text(plane), encoding="ascii")
    return path


def write_airfoil_dat(path: str | Path, name: str, outline: np.ndarray) -> Path:
    """Selig format: name line, then x y from the trailing edge over the upper surface and back under."""
    p = np.asarray(outline, float)
    if np.allclose(p[0], p[-1]):
        p = p[:-1]
    te = int(np.argmax(p[:, 0]))
    p = np.roll(p, -te, axis=0)
    area = 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
    if area < 0:                    # Selig runs counter-clockwise (upper surface first)
        p = np.vstack([p[:1], p[1:][::-1]])
    p = np.vstack([p, p[:1]])
    lines = [name] + [f"{x:10.6f} {y:10.6f}" for x, y in p]
    path = Path(path)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def o_grid(outline: np.ndarray, n_radial: int = 64, farfield: float = 20.0,
           first_cell: float = 1e-3) -> tuple[np.ndarray, int, int]:
    """Structured O-grid points (n_around × n_radial, x-fastest around) from the closed airfoil ``outline`` (unit
    chord) out to a circle ``farfield`` chords away, with geometric radial stretching from ``first_cell``."""
    p = np.asarray(outline, float)
    if np.allclose(p[0], p[-1]):
        p = p[:-1]
    te = int(np.argmax(p[:, 0]))
    p = np.roll(p, -te, axis=0)
    area = 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
    if area < 0:
        p = np.vstack([p[:1], p[1:][::-1]])                       # counter-clockwise from the TE
    n = len(p)
    seg = np.r_[0.0, np.cumsum(np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T))]
    theta = 2.0 * math.pi * seg[:-1] / seg[-1]
    circle = np.column_stack([0.5 + farfield * np.cos(theta), farfield * np.sin(theta)])
    # radial distribution: geometric growth from the first cell, normalised to reach 1
    lo, hi = 1.0001, 2.0
    for _ in range(80):
        r = 0.5 * (lo + hi)
        if first_cell / farfield * (r ** (n_radial - 1) - 1) / (r - 1) < 1.0:
            lo = r
        else:
            hi = r
    steps = first_cell / farfield * r ** np.arange(n_radial - 1)
    s = np.r_[0.0, np.cumsum(steps)]
    s /= s[-1]
    pts = p[:, None, :] + s[None, :, None] * (circle - p)[:, None, :]
    return pts.reshape(-1, 2), n, n_radial


def write_su2_airfoil(path: str | Path, outline: np.ndarray, n_radial: int = 64, farfield: float = 20.0,
                      mach: float = 0.5, alpha_deg: float = 2.0, reynolds: float = 0.0) -> tuple[Path, Path]:
    """The mesh (``.su2``) and a configuration (``.cfg``, Euler if ``reynolds`` is 0, else RANS SA)."""
    pts, n, m = o_grid(outline, n_radial, farfield)
    idx = lambda i, k: (i % n) * m + k          # noqa: E731
    # counter-clockwise quads (i runs counter-clockwise around the airfoil, k outward)
    quads = [(idx(i, k), idx(i, k + 1), idx(i + 1, k + 1), idx(i + 1, k)) for i in range(n) for k in range(m - 1)]
    path = Path(path)
    lines = ["NDIME= 2", f"NELEM= {len(quads)}"]
    lines += [f"9 {a} {b} {c} {d} {e}" for e, (a, b, c, d) in enumerate(quads)]
    lines.append(f"NPOIN= {len(pts)}")
    lines += [f"{x:.10e} {y:.10e} {k}" for k, (x, y) in enumerate(pts)]
    lines += ["NMARK= 2", "MARKER_TAG= airfoil", f"MARKER_ELEMS= {n}"]
    lines += [f"3 {idx(i, 0)} {idx(i + 1, 0)}" for i in range(n)]
    lines += ["MARKER_TAG= farfield", f"MARKER_ELEMS= {n}"]
    lines += [f"3 {idx(i, m - 1)} {idx(i + 1, m - 1)}" for i in range(n)]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    cfg = path.with_suffix(".cfg")
    viscous = reynolds > 0
    cfg.write_text("\n".join([
        "% SU2 configuration written by AeroFlow Studio",
        f"SOLVER= {'RANS' if viscous else 'EULER'}",
        *(["KIND_TURB_MODEL= SA", f"REYNOLDS_NUMBER= {reynolds:.6g}", "REYNOLDS_LENGTH= 1.0"] if viscous else []),
        f"MACH_NUMBER= {mach:.4f}", f"AOA= {alpha_deg:.3f}", "FREESTREAM_TEMPERATURE= 288.15",
        "REF_ORIGIN_MOMENT_X= 0.25", "REF_LENGTH= 1.0", "REF_AREA= 1.0",
        "MARKER_EULER= ( airfoil )" if not viscous else "MARKER_HEATFLUX= ( airfoil, 0.0 )",
        "MARKER_FAR= ( farfield )", "MARKER_PLOTTING= ( airfoil )", "MARKER_MONITORING= ( airfoil )",
        "NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES", "CFL_NUMBER= 5.0", "CFL_ADAPT= YES",
        "CONV_NUM_METHOD_FLOW= ROE", "MUSCL_FLOW= YES", "SLOPE_LIMITER_FLOW= VENKATAKRISHNAN",
        "TIME_DISCRE_FLOW= EULER_IMPLICIT", "ITER= 3000", "CONV_RESIDUAL_MINVAL= -8",
        f"MESH_FILENAME= {path.name}", "MESH_FORMAT= SU2", "OUTPUT_FILES= (RESTART, PARAVIEW, SURFACE_CSV)",
    ]) + "\n", encoding="ascii")
    return path, cfg
