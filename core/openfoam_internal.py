"""Internal flow with OpenFOAM: the fluid flows *through* the geometry (a pipe, a manifold, a valve body, a pump or
turbine housing) from an inlet to an outlet, optionally driven by a rotating impeller.

The geometry is a closed surface around the fluid volume (export the inside of the part, with its open ends
capped). The inlet is the capping face at the low end of the chosen axis, the outlet the one at the high end; they
are found from the triangle normals. The STL is written as three regions (``inlet``, ``outlet``, ``walls``), so
snappyHexMesh makes the patches ``body_inlet``, ``body_outlet`` and ``body_walls``; the mesh is seeded inside the
part and the background block only just encloses it. Boundary conditions: velocity at the inlet (turbulence from
5 % intensity and a length scale of 7 % of the inlet size), zero pressure at the outlet, no-slip walls with wall
layers. An impeller is a rotating cylindrical zone (MRF) with its own axis and speed; switching it off removes the
zone. Function objects record the area-averaged pressure and velocity at both ends and the flow rate.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import numpy as np

from config.settings import FlowConditions, GridQuality
from core import openfoam_bridge as ofb
from core.geometry_manager import GeometryModel

AXES = {"x": 0, "y": 1, "z": 2}
CELLS_ACROSS_INLET = {GridQuality.COARSE: 8, GridQuality.MEDIUM: 12, GridQuality.FINE: 18}
INTERNAL_SURFACE_LEVELS = {GridQuality.COARSE: (1, 1), GridQuality.MEDIUM: (1, 2), GridQuality.FINE: (2, 3)}
INTERNAL_MAX_CELLS = 3_000_000


@dataclass(frozen=True)
class RotorZone:
    centre: tuple[float, float, float]
    axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    radius: float = 0.05                 # m, encloses the impeller
    length: float = 0.03                 # m along the axis
    rpm: float = 3000.0
    on: bool = True


@dataclass(frozen=True)
class InternalCase:
    conditions: FlowConditions           # the fluid, its temperature and the inlet speed (velocity_ms)
    axis: str = "x"                      # inlet at the low end of this axis, outlet at the high end
    quality: GridQuality = GridQuality.MEDIUM
    iterations: int = 800
    layers: int = 3
    turbulence: str = "kOmegaSST"
    n_procs: int = 1
    esi: bool = False
    rotor: Optional[RotorZone] = None
    open_inlet: bool = False             # True: inlet open to a tank (total pressure 0), the machine sets the flow
    outlet_pressure: float = 0.0         # Pa at the outlet above the inlet tank (the head the machine works against)


@dataclass
class Ends:
    inlet: np.ndarray                    # face masks
    outlet: np.ndarray
    inlet_centre: np.ndarray
    outlet_centre: np.ndarray
    inlet_area: float
    outlet_area: float
    inlet_normal: np.ndarray = None      # outward unit normal of the inlet cap (the inflow is opposite)


def find_ends(model: GeometryModel, axis: str = "x", tol: float = 0.01) -> Ends:
    """The capping faces at both ends of ``axis``: flat triangles within ``tol`` of the extent of the end planes
    whose normals point out along the axis."""
    k = AXES[axis]
    v = np.asarray(model.vertices, float)
    f = np.asarray(model.faces)
    tri = v[f]
    cen = tri.mean(axis=1)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(n, axis=1)
    nn = n / np.maximum(2.0 * area, 1e-30)[:, None]
    lo, hi = v[:, k].min(), v[:, k].max()
    ext = max(hi - lo, 1e-12)
    inlet = (cen[:, k] < lo + tol * ext) & (np.abs(nn[:, k]) > 0.95)
    outlet = (cen[:, k] > hi - tol * ext) & (np.abs(nn[:, k]) > 0.95)
    if not inlet.any() or not outlet.any():
        raise ValueError(f"No flat inlet / outlet faces at the two ends of the {axis} axis: cap the open ends of the "
                         "part (the inlet at the low end, the outlet at the high end) or choose another axis.")

    return ends_from_masks(model, inlet, outlet)


def ends_from_masks(model: GeometryModel, inlet: np.ndarray, outlet: np.ndarray) -> Ends:
    """Inlet and outlet from face masks (picked in the view, or a built-in geometry's caps). The model's face normals
    must point out of the fluid (built-in and repaired models do)."""
    inlet, outlet = np.asarray(inlet, bool), np.asarray(outlet, bool)
    if not inlet.any() or not outlet.any():
        raise ValueError("Pick the inlet and the outlet first (click a flat end face of the part for each).")
    if (inlet & outlet).any():
        raise ValueError("A face cannot be both inlet and outlet.")
    v = np.asarray(model.vertices, float)
    tri = v[np.asarray(model.faces)]
    cen = tri.mean(axis=1)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(n, axis=1)

    def centre(m):
        return (cen[m] * area[m, None]).sum(axis=0) / area[m].sum()

    n_in = n[inlet].sum(axis=0)
    n_in /= max(np.linalg.norm(n_in), 1e-30)
    return Ends(inlet, outlet, centre(inlet), centre(outlet), float(area[inlet].sum()), float(area[outlet].sum()), n_in)


def rotor_faces(model: GeometryModel, ends: Ends, rz: Optional[RotorZone]) -> np.ndarray:
    """The rotating walls: the wall faces inside the rotating zone (the impeller). Everything else is a stationary,
    non-rotating patch: a rotating-wall condition outside the zone pushes fluid through the wall."""
    walls = ~(ends.inlet | ends.outlet)
    if rz is None:
        return np.zeros(len(walls), bool)
    c = np.asarray(model.vertices, float)[np.asarray(model.faces)].mean(axis=1) - np.asarray(rz.centre, float)
    a = np.asarray(rz.axis, float)
    a = a / max(np.linalg.norm(a), 1e-12)
    ax = c @ a
    radial = np.linalg.norm(c - ax[:, None] * a, axis=1)
    return walls & (radial < rz.radius) & (np.abs(ax) < 0.5 * rz.length)


def _write_regions_stl(model: GeometryModel, ends: Ends, path: Path, rotor: Optional[np.ndarray] = None) -> None:
    tri = np.asarray(model.vertices, float)[np.asarray(model.faces)]
    nrm = np.asarray(model.face_normals)
    rotor = np.zeros(len(tri), bool) if rotor is None else rotor
    walls = ~(ends.inlet | ends.outlet | rotor)
    out = []
    regions = [("inlet", ends.inlet), ("outlet", ends.outlet), ("walls", walls)]
    if rotor.any():
        regions.append(("rotor", rotor))
    for name, mask in regions:
        out.append(f"solid {name}")
        for nv, t in zip(nrm[mask], tri[mask]):
            out.append(f"facet normal {nv[0]:.7e} {nv[1]:.7e} {nv[2]:.7e}\n outer loop")
            out.extend(f"  vertex {q[0]:.9e} {q[1]:.9e} {q[2]:.9e}" for q in t)
            out.append(" endloop\nendfacet")
        out.append(f"endsolid {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="ascii")


def _inside_point(model: GeometryModel, ends: Ends, step: float) -> np.ndarray:
    """A point in the fluid just behind the inlet (inside the part, outside any blades)."""
    inward = -np.asarray(ends.inlet_normal, float)
    jitter = step * np.array([0.0123, 0.0217, 0.0331])           # off any symmetry plane
    try:
        import trimesh

        mesh = trimesh.Trimesh(np.asarray(model.vertices), np.asarray(model.faces), process=False)
        for mult in (3.0, 5.0, 8.0, 12.0, 20.0):
            p = ends.inlet_centre + mult * step * inward + jitter
            if mesh.contains(p[None, :])[0]:
                return p
    except Exception:  # noqa: BLE001 - the inside test needs a watertight mesh; fall back to the guess
        pass
    return ends.inlet_centre + 3.0 * step * inward + jitter


def _patch_entries(field: str, v: tuple, k_in: float, w_in: float, nu: float, open_inlet: bool = False,
                   p_out: float = 0.0) -> str:
    vec = ofb._vec(v)
    if field == "U":
        inlet = ("type pressureInletOutletVelocity; value uniform (0 0 0);" if open_inlet
                 else f"type fixedValue; value uniform {vec};")
        outlet = "type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0);"
    elif field == "p":                   # kinematic pressure (p / ρ)
        inlet = ("type totalPressure; p0 uniform 0; value uniform 0;" if open_inlet else "type zeroGradient;")
        outlet = f"type fixedValue; value uniform {p_out:.9g};"
    elif field == "nut":
        inlet = outlet = "type calculated; value uniform 0;"
    else:
        val = {"k": k_in, "omega": w_in, "epsilon": 0.09 * k_in * w_in, "nuTilda": 3.0 * nu}[field]
        inlet = (f"type inletOutlet; inletValue uniform {val:.9g}; value uniform {val:.9g};" if open_inlet
                 else f"type fixedValue; value uniform {val:.9g};")
        outlet = f"type inletOutlet; inletValue uniform {val:.9g}; value uniform {val:.9g};"
    return f"    body_inlet\n    {{\n        {inlet}\n    }}\n    body_outlet\n    {{\n        {outlet}\n    }}\n"


def _functions(case: InternalCase) -> str:
    def avg(name: str, patch: str) -> str:
        return f"""    {name}
    {{
        type            surfaceFieldValue;
        libs            ("libfieldFunctionObjects.so");
        writeControl    timeStep;
        writeInterval   1;
        log             no;
        writeFields     false;
        regionType      patch;              // ESI / openfoam.com
        name            {patch};
        select          patch;              // openfoam.org
        patch           {patch};
        operation       areaAverage;
        fields          (p U);
    }}
"""
    flow = """    flowRate
    {
        type            surfaceFieldValue;
        libs            ("libfieldFunctionObjects.so");
        writeControl    timeStep;
        writeInterval   1;
        log             no;
        writeFields     false;
        regionType      patch;
        name            body_outlet;
        select          patch;
        patch           body_outlet;
        operation       sum;
        fields          (phi);
    }
"""
    flow_in = flow.replace("flowRate", "flowRateInlet").replace("body_outlet", "body_inlet")
    return avg("inletAverage", "body_inlet") + avg("outletAverage", "body_outlet") + flow + flow_in


def _rotor_files(rz: RotorZone) -> dict[str, str]:
    a = np.asarray(rz.axis, float)
    a = a / max(np.linalg.norm(a), 1e-12)
    c = np.asarray(rz.centre, float)
    p1, p2 = c - 0.5 * rz.length * a, c + 0.5 * rz.length * a
    omega = rz.rpm * 2.0 * math.pi / 60.0
    mrf = ofb._header("dictionary", "MRFProperties") + f"""impeller
{{
    cellZone            rotor;
    active              yes;
    nonRotatingPatches  (body_inlet body_outlet body_walls);
    origin              {ofb._vec(c)};
    axis                {ofb._vec(a)};
    omega               {omega:.9g};
}}
"""
    zones = ofb._header("dictionary", "createZonesDict") + f"""rotor
{{
    type        cylinder;
    zoneType    cell;
    point1      {ofb._vec(p1)};
    point2      {ofb._vec(p2)};
    radius      {rz.radius:.9g};
}}
"""
    topo = ofb._header("dictionary", "topoSetDict") + f"""actions
(
    {{
        name    rotor;
        type    cellZoneSet;
        action  new;
        source  cylinderToCell;
        p1      {ofb._vec(p1)};
        p2      {ofb._vec(p2)};
        radius  {rz.radius:.9g};
    }}
);
"""
    return {"constant/MRFProperties": mrf, "system/createZonesDict": zones, "system/topoSetDict": topo}


def write_internal_case(model: GeometryModel, case: InternalCase, case_dir: Optional[Path] = None,
                        ends: Optional[Ends] = None):
    """Write the case (inlet / outlet from ``ends``, else the caps at the two ends of ``case.axis``); returns
    ``(layout, settings, ends)`` for :class:`core.openfoam_bridge.OpenFOAMRunner`."""
    ends = ends if ends is not None else find_ends(model, case.axis)
    cond = replace(case.conditions, alpha_deg=0.0, beta_deg=0.0)
    rotor_on = case.rotor is not None and case.rotor.on and case.rotor.rpm > 0
    settings = ofb.CaseSettings(conditions=cond, quality=case.quality, iterations=case.iterations,
                                n_procs=case.n_procs, boundary_layers=case.layers, turbulence=case.turbulence,
                                mrf_rpm=case.rotor.rpm if rotor_on else 0.0, esi=case.esi)
    layout = ofb.write_case(model, settings, case_dir)
    d = layout.case_dir
    info = model.info
    d_in = math.sqrt(4.0 * ends.inlet_area / math.pi)
    base = d_in / CELLS_ACROSS_INLET.get(case.quality, 12)
    lo = np.asarray(info.bounds_min, float) - 2.5 * base
    hi = np.asarray(info.bounds_max, float) + 2.5 * base
    cells = np.maximum(np.ceil((hi - lo) / base).astype(int), 4)
    loc = _inside_point(model, ends, base)
    v = [float(x) + 0.0 for x in -np.asarray(ends.inlet_normal) * cond.velocity_ms]   # inwards (+0.0: no "-0")
    atm = cond.atmosphere
    nu = atm.dynamic_viscosity / atm.density
    k_in = 1.5 * (0.05 * cond.velocity_ms) ** 2
    w_in = math.sqrt(max(k_in, 1e-12)) / (0.09 ** 0.25 * 0.07 * d_in)
    layout = replace(layout, domain_min=tuple(lo), domain_max=tuple(hi), cells=tuple(int(c) for c in cells),
                     base_cell=float(base), location_in_mesh=tuple(float(x) for x in loc), lateral_type="slip",
                     freestream=tuple(v), nu=float(nu), k_inlet=float(k_in), omega_inlet=float(w_in))
    rotor_mask = rotor_faces(model, ends, case.rotor if rotor_on else None)
    _write_regions_stl(model, ends, d / "constant/triSurface/geometry.stl", rotor_mask)
    (d / "constant/geometry").mkdir(parents=True, exist_ok=True)
    (d / "constant/geometry/geometry.stl").write_text((d / "constant/triSurface/geometry.stl").read_text(), encoding="ascii")
    preset = ofb.OPENFOAM_MESH_PRESETS[case.quality]
    # The base cell already resolves the inlet (8-18 cells across it), so the walls need far less refinement than
    # external flow (levels 3-4 there would give ~0.2 mm cells in a turbocharger and stall snappyHexMesh).
    lmin, lmax = INTERNAL_SURFACE_LEVELS.get(case.quality, (1, 2))
    if rotor_on:                         # blades are thin: at least two levels, a quarter of the base cell
        lmax = max(lmax, 2)
    preset = replace(preset, boundary_layers=int(max(0, min(case.layers, 20))), surface_min_level=lmin,
                     surface_max_level=lmax)
    (d / "system/blockMeshDict").write_text(ofb._block_mesh_dict(layout), encoding="utf-8")
    snappy = ofb._snappy_dict(layout, info, preset, case.quality)
    snappy = snappy.replace('        "body.*"\n        {\n            nSurfaceLayers',
                            '        "body_(walls|rotor)"\n        {\n            nSurfaceLayers')   # none on the ends
    snappy = snappy.replace("maxGlobalCells      8000000;", f"maxGlobalCells      {INTERNAL_MAX_CELLS};")
    # the external-flow refinement box would refine the whole inside of the part (8x the cells per level): off
    snappy = re.sub(r"(mode inside;\s*level\s+)\d+;", r"\g<1>0;", snappy)
    snappy = re.sub(r"levels\s*\(\(1E15 \d+\)\);", "levels ((1E15 0));", snappy)
    (d / "system/snappyHexMeshDict").write_text(snappy, encoding="utf-8")
    for rel in ("system/surfaceFeaturesDict", "system/surfaceFeatureExtractDict"):
        f = d / rel
        if f.exists():                    # only edges sharper than 60°: not the facets of a smooth curved housing
            f.write_text(f.read_text(encoding="utf-8").replace("includedAngle       150;", "includedAngle       120;")
                         .replace("includedAngle   150;", "includedAngle   120;"), encoding="utf-8")
    # fields: internal flow along the axis, inlet / outlet patches before the "body.*" wall entry
    for fname in ("U", "p", "k", "omega", "epsilon", "nuTilda", "nut"):
        path = d / "0" / fname
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        if fname == "U":
            text = re.sub(r"internalField\s+uniform\s+\([^)]*\);", "internalField   uniform (0 0 0);", text)
        text = text.replace('    "body.*"', _patch_entries(fname, tuple(v), k_in, w_in, nu, case.open_inlet,
                                                         case.outlet_pressure / atm.density) + '    "body.*"', 1)
        path.write_text(text, encoding="utf-8")
    ctrl = (d / "system/controlDict").read_text(encoding="utf-8")
    ctrl = ctrl.replace('patches         ("body.*");', 'patches         ("body_(walls|rotor)");')
    ctrl = ctrl.replace("functions\n{\n", "functions\n{\n" + _functions(case), 1)
    (d / "system/controlDict").write_text(ctrl, encoding="utf-8")
    if rotor_on or case.open_inlet:      # rotating machines: gentler SIMPLE relaxation (strong swirl, recirculation)
        fv = (d / "system/fvSolution").read_text(encoding="utf-8")
        fv = re.sub(r"(fields\s*\{\s*p\s+)[0-9.]+;", r"\g<1>0.2;", fv)
        fv = re.sub(r'(\b(?:U|k|omega|epsilon|nuTilda|"\.\*")\s+)0\.7;', r"\g<1>0.5;", fv)
        (d / "system/fvSolution").write_text(fv, encoding="utf-8")
    if rotor_on:
        for rel, text in _rotor_files(case.rotor).items():
            (d / rel).write_text(text, encoding="utf-8")
        if not case.esi:          # rotating walls inside the zone (OpenFOAM.org)
            u = (d / "0/U").read_text(encoding="utf-8")
            # the shared writer made every body wall rotate for mrf_rpm > 0: the housing must stay put
            u = re.sub(r'("body\.\*"\s*\{\s*type\s+)MRFnoSlip;', r"\1noSlip;", u)
            u = u.replace('    "body.*"', '    body_rotor\n    {\n        type            MRFnoSlip;\n    }\n    "body.*"', 1)
            (d / "0/U").write_text(u, encoding="utf-8")
    else:
        for rel in ("constant/MRFProperties", "system/createZonesDict", "system/topoSetDict"):
            (d / rel).unlink(missing_ok=True)
    return layout, settings, ends


@dataclass
class InternalResult:
    flow_rate: float                     # m³/s through the outlet
    p_in: float                          # Pa, area-averaged static (gauge, outlet = 0)
    p_out: float
    v_in: float                          # m/s, area-averaged speed
    v_out: float
    dp_static: float                     # Pa
    dp_total: float                      # Pa (static + dynamic difference)
    loss_coefficient: float              # K = Δp_total / (½ ρ V_in²)
    reynolds: float
    yplus: tuple[float, float, float]    # min, max, mean on the walls (nan if not written)
    flow_in: float = math.nan            # m³/s through the inlet (mass balance check)
    pressure_rise: float = 0.0           # Pa, total pressure gained (a pump / fan / compressor; = −dp_total)
    head: float = 0.0                    # m of the fluid
    hydraulic_power: float = 0.0         # W = Q × pressure rise


def _last_row(path: Path) -> list[float]:
    rows = [ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln and not ln.startswith("#")]
    nums = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", rows[-1].replace("(", " ").replace(")", " "))
    return [float(x) for x in nums]


def read_results(case_dir: Path, case: InternalCase, ends: Ends) -> InternalResult:
    pp = Path(case_dir) / "postProcessing"

    def latest(name: str) -> Path:
        files = sorted(pp.glob(f"{name}/*/*.dat"), key=lambda p: p.stat().st_mtime)
        if not files:
            raise FileNotFoundError(f"No {name} output in {pp}")
        return files[-1]

    st = case.conditions.atmosphere
    rho = st.density
    ri = _last_row(latest("inletAverage"))       # time, p, Ux, Uy, Uz
    ro = _last_row(latest("outletAverage"))
    q = abs(_last_row(latest("flowRate"))[1])
    p_in, p_out = ri[1] * rho, ro[1] * rho       # kinematic -> Pa
    v_in, v_out = float(np.linalg.norm(ri[2:5])), float(np.linalg.norm(ro[2:5]))
    dps = p_in - p_out
    dpt = dps + 0.5 * rho * (v_in ** 2 - v_out ** 2)
    d_in = math.sqrt(4.0 * ends.inlet_area / math.pi)
    yplus = (math.nan, math.nan, math.nan)
    try:
        for ln in latest("yPlus").read_text(encoding="utf-8", errors="replace").splitlines():
            if "body_walls" in ln:
                nums = [float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", ln.split("body_walls")[1])]
                if len(nums) >= 3:
                    yplus = (nums[0], nums[1], nums[2])
    except FileNotFoundError:
        pass
    rise = -dpt
    try:
        q_in = abs(_last_row(latest("flowRateInlet"))[1])
    except FileNotFoundError:
        q_in = math.nan
    return InternalResult(q, p_in, p_out, v_in, v_out, dps, dpt, dpt / max(0.5 * rho * v_in ** 2, 1e-12),
                          rho * v_in * d_in / st.dynamic_viscosity, yplus, q_in, rise, rise / (rho * 9.80665), q * rise)


def first_cell_height(speed: float, length: float, nu: float, y_plus: float = 50.0) -> float:
    """Wall-normal height of the first cell for a target y+ (flat-plate skin friction, Schlichting)."""
    re = max(speed * length / max(nu, 1e-12), 1.0)
    cf = (2.0 * math.log10(re) - 0.65) ** -2.3
    u_tau = speed * math.sqrt(0.5 * cf)
    return y_plus * nu / max(u_tau, 1e-12)


def mass_imbalance(r: InternalResult) -> float:
    """|outflow − inflow| / inflow: a converged incompressible solution has (almost) none."""
    if not math.isfinite(r.flow_in) or r.flow_in <= 0:
        return math.nan
    return abs(r.flow_rate - r.flow_in) / r.flow_in
