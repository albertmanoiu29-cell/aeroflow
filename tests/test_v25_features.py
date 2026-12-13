"""Checks for 2.5: fluids, pipe systems and pumps, internal flow in the Live Flow Lab, turbochargers, the internal
OpenFOAM case writer, engine calibration and the streamline replay."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest


# -- fluids --------------------------------------------------------------------------------------------------------
def test_fluid_properties_and_conditions() -> None:
    from config.settings import FlowConditions
    from core import fluids

    w = FlowConditions(fluid="Water", temperature_offset_k=5.0).atmosphere          # 20 °C
    assert w.density == pytest.approx(998.2) and w.dynamic_viscosity == pytest.approx(1.002e-3)
    assert FlowConditions(fluid="Water", velocity_ms=10).mach < 0.01
    h2 = FlowConditions(fluid="Hydrogen").atmosphere
    assert h2.density == pytest.approx(101325 / (4124.2 * 288.15), rel=1e-3)
    air = FlowConditions().atmosphere
    assert air.density == pytest.approx(1.225, rel=1e-3)                            # unchanged default
    assert fluids.cavitation_number("Water", 10.0) == pytest.approx((101325 - 1705) / (0.5 * 999.1 * 100), rel=0.02)
    assert math.isinf(fluids.cavitation_number("Air", 10.0))
    oil = fluids.get("Engine oil (SAE 30)")
    assert oil.properties(273.15 + 100)[1] < oil.properties(273.15 + 20)[1] / 20     # viscosity falls steeply


def test_user_fluid_and_unknown_fluid(tmp_path, monkeypatch) -> None:
    from config.settings import FlowConditions
    from core import fluids
    from utils.validators import validate_flow_conditions

    monkeypatch.setattr(fluids, "_user_file", lambda: tmp_path / "fluids.json")
    fluids.save_user_fluids([fluids.constant_fluid("Slurry", 1300.0, 0.02)])
    assert FlowConditions(fluid="Slurry").atmosphere.density == pytest.approx(1300.0)
    safe, res = validate_flow_conditions(FlowConditions(fluid="Nonexistent"))
    assert safe.fluid == "Air" and res.warnings


def test_project_round_trip_keeps_the_fluid(tmp_path) -> None:
    from config.settings import FlowConditions, GeometryPreset
    from core.geometry_manager import build_preset
    from core.project import ProjectState, load_project, save_project

    p = save_project(tmp_path / "p.aeroflow", build_preset(GeometryPreset.NACA_0012),
                     ProjectState(conditions=FlowConditions(velocity_ms=3.0, fluid="Sea water")))
    _m, st = load_project(p, tmp_path / "scratch")
    assert st.conditions.fluid == "Sea water" and st.conditions.velocity_ms == 3.0


# -- pipes and pumps --------------------------------------------------------------------------------------------
def test_pipe_system_and_network_agree() -> None:
    from core import pipes as P

    a, b = P.Pipe(5, 0.1, k_minor=0.8), P.Pipe(100, 0.1, k_minor=1.77)
    s = P.SeriesSystem([a, b], P.Pump(), 10.0)
    op = P.operating_point(s)
    assert op.head == pytest.approx(s.system_head(op.flow, 998.2, 1e-3), rel=1e-6)
    net = P.solve_network([P.Node(head=0.0), P.Node(), P.Node(), P.Node(head=10.0)],
                          [P.Element(0, 1, a), P.Element(1, 2, s.pump), P.Element(2, 3, b)])
    assert net.converged and net.flows[0] == pytest.approx(op.flow, rel=1e-5)
    s.pump.on = False
    assert P.operating_point(s).flow == 0.0                       # non-return valve closed
    branched = P.solve_network([P.Node(head=30), P.Node(), P.Node(head=10), P.Node(head=5)],
                               [P.Element(0, 1, P.Pipe(50, 0.15)), P.Element(1, 2, P.Pipe(80, 0.1)),
                                P.Element(1, 3, P.Pipe(120, 0.1))])
    assert branched.flows[0] == pytest.approx(branched.flows[1] + branched.flows[2], abs=1e-9)


def test_pump_startup_reaches_the_operating_point() -> None:
    from core import pipes as P

    s = P.SeriesSystem([P.Pipe(5, 0.1, k_minor=0.8), P.Pipe(100, 0.1, k_minor=1.77)], P.Pump(), 10.0)
    tr = P.startup(s, t_end=20.0, switch_off_at=12.0)
    q_op = P.operating_point(s).flow
    k = int(np.searchsorted(tr["t"], 11.0))
    assert tr["flow"][0] == 0 and tr["flow"][k] == pytest.approx(q_op, rel=0.02) and tr["flow"][-1] < 0.05 * q_op


def test_laminar_oil_pressure_drop_is_hagen_poiseuille() -> None:
    from core import pipes as P

    p = P.Pipe(10.0, 0.05)
    rho, mu, q = 880.0, 0.29, 1e-3
    v = q / p.area
    assert p.head_loss(q, rho, mu) == pytest.approx(32 * mu * 10.0 * v / (rho * P.G * 0.05 ** 2), rel=1e-9)


# -- Live Flow Lab internal flow ---------------------------------------------------------------------------------
def test_duct_flow_and_pump_switch() -> None:
    from core.ducts import KINDS, duct_mask
    from core.lbm2d import FlowLab2D

    for k in KINDS:
        m, ref = duct_mask(k, 200, 80)
        assert m.shape == (80, 200) and 0.2 < m.mean() < 0.9 and ref > 0
    lab = FlowLab2D(200, 80)
    m, ref = duct_mask("Sudden expansion", 200, 80)
    lab.set_obstacle(m, ref)
    lab.set_reynolds(100)
    for _ in range(40):
        lab.step(50, dye=False, particles=False)
    running = float(lab.ux[~m].mean())
    assert running > 0.05 and float(lab.ux[~m].min()) < 0                         # recirculation after the step
    lab.set_pump(False)
    for _ in range(80):
        lab.step(50, dye=False, particles=False)
    assert abs(float(lab.ux[~m].mean())) < 0.4 * running and lab._pump_level(lab.steps) == 0.0
    lab.reset()
    assert not lab.pump_on and lab._inlet_speed() == 0.0


# -- turbocharger --------------------------------------------------------------------------------------------
def test_turbo_match_and_map() -> None:
    from core import turbo as T

    c, t = T.Compressor(), T.Turbine()
    r = T.match(c, t, 0.12, 1000.0)
    assert 1.4 < r.boost_ratio < 2.8 and r.compressor_power == pytest.approx(r.turbine_power, rel=1e-4)
    more = T.match(c, t, 0.12, 1000.0, wastegate=0.4)
    assert more.boost_ratio < r.boost_ratio                        # opening the wastegate lowers the boost
    mp = T.compressor_map(c, 200000.0)
    assert np.all(np.diff(mp.surge[1]) > 0)                        # surge pressure ratio rises with speed
    assert 0.0 < c.slip < 1.0


# -- internal OpenFOAM case (files only) ------------------------------------------------------------------------
def test_internal_case_files(tmp_path: Path) -> None:
    import trimesh

    from config.settings import FlowConditions, GridQuality
    from core import openfoam_internal as oi
    from core.geometry_manager import GeometryModel

    cyl = trimesh.creation.cylinder(radius=0.025, height=0.5, sections=32)
    cyl.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
    m = GeometryModel(np.asarray(cyl.vertices), np.asarray(cyl.faces), "pipe", None, ("pipe",))
    ends = oi.find_ends(m, "x")
    assert ends.inlet_area == pytest.approx(math.pi * 0.025 ** 2, rel=0.02) and ends.inlet_centre[0] < ends.outlet_centre[0]
    case = oi.InternalCase(FlowConditions(velocity_ms=1.0, fluid="Water"), "x", GridQuality.COARSE,
                           rotor=oi.RotorZone((0, 0, 0), (1, 0, 0), 0.02, 0.06, 1500.0))
    layout, settings, _e = oi.write_internal_case(m, case, tmp_path / "case")
    d = layout.case_dir
    stl = (d / "constant/triSurface/geometry.stl").read_text()
    assert stl.splitlines().count("solid inlet") == 1 and "solid walls" in stl
    assert "body_inlet" in (d / "0/U").read_text() and "fixedValue; value uniform (1 0 0)" in (d / "0/U").read_text()
    assert '"body_(walls|rotor)"' in (d / "system/snappyHexMeshDict").read_text()
    assert "flowRate" in (d / "system/controlDict").read_text()
    assert "nonRotatingPatches  (body_inlet body_outlet body_walls)" in (d / "constant/MRFProperties").read_text()
    assert np.all(np.asarray(layout.domain_max) - np.asarray(layout.domain_min) < 0.7)     # wraps the part only
    fv = (d / "system/fvSolution").read_text()
    assert "p               0.2;" in fv and "consistent      no;" in fv.split("SIMPLE")[1]   # machines: gentle SIMPLE
    off = oi.InternalCase(**{**case.__dict__, "rotor": oi.RotorZone((0, 0, 0), on=False)})
    layout2, _s, _e = oi.write_internal_case(m, off, tmp_path / "case2")
    assert not (layout2.case_dir / "constant/MRFProperties").exists()
    assert oi.first_cell_height(10.0, 1.0, 1.5e-5) == pytest.approx(1.3e-3, rel=0.5)


# -- calibration -----------------------------------------------------------------------------------------------
def test_calibration_band(tmp_path, monkeypatch) -> None:
    from core import calibration as cal

    monkeypatch.setattr(cal, "_file", lambda: tmp_path / "cal.json")
    assert cal.band() is None
    for a, (ci, co) in enumerate(((0.2, 0.18), (0.4, 0.37), (0.6, 0.55), (0.8, 0.74))):
        cal.add(cal.Pair("wing", "Air", float(a), 50.0, ci, 0.01, co, 0.012))
    b = cal.band()
    assert b.n == 4 and b.cl_error == pytest.approx(0.04, abs=0.011) and b.cd_error_rel == pytest.approx(1 / 6, rel=1e-6)
    assert b.cl_fit[1] == pytest.approx(0.93, abs=0.02)


# -- streamline replay helper ------------------------------------------------------------------------------------
def test_replay_reveals_segments_in_order() -> None:
    import pyvista as pv

    from visualization.replay import StreamlineReplay

    class Plot:
        def add_mesh(self, *a, **k):
            return None

        def render(self):
            return None

        def remove_actor(self, *a, **k):
            return None

    pts = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    lines = pv.PolyData(pts, lines=np.array([3, 0, 1, 2, 2, 3, 4]))
    lines.point_data["IntegrationTime"] = np.array([0, 1, 2, 0, 1], float)
    lines.point_data["velocity"] = np.tile([1.0, 0, 0], (5, 1))
    rp = StreamlineReplay(Plot(), lines, 1.0)
    rp.frame(0.5, render=False)
    assert rp.poly.n_lines == 0 and rp.poly.n_verts == 0 and rp.heads.n_verts == 0     # nothing ahead is drawn
    rp.frame(1.0, render=False)
    assert rp.poly.n_lines == 2 and rp.heads.n_verts == 2           # first segment of each line, two fronts drawn
    rp.frame(5.0, render=False)
    assert rp.poly.n_lines == 3


# -- 2.6: built-in internal geometries, picking, inlets in any direction -------------------------------------------
def test_internal_geometries_are_closed_with_caps() -> None:
    import trimesh

    from core import internal_geometries as ig

    for name in ("Straight pipe", "90° pipe elbow", "T-junction (two outlets)", "Centrifugal pump (with impeller)",
                 "Axial fan in a duct"):
        g = ig.build(name)
        bodies = trimesh.Trimesh(g.model.vertices, g.model.faces, process=False).split(only_watertight=False)
        assert all(b.is_watertight for b in bodies), name
        assert g.inlet.any() and g.outlet.any() and not (g.inlet & g.outlet).any(), name
        assert (g.rotor is not None) == ("pump" in name or "fan" in name), name
    pump = ig.build("Centrifugal pump (with impeller)")
    assert len(trimesh.Trimesh(pump.model.vertices, pump.model.faces, process=False).split(only_watertight=False)) == 7


def test_click_selects_the_whole_flat_face() -> None:
    from core import internal_geometries as ig
    from core import openfoam_internal as oi

    g = ig.build("90° pipe elbow")
    c = g.model.vertices[g.model.faces[g.outlet]].mean(axis=(0, 1))
    picked = ig.flat_region(g.model, ig.nearest_face(g.model, c + np.array([0.004, 0.0, 0.003])))
    assert (picked == g.outlet).all()
    e = oi.ends_from_masks(g.model, g.inlet, g.outlet)
    assert e.inlet_normal == pytest.approx([-1.0, 0.0, 0.0], abs=1e-6)          # outward at the inlet: flow is +x
    with pytest.raises(ValueError):
        oi.ends_from_masks(g.model, g.inlet, g.inlet)


def test_internal_case_inflow_follows_the_inlet(tmp_path: Path) -> None:
    from config.settings import FlowConditions, GridQuality
    from core import internal_geometries as ig
    from core import openfoam_internal as oi

    g = ig.build("90° pipe elbow")
    # flow entering through the elbow's other end: the inflow turns with the picked inlet
    e = oi.ends_from_masks(g.model, g.outlet, g.inlet)
    layout, _s, _e = oi.write_internal_case(g.model, oi.InternalCase(FlowConditions(velocity_ms=2.0, fluid="Water"),
                                                                     quality=GridQuality.COARSE), tmp_path / "c", ends=e)
    assert layout.freestream == pytest.approx((0.0, -2.0, 0.0), abs=1e-6)
    assert "value uniform (0 -2 0)" in (layout.case_dir / "0/U").read_text()


def test_only_the_impeller_rotates_and_the_mesh_stays_modest(tmp_path: Path) -> None:
    from config.settings import FlowConditions, GridQuality
    from core import internal_geometries as ig
    from core import openfoam_internal as oi

    g = ig.build("Centrifugal pump (with impeller)")
    e = oi.ends_from_masks(g.model, g.inlet, g.outlet)
    rz = oi.RotorZone(g.rotor["centre"], g.rotor["axis"], g.rotor["radius"], g.rotor["length"], g.rotor["rpm"])
    rot = oi.rotor_faces(g.model, e, rz)
    assert rot.sum() == 552                                     # the six blades, nothing of the housing
    case = oi.InternalCase(FlowConditions(velocity_ms=1.0, fluid="Water"), quality=GridQuality.MEDIUM, rotor=rz,
                           open_inlet=True)
    layout, _s, _e = oi.write_internal_case(g.model, case, tmp_path / "p", ends=e)
    d = layout.case_dir
    u = (d / "0/U").read_text()
    assert "body_rotor\n    {\n        type            MRFnoSlip" in u and u.count("MRFnoSlip") == 1  # housing: noSlip
    assert "body_walls)" in (d / "constant/MRFProperties").read_text()                  # the housing stays put
    snappy = (d / "system/snappyHexMeshDict").read_text()
    assert "level (1 2)" in snappy and "maxGlobalCells      3000000;" in snappy
    assert "flowRateInlet" in (d / "system/controlDict").read_text()
    r = oi.InternalResult(0.0292, 0, 0, 3.7, 24, 0, 0, 0, 1, (1, 1, 1), 0.0083)
    assert oi.mass_imbalance(r) > 1.0
    assert oi.mass_imbalance(oi.InternalResult(0.003911, 0, 0, 2, 2, 0, 0, 0, 1, (1, 1, 1), 0.00391)) < 0.01


def test_internal_mesh_has_no_refinement_box_and_progress_is_parsed(tmp_path: Path) -> None:
    import re

    from config.settings import FlowConditions, GridQuality
    from core import internal_geometries as ig
    from core import openfoam_bridge as ofb
    from core import openfoam_internal as oi

    g = ig.build("Venturi meter")
    e = oi.ends_from_masks(g.model, g.inlet, g.outlet)
    layout, _s, _e = oi.write_internal_case(g.model, oi.InternalCase(FlowConditions(fluid="Water"),
                                                                     quality=GridQuality.FINE), tmp_path / "v", ends=e)
    snappy = (layout.case_dir / "system/snappyHexMeshDict").read_text()
    assert re.search(r"mode inside;\s*level\s+0;", snappy) and "levels ((1E15 0));" in snappy   # not the whole part
    m = ofb._RE_SNAPPY_ITER.match("After refinement surface refinement iteration 1 : cells:773060  faces:2523048")
    assert m.group(1) == "surface refinement iteration 1" and m.group(2) == "773060"
    assert ofb._RE_SNAPPY_ITER.match("Morph iteration 4") and not ofb._RE_SNAPPY_ITER.match("Merging all points")


def test_force_coefficients_are_averaged_over_the_end_of_the_run(tmp_path: Path) -> None:
    from core import openfoam_bridge as ofb

    d = tmp_path / "postProcessing" / "forceCoeffs" / "0"
    d.mkdir(parents=True)
    rows = ["# Time Cm Cd Cl Cl(f) Cl(r)"]
    for i in range(1, 501):                       # CL swinging ±0.04 about zero, ending on a low swing
        cl = 0.04 * np.sin(i * 0.7)
        rows.append(f"{i} 0.0 {0.10 + 0.002 * np.cos(i)} {cl} 0 0")
    rows[-1] = "500 0.0 0.1017 -0.0178 0 0"
    (d / "forceCoeffs.dat").write_text("\n".join(rows) + "\n")
    c = ofb.read_force_coefficients(tmp_path)
    assert abs(c["Cl"]) < 0.01 and c["Cl_band"] > 0.03                  # the mean, not the last snapshot
    assert c["Cd"] == pytest.approx(0.10, abs=0.002) and c["Cd_band"] < 0.003


def test_external_case_uses_potential_start_and_spalding_walls(tmp_path: Path) -> None:
    from config.settings import FlowConditions, GeometryPreset, GridQuality
    from core import openfoam_bridge as ob
    from core.geometry_manager import build_preset

    m = build_preset(GeometryPreset.NACA_0012)
    m = getattr(m, "model", m)
    d = ob.write_case(m, ob.CaseSettings(conditions=FlowConditions(), quality=GridQuality.COARSE), tmp_path / "c").case_dir
    fv = (d / "system/fvSolution").read_text()
    assert "consistent      no;" in fv.split("SIMPLE")[1] and "potentialFlow" in fv and "Phi" in fv
    sch = (d / "system/fvSchemes").read_text()
    assert "div(div(phi,U))" in sch
    assert "nutUSpaldingWallFunction" in (d / "0/nut").read_text()
    env = ob.OpenFOAMEnvironment(mode=ob.ExecutionMode.WSL, executables=("foamRun", "potentialFoam", "mpirun",
                                                                          "decomposePar"))
    runner = ob.OpenFOAMRunner(env)
    names = [s.log_name for s in runner._stages(4)]
    assert names.index("decomposePar") < names.index("potentialFoam") < names.index("solver")
    assert "potentialFoam" not in [s.log_name for s in runner._stages(4, compressible=True)]


def test_steady_run_stops_once_the_forces_settle(tmp_path: Path) -> None:
    from core import openfoam_bridge as ob

    settling = [(0.1 + 0.02 * math.exp(-i / 30), 0.001 * math.exp(-i / 30)) for i in range(400)]
    first = next(n for n in range(10, 400, 10) if ob.forces_settled(settling[:n]))
    assert 150 <= first <= 300
    swinging = [(0.1, 0.04 * math.sin(i / 15)) for i in range(500)]       # an oscillating wake never stops early
    assert not any(ob.forces_settled(swinging[:n]) for n in range(10, 500, 10))
    (tmp_path / "system").mkdir()
    (tmp_path / "system/controlDict").write_text("stopAt          endTime;\nendTime 500;\n")
    assert ob._request_stop(tmp_path) and "stopAt          writeNow;" in (tmp_path / "system/controlDict").read_text()


def _rocket(n_fins: int, roll_deg: float, cr: float, ct: float, s: float, sweep: float):
    """Cone nose 0.15 m + body 0.6 m (radius 0.04 m) + trapezoidal fins at the tail, nose at -X."""
    import trimesh

    from core.geometry_manager import GeometryModel

    rot = trimesh.transformations.rotation_matrix
    r, ln, lb = 0.04, 0.15, 0.6
    nose = trimesh.creation.cone(radius=r, height=ln, sections=64)
    nose.apply_transform(rot(-math.pi / 2, [0, 1, 0]))
    nose.apply_translation([ln - nose.bounds[1][0], 0, 0])
    body = trimesh.creation.cylinder(radius=r, height=lb, sections=64)
    body.apply_transform(rot(math.pi / 2, [0, 1, 0]))
    body.apply_translation([ln + lb / 2, 0, 0])
    parts, xle = [nose, body], ln + lb - cr
    for k in range(n_fins):
        v = np.array([[xle, 0, r], [xle + cr, 0, r], [xle + sweep + ct, 0, r + s], [xle + sweep, 0, r + s]])
        fin = trimesh.Trimesh(np.r_[v + [0, -0.003, 0], v + [0, 0.003, 0]],
                              [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
                               [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]])
        fin.apply_transform(rot(math.radians(roll_deg + 360 * k / n_fins), [1, 0, 0]))
        parts.append(fin)
    m = trimesh.util.concatenate(parts)
    return GeometryModel(np.asarray(m.vertices), np.asarray(m.faces), "rocket", None, ("rocket",))


@pytest.mark.parametrize("fins, roll, cr, ct, s, sweep, barrowman_cm", [
    (4, 0, 0.10, 0.10, 0.08, 0.0, 57.4),        # hand Barrowman: nose CNa 2 at 2/3 L, fins with interference
    (4, 45, 0.10, 0.10, 0.08, 0.0, 57.4),       # roll does not matter
    (3, 0, 0.12, 0.05, 0.07, 0.06, 52.2),       # swept, tapered, odd fin count
])
def test_centre_of_pressure_matches_barrowman(fins, roll, cr, ct, s, sweep, barrowman_cm) -> None:
    from core.centre_of_pressure import centre_of_pressure

    c = centre_of_pressure(_rocket(fins, roll, cr, ct, s, sweep))
    assert c is not None and c.method == "Barrowman" and c.fins == fins
    assert 100 * c.from_nose_m == pytest.approx(barrowman_cm, abs=0.5)


def test_centre_of_pressure_of_a_cone_and_where_there_is_none() -> None:
    import trimesh

    from config.settings import GeometryPreset
    from core.centre_of_pressure import centre_of_pressure
    from core.geometry_manager import GeometryModel, build_preset

    cone = trimesh.creation.cone(radius=0.05, height=0.3, sections=64)
    cone.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, [0, 1, 0]))   # apex upstream
    c = centre_of_pressure(GeometryModel(np.asarray(cone.vertices), np.asarray(cone.faces), "cone", None, ("cone",)))
    assert c.from_nose_m / c.length_m == pytest.approx(2 / 3, abs=0.01)                    # slender-body exact
    for preset in (GeometryPreset.NACA_2412, GeometryPreset.SPHERE):        # a wing; a closed body (pure moment)
        m = build_preset(preset)
        assert centre_of_pressure(getattr(m, "model", m)) is None


def test_centre_of_pressure_from_openfoam_forces():
    """CP located from the computed normal force and pitching moment: a sweep uses the slope dCm/dCN over the
    attached points (cancelling a moment at 0° and ignoring stall), a single angle the ratio; none at 0°."""
    from core.centre_of_pressure import cfd_centre_of_pressure

    length, x_ref, x_nose, x_cp = 0.5, -0.125, -0.25, 0.08
    alphas = np.array([-4.0, -2.0, 0.0, 2.0, 4.0, 12.0])
    a = np.radians(alphas)
    cn = 0.15 * alphas
    cd = 0.4 + 0.001 * alphas ** 2
    cl = (cn - cd * np.sin(a)) / np.cos(a)                     # CN = CL cos a + CD sin a
    cm = -(x_cp - x_ref) * cn / length
    sweep = cm + 0.01                                          # a constant moment (camber) cancels in the slope
    sweep[-1] += 0.5                                           # a stalled point beyond 8° is left out
    cp = cfd_centre_of_pressure(alphas, cl, cd, sweep, length, x_ref, x_nose, length)
    assert cp.x_m == pytest.approx(x_cp, abs=1e-9) and cp.from_nose_m == pytest.approx(x_cp - x_nose, abs=1e-9)
    one = cfd_centre_of_pressure([4.0], [cl[4]], [cd[4]], [cm[4]], length, x_ref, x_nose, length,
                                 [0.01], [0.0], [0.002])
    assert one.x_m == pytest.approx(x_cp, abs=1e-9) and one.spread_m > 0.0
    assert cfd_centre_of_pressure([0.0], [0.0], [0.4], [0.0], length, x_ref, x_nose, length) is None


def test_open_external_openfoam_case(tmp_path: Path) -> None:
    """A case AeroFlow did not write (flow along +Y, any patch names) opens turned so the air runs along +X,
    with the body found from the patches and drag from its 'forces' output."""
    pv = pytest.importorskip("pyvista")
    from core.openfoam_bridge import load_external_case

    case = tmp_path / "drone"
    (case / "0").mkdir(parents=True)
    (case / "0" / "U").write_text("internalField   uniform (0 10 0);\n")
    vtk = case / "VTK"
    (vtk / "body").mkdir(parents=True)
    (vtk / "inlet").mkdir()
    grid = pv.ImageData(dimensions=(11, 21, 11), spacing=(0.1, 0.1, 0.1), origin=(-0.5, -0.5, -0.5))
    grid = grid.cast_to_structured_grid().cast_to_unstructured_grid()      # hexahedra, as foamToVTK writes
    grid.point_data["U"] = np.tile([0.0, 10.0, 0.0], (grid.n_points, 1))
    grid.point_data["p"] = np.zeros(grid.n_points)
    grid.save(vtk / "drone_10.vtk", binary=True)
    body = pv.Sphere(radius=0.1, center=(0.0, 0.5, 0.0))
    body.point_data["p"] = np.full(body.n_points, 25.0)                       # kinematic: Cp = 25 / 50 = 0.5
    body.save(vtk / "body" / "body_10.vtk", binary=True)
    inlet = pv.Plane(center=(0.0, -0.5, 0.0), direction=(0, 1, 0), i_size=1.0, j_size=1.0)
    inlet.point_data["p"] = np.zeros(inlet.n_points)
    inlet.save(vtk / "inlet" / "inlet_10.vtk", binary=True)
    forces = case / "postProcessing" / "forcesBody" / "0"
    forces.mkdir(parents=True)
    rows = [f"{i} ((0 2 0.1) (0 0.5 0)) ((0 0 0) (0 0 0))" for i in range(1, 11)]
    (forces / "forces.dat").write_text("# Time forces(pressure viscous) moments(pressure viscous)\n" + "\n".join(rows))

    model, res = load_external_case(case)
    assert res.kpis.velocity_ms == pytest.approx(10.0)
    u = np.asarray(res.field.dataset.point_data["velocity"])
    assert np.allclose(u, [10.0, 0.0, 0.0], atol=1e-4)                       # turned onto +X
    c = model.vertices.mean(axis=0)
    assert np.allclose(c, [0.5, 0.0, 0.0], atol=0.01)                         # body only (no inlet), turned too
    assert res.surface is not None and np.allclose(res.surface.cp, 0.5, atol=1e-4)
    assert res.kpis.drag_n == pytest.approx(2.5) and res.kpis.lift_n == pytest.approx(0.1)
    assert res.extra["external"]
    line = res.field.dataset.streamlines_from_source(pv.PolyData(np.array([[-0.3, 0.2, 0.0]])), vectors="velocity",
                                                     max_length=1.0)
    assert line.n_points > 2 and np.ptp(np.asarray(line.points)[:, 0]) > 0.5                 # traced along +X
    with pytest.raises(Exception):
        load_external_case(tmp_path)                                         # no VTK folder: clear error
