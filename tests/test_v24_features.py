"""Checks for the 2.4 additions: the new solvers against theory and conservation laws, the exporters, the
polar fit, templates, plugins, profiler, validation report, translations, batch mode and the tool windows."""

from __future__ import annotations

import math
import zipfile
from pathlib import Path

import numpy as np
import pytest

from core.shapes2d import naca_outline


# -- wind turbine -------------------------------------------------------------------------------------------------
def test_wind_turbine_below_betz_and_power_curve() -> None:
    from core import wind_turbine as wt

    t = wt.Turbine()
    c = wt.cp_curve(t)
    assert 0.42 < c["cp"].max() < wt.BETZ
    pc = wt.power_curve(t)
    assert pc["power"].max() == pytest.approx(t.rated_power)
    assert np.all(pc["power"][pc["wind"] < t.cut_in] == 0) and np.all(pc["power"][pc["wind"] > t.cut_out] == 0)
    e, cf = wt.annual_energy(pc["wind"], pc["power"], 7.5)
    assert 0.25 < cf < 0.5
    v = np.linspace(0, 40, 4001)
    assert np.trapezoid(wt.weibull_pdf(v, 7.5), v) == pytest.approx(1.0, abs=1e-3)


# -- rotor ----------------------------------------------------------------------------------------------------------
def test_rotor_hover_carries_the_thrust() -> None:
    from core import rotor

    r = rotor.Rotor()
    h = rotor.hover(r, 2500 * rotor.G)
    assert h.thrust == pytest.approx(2500 * rotor.G, rel=1e-3)
    assert 0.55 < h.figure_of_merit < 0.8
    ideal = h.thrust ** 1.5 / math.sqrt(2 * 1.225 * r.area)
    assert h.power > ideal                                        # never better than the actuator disc
    ff = rotor.forward_flight(r, 2500, 1, 1.2)
    assert ff.total[0] == pytest.approx(1.15 * ideal + h.profile_power, rel=0.05)
    assert 0 < ff.v_min_power < ff.v_max_range


# -- transonic --------------------------------------------------------------------------------------------------
def test_transonic_subsonic_matches_prandtl_glauert_and_has_no_wave_drag() -> None:
    from core import transonic

    r = transonic.solve("0012", 0.5, 2.0)
    assert r.cl == pytest.approx(2 * math.pi * math.radians(2) / math.sqrt(0.75), rel=0.03)
    assert r.cd_wave == 0.0 and math.isnan(r.shock_x)


def test_transonic_shock_moves_aft_and_drag_rises() -> None:
    from core import transonic

    a = transonic.solve("0012", 0.80, 0.0)
    b = transonic.solve("0012", 0.85, 0.0)
    assert abs(a.cl) < 1e-6 and abs(b.cl) < 1e-6                  # symmetric section at 0°
    assert 0.25 < a.shock_x < b.shock_x < 0.95
    assert b.cd_wave > 5 * a.cd_wave > 0


# -- noise ------------------------------------------------------------------------------------------------------
def test_noise_inverse_square_and_a_weighting() -> None:
    from core import acoustics as ac

    n1 = ac.noise(1.9, 2, 2400, 2500, 600, 100)
    n2 = ac.noise(1.9, 2, 2400, 2500, 600, 200)
    assert n1.tonal_spl[0] - n2.tonal_spl[0] == pytest.approx(20 * math.log10(2), abs=1e-9)
    assert float(ac.a_weighting(1000.0)) == pytest.approx(0.0, abs=0.1)
    assert float(ac.a_weighting(100.0)) == pytest.approx(-19.1, abs=0.3)


# -- icing ------------------------------------------------------------------------------------------------------
def test_icing_rime_conserves_mass_and_glaze_when_warm() -> None:
    from core import icing

    o = naca_outline("0012", 200)
    r = icing.accrete(o, 0.53, 67.0, 0.5, 20.0, -25.0, 10.0)
    assert r.ice_type == "rime"
    caught = 0.5e-3 * 67.0 * r.collection_efficiency * 0.12 * 0.53 * 600.0
    assert r.ice_mass_per_span == pytest.approx(caught, rel=0.03)
    warm = icing.accrete(o, 0.53, 67.0, 0.5, 20.0, -3.0, 10.0)
    assert warm.freezing_fraction < 0.6 and warm.ice_type == "glaze"
    assert 0 < r.clmax_loss <= 0.6 and r.drag_factor > 1


# -- heating ----------------------------------------------------------------------------------------------------
def test_heating_recovery_and_equilibrium() -> None:
    from core import aeroheating as ah

    assert ah.recovery_temperature(216.65, 3.0, True) == pytest.approx(216.65 * (1 + 0.71 ** (1 / 3) * 0.2 * 9))
    s = ah.skin(216.65, 2549.0, 3.2, 1.0, 0.8)
    assert 450 < s.equilibrium_k < s.recovery_k                   # SR-71 skins ran at about 500-600 K
    s0 = ah.skin(216.65, 2549.0, 3.2, 1.0, 0.001)
    assert s0.equilibrium_k == pytest.approx(s0.recovery_k, rel=0.01)   # no radiation: adiabatic wall


# -- drone, glider ----------------------------------------------------------------------------------------------
def test_drone_ideal_hover_and_battery_optimum() -> None:
    from core import drone

    d = drone.Drone(figure_of_merit=1.0, efficiency=1.0)
    w = d.mass * drone.G
    assert drone.hover_power(d) == pytest.approx(w ** 1.5 / math.sqrt(2 * 1.225 * d.disc_area))
    m, t = drone.endurance_vs_battery(drone.Drone())
    k = int(np.argmax(t))
    assert 0 < k < len(m) - 1                                     # an interior optimum


def test_glider_best_ld_matches_parabolic_polar() -> None:
    from core import glider

    g = glider.Glider()
    p = glider.polar(g, n=3000)
    assert p.best_ld == pytest.approx(0.5 * math.sqrt(math.pi * g.oswald * g.aspect_ratio / g.cd0), rel=1e-3)
    v, avg = glider.speed_to_fly(g, 2.0)
    assert v > p.v_best_ld and avg < v
    assert glider.speed_to_fly(g, 4.0)[0] > v


# -- aeroelasticity, stability ----------------------------------------------------------------------------------
def test_aeroelastic_trim_and_no_twist_on_the_elastic_axis() -> None:
    from core import aeroelastic as ae

    w = ae.Wing()
    r = ae.analyse(w, 1100.0, 60.0, load_factor=3.8)
    lift = float(np.sum(r.lift_elastic * np.diff(np.linspace(0, 0.5 * w.span, len(r.y) + 1))))
    assert lift == pytest.approx(0.5 * 3.8 * 1100 * 9.80665, rel=1e-9)
    assert r.tip_twist_deg > 0 and r.root_alpha_elastic < r.root_alpha_rigid      # wash-in, less root angle
    r0 = ae.analyse(ae.Wing(ea_offset=0.0), 1100.0, 60.0)
    assert math.isinf(r0.divergence_speed) and np.allclose(r0.twist_deg, 0)
    stiff = ae.analyse(ae.Wing(gj_root=4e6), 1100.0, 60.0)
    assert stiff.divergence_speed == pytest.approx(2 * r.divergence_speed, rel=1e-6)  # q_D ∝ GJ


def test_stability_modes_of_a_light_aircraft() -> None:
    from core import stability as st

    r = st.analyse(st.Aircraft(), 60.0)
    names = {m.name for m in r.longitudinal + r.lateral}
    assert {"Short period", "Phugoid", "Dutch roll", "Roll", "Spiral"} <= names
    sp = next(m for m in r.longitudinal if m.name == "Short period")
    assert 0.3 < sp.zeta < 1.5 and sp.level == 1
    unstable = st.analyse(st.Aircraft(static_margin=-0.1), 60.0)
    assert any(z.real > 0 for z in unstable.eig_long)              # negative static margin diverges


# -- exporters, polar fit, airfoil database -------------------------------------------------------------------
def test_exporters(tmp_path: Path) -> None:
    from core import exporters as ex
    from core.shapes2d import read_airfoil_dat

    o = naca_outline("2412", 100)
    pts, n, m = ex.o_grid(o, 40)
    p = pts.reshape(n, m, 2)
    a, b, c = p[:-1, :-1], p[:-1, 1:], p[1:, 1:]
    cross = (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
    assert np.all(cross > 0)                                        # counter-clockwise, untangled cells
    mesh, cfg = ex.write_su2_airfoil(tmp_path / "a.su2", o, 40)
    text = mesh.read_text()
    assert f"NPOIN= {n * m}" in text and "MARKER_TAG= farfield" in text and "MESH_FILENAME= a.su2" in cfg.read_text()
    name, back = read_airfoil_dat(ex.write_airfoil_dat(tmp_path / "a.dat", "NACA 2412", o))
    assert name == "NACA 2412" and len(back) >= len(o) - 1
    avl = ex.avl_text(ex.AvlPlane())
    assert avl.count("SURFACE") == 3 and "NACA\n2412" in avl


def test_polar_fit_recovers_known_values() -> None:
    from core import polar_fit

    a = np.arange(-6.0, 19.0)
    cl = np.where(a > 12, 0.105 * 14 - 0.06 * (a - 12) ** 2, 0.105 * (a + 2.0))
    f = polar_fit.fit(a, cl, 0.008 + 0.012 * (cl - 0.2) ** 2, -0.05 - 0.002 * a, aspect_ratio=8)
    assert f.lift_slope == pytest.approx(0.105, rel=1e-6) and f.alpha0 == pytest.approx(-2.0, abs=1e-6)
    assert f.cd0 == pytest.approx(0.008, rel=1e-3) and f.cl_min_drag == pytest.approx(0.2, rel=1e-3)
    assert f.alpha_stall == 12.0 and f.linear_range[1] <= 12.0


def test_airfoil_measure() -> None:
    from core import airfoil_db

    t, xt, c, xc = airfoil_db.measure(naca_outline("4412", 200))
    assert t == pytest.approx(0.12, abs=0.002) and c == pytest.approx(0.04, abs=0.0025) and xc == pytest.approx(0.4, abs=0.02)
    entries = [airfoil_db.AirfoilEntry("naca4412", "NACA 4412", 0.12, 0.3, 0.04, 0.4),
               airfoil_db.AirfoilEntry("e387", "E387", 0.09, 0.3, 0.037, 0.4)]
    assert [e.key for e in airfoil_db.search(entries, "naca", 0.1, 0.2)] == ["naca4412"]


# -- templates, plugins, profiler, validation, translations ----------------------------------------------------
def test_templates_build() -> None:
    from core import templates

    for t in templates.TEMPLATES.values():
        m = templates.geometry_model(t)
        assert (m is None) == (t.geometry is None) and (m is None or len(m.faces) > 1000)
        assert t.tools


def test_plugins_load_and_report_errors(tmp_path: Path) -> None:
    from core import plugins

    (tmp_path / "good.py").write_text("def register(api):\n    api.add_action('Hello', lambda: None)\n", encoding="utf-8")
    (tmp_path / "bad.py").write_text("def register(api):\n    raise RuntimeError('broken')\n", encoding="utf-8")

    class Win:
        def __init__(self):
            self.actions = []

        def _action(self, menu, text, fn, shortcut="", tip=""):
            self.actions.append(text)

    w = Win()
    infos = {p.name: p for p in plugins.load_all(w, None, tmp_path)}
    assert infos["good"].ok and infos["good"].actions == ["Hello"] and w.actions == ["Hello"]
    assert not infos["bad"].ok and "broken" in infos["bad"].error


def test_profiler_records() -> None:
    from core import profiler

    profiler.reset()
    with profiler.timed("unit"):
        sum(range(1000))
    assert profiler.instrument() >= 5
    from core import bem

    bem.solve(bem.Propeller(), 2000, 10.0)
    names = {s.name for s in profiler.stats()}
    assert "unit" in names and "Propeller BEM: solve" in names


def test_validation_cases_pass() -> None:
    from core import validation

    cases = validation.run_all()
    failed = [(c.name, c.computed, c.reference) for c in cases if not c.passed]
    assert len(cases) >= 20 and not failed, failed


def test_translations_keep_mnemonic_and_ellipsis() -> None:
    from ui import i18n

    assert i18n.translate("&File", "de") == "&Datei"
    assert i18n.translate("Open project…", "fr") == "Ouvrir un projet…"
    assert i18n.translate("Something new", "ro") == "Something new"
    assert i18n.translate("&Tools", "en") == "&Tools"
    for row in i18n._T.values():
        assert len(row) == 4 and all(row)


def test_remote_run_refuses_a_non_case(tmp_path: Path) -> None:
    from core import remote_run

    with pytest.raises(remote_run.RemoteError):
        remote_run.run_case(tmp_path, remote_run.RemoteHost("example.invalid"), log=lambda _t: None)
    h = remote_run.RemoteHost("host", "me", 2222, key_file="k")
    assert h.ssh_cmd("ls")[-2:] == ["me@host", "ls"] and "BatchMode=yes" in h.ssh_cmd("ls")
    assert h.scp_cmd("a", "b")[h.scp_cmd("a", "b").index("-P") + 1] == "2222"


# -- Qt: tool windows, crash report, batch help -------------------------------------------------------------
def test_tool_windows_compute() -> None:
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    from ui.extra_tools import EXTRA_TOOLS

    for key, (_label, cls, _tip) in EXTRA_TOOLS.items():
        d = cls()
        assert not d.result.text().startswith("⚠"), (key, d.result.text())
        d.close()


def test_crash_zip(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    from ui.crash_dialog import write_crash_zip

    z = write_crash_zip(tmp_path / "c.zip", "Traceback: boom")
    names = zipfile.ZipFile(z).namelist()
    assert "error.txt" in names and "system.txt" in names


def test_batch_help(capsys) -> None:
    import main

    assert main.run_batch(["--help"]) == 0
    assert "--batch" in capsys.readouterr().out
    assert main.run_batch(["does-not-exist.py"]) == 2


# -- 2.4.1 corrections ---------------------------------------------------------------------------------------------
def test_autorotation_of_a_light_helicopter() -> None:
    from core import rotor

    # Bell 206-class: 1,450 kg, 5.08 m rotor; flight manuals give a minimum autorotation sink of about 8.5-10 m/s
    f = rotor.forward_flight(rotor.Rotor(5.08, 2, 0.33, -10, 210), 1450, 1, 1.0)
    assert 7.5 < f.autorotation_sink < 10.5


def test_roll_damping_is_lifting_line() -> None:
    from core import stability as st

    ac = st.Aircraft()
    r = st.analyse(ac, 60.0)
    assert r.derivs["Cl_p"] == pytest.approx(-math.pi * ac.aspect_ratio / (4 * (ac.aspect_ratio + 4)))
    roll = next(m for m in r.lateral if m.name == "Roll")
    assert 0.05 < roll.tau < 0.15                                  # Cessna 172: roll root about −12 to −14 /s


def test_icing_trajectories() -> None:
    from core import icing

    o = naca_outline("0012", 200)
    small = icing.accrete(o, 0.53, 67.0, 0.5, 10.0, -25.0, 10.0)
    big = icing.accrete(o, 0.53, 67.0, 0.5, 40.0, -25.0, 10.0)
    assert small.collection_efficiency < big.collection_efficiency
    assert small.impingement_limit < big.impingement_limit
    assert 0 < small.beta0 <= 1.0 and 0 < big.beta0 <= 1.0


def test_transonic_wave_drag_uses_the_larger_estimate() -> None:
    from core import transonic

    r = transonic.solve("0012", 0.85, 0.0)
    assert 0.025 < r.cd_wave < 0.06


def test_quick_tool_csv_and_report() -> None:
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    from ui.extra_tools import GliderTool

    d = GliderTool()
    text = d.csv_text()
    assert text.startswith("# Sailplane") and "chart,curve,x,y" in text and text.count("\n") > 100
    sec = d.report_section()
    assert sec.rows and len(sec.images) == len(d.CHARTS) and sec.images[0][1][:4] == b"\x89PNG"


def test_profiler_rebinds_imported_names() -> None:
    from core import polar_generator, profiler
    from ui import workers

    profiler.instrument()
    assert workers.sweep_polar is polar_generator.sweep_polar
    assert getattr(workers.sweep_polar, "__aeroflow_timed__", False)
