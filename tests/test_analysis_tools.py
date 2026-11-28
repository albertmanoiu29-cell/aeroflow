"""Physics checks for the analysis tools added in 2.3: polar corrections, experimental data and the rest."""

from __future__ import annotations

import math

import numpy as np
import pytest

from core import corrections as cr
from core import expdata


def _wing_polar(ar: float = 8.0):
    a = np.arange(-4.0, 16.0, 1.0)
    cl = 0.09 * (a + 2.0)
    cd = 0.008 + cl ** 2 / (math.pi * 0.85 * ar)
    return a, cl, cd, np.full_like(a, -0.05)


# -- ground effect and tunnel walls ----------------------------------------------------------------------------
def test_ground_effect_limits() -> None:
    a, cl, cd, cm = _wing_polar()
    far = cr.ground_effect(a, cl, cd, cm, 8.0, 10.0, 1000.0)
    assert np.allclose(far.cl, cl, atol=1e-5) and np.allclose(far.cd, cd, atol=1e-6)
    near = cr.ground_effect(a, cl, cd, cm, 8.0, 10.0, 0.5)
    assert cr.ground_factor(0.5, 10.0) == pytest.approx(0.64 / 1.64)
    assert near.cl[-1] > cl[-1]                                   # more lift slope near the ground
    k = 12                                                         # same CL: less induced drag
    assert np.interp(cl[k], near.cl, near.cd) < cd[k]


def test_drag_fit_recovers_oswald() -> None:
    a, cl, cd, _ = _wing_polar(8.0)
    fit = cr.fit_drag(cl, cd, 8.0)
    assert fit.e == pytest.approx(0.85, rel=1e-3) and fit.cd0 == pytest.approx(0.008, abs=1e-5)


def test_tunnel_corrections_signs() -> None:
    a, cl, cd, cm = _wing_polar()
    t = cr.Tunnel(width=2.1, height=1.5, model_volume=0.01, ref_area=0.3, span=1.2)
    c = cr.tunnel_correct(a, cl, cd, cm, t)
    pos = cl > 0.2
    assert np.all(c.alpha[pos] > a[pos])                          # closed walls: add upwash back to α
    assert np.all(c.cd[pos] > cd[pos] * 0.97)                     # induced-drag correction is positive
    assert np.all(c.cl[pos] < cl[pos])                            # blockage raises the measured q
    open_ = cr.tunnel_correct(a, cl, cd, cm, cr.Tunnel(2.1, 1.5, True, 0.01, 0.3, 1.2))
    assert np.all(open_.alpha[pos] < a[pos])                      # open jet: the opposite sign


# -- experimental data -------------------------------------------------------------------------------------------
def test_parse_csv_with_errors_and_units() -> None:
    txt = "# run 4, Re = 2.0e6\nAlpha [deg];CL;CL_err;CD;Cm\n-2;-0,01;0,01;0,008;-0,05\n0;0,2;0,01;0,0079;-0,05\n"
    d = expdata.parse(txt, "r4")
    assert d.alpha.tolist() == [-2.0, 0.0] and d.cl.tolist() == [-0.01, 0.2]
    assert d.err("cl").tolist() == [0.01, 0.01] and d.reynolds == 2.0e6
    assert expdata.ExperimentalPolar.from_dict(d.to_dict()).cd.tolist() == d.cd.tolist()


def test_parse_headerless_and_xfoil() -> None:
    d = expdata.parse("4 0.6 0.01\n0 0.2 0.008\n", "plain")
    assert d.alpha.tolist() == [0.0, 4.0] and d.has("cd") and not d.has("cm")
    xf = ("XFOIL Version 6.99\n Mach = 0.000 Re = 1.000 e 6\n   alpha    CL        CD       CDp       CM\n"
          "  ------ -------- --------- --------- --------\n   0.000   0.2400   0.00580   0.00100  -0.0520\n"
          "   2.000   0.4600   0.00610   0.00110  -0.0530\n")
    x = expdata.parse(xf, "x")
    assert x.reynolds == pytest.approx(1e6) and x.cm.tolist() == [-0.052, -0.053]
    with pytest.raises(expdata.DataError):
        expdata.parse("name,value\nfoo,bar\n")


def test_compare_rms() -> None:
    d = expdata.parse("alpha,CL\n0,0.2\n4,0.6\n", "d")
    rms = expdata.compare(d, np.array([-4.0, 8.0]), {"cl": np.array([-0.2, 1.0])})
    assert rms["cl"] == pytest.approx(0.0, abs=1e-12)


# -- unsteady aerodynamics ---------------------------------------------------------------------------------------
from core import unsteady as us  # noqa: E402


def test_theodorsen_values() -> None:
    assert us.theodorsen(0.0) == 1.0
    c = us.theodorsen(0.1)
    assert c.real == pytest.approx(0.8319, abs=1e-3) and c.imag == pytest.approx(-0.1723, abs=1e-3)
    assert abs(us.theodorsen(50.0) - 0.5) < 0.01


def test_flutter_hodges_pierce_example() -> None:
    r = us.flutter(us.TypicalSection(mu=20, a=-0.2, x_alpha=0.1, r2=0.24, sigma=0.4))
    assert r.flutter_speed == pytest.approx(2.17, abs=0.04)        # Hodges & Pierce: about 2.17
    assert r.divergence_speed == pytest.approx(math.sqrt(20 * 0.24 / 0.6))
    # mass balance (CG on the elastic axis) and structural damping both raise the flutter speed
    assert us.flutter(us.TypicalSection(x_alpha=0.0)).flutter_speed > r.flutter_speed or \
        not math.isfinite(us.flutter(us.TypicalSection(x_alpha=0.0)).flutter_speed)
    assert us.flutter(us.TypicalSection(zeta=0.02)).flutter_speed > r.flutter_speed


def test_dynamic_stall_and_attached_limit() -> None:
    sec = us.Section()
    deep = us.oscillate(sec, us.Oscillation(10.0, 8.0, 0.0, 0.1))
    assert deep.cl_max_dynamic > deep.cl_max_static * 1.05          # lift overshoot
    small = us.oscillate(sec, us.Oscillation(2.0, 2.0, 0.0, 0.1))
    assert np.max(np.abs(small.cl_ds - small.cl_theo)[small.last]) < 0.01
    assert small.damping > 0.0                                       # attached pitching is damped


def test_indicial_and_gust() -> None:
    assert us.wagner(np.array([0.0]))[0] == pytest.approx(0.5) and us.kussner(np.array([0.0]))[0] == 0.0
    sharp = us.gust(50.0, 1.0, 5.0, 10.0, "sharp", extra_chords=80.0)
    assert sharp.cl[-1] == pytest.approx(2 * math.pi * 0.1, rel=0.01)
    g = us.gust(50.0, 1.0, 5.0, 2.0)
    assert g.peak < g.peak_qs                                        # a short gust is softened by the lag
    dn, kg, _ = us.pratt_load_factor(100.0, 15.0, 3000.0, 1.5, 5.0)
    assert 0.0 < kg < 0.88 and dn == pytest.approx(1.225 * 100 * 5 * kg * 15 / 6000)


# -- control surfaces --------------------------------------------------------------------------------------------
from core import control_surface as csf  # noqa: E402


def test_flap_effectiveness_matches_thin_airfoil_theory() -> None:
    from core import panel as pm
    from core.shapes2d import naca_outline

    nodes = pm.prepare(naca_outline("0012", 200), 180)
    for ratio in (0.2, 0.3):
        d = csf.section_derivatives(nodes, ratio, hinge_factor=1.0)
        assert d.tau == pytest.approx(csf.thin_airfoil_tau(ratio), abs=0.02)
        assert d.ch_alpha < 0 and d.ch_delta < 0 and abs(d.ch0) < 1e-3          # restoring, symmetric section
    plain = csf.section_derivatives(nodes, 0.3, 0.0)
    balanced = csf.section_derivatives(nodes, 0.3, 0.25)
    assert abs(balanced.ch_delta) < 0.6 * abs(plain.ch_delta)                 # set-back hinge: lighter controls
    assert balanced.tau == pytest.approx(plain.tau)


def test_aircraft_control_power() -> None:
    w = csf.Planform(10.0, 1.6, 0.5)
    r = csf.aileron_power(w, 0.6, 0.95, 0.5)
    assert r.cl_p < 0 < r.cl_delta_a and 0.003 < r.pb_2v_per_deg < 0.01
    assert r.roll_rate(10, 120, 10) == pytest.approx(2 * r.roll_rate(10, 60, 10))
    assert csf.elevator_power(0.6, 4.5, 0.5) < 0 and csf.rudder_power(0.04, 1.5, 0.5) < 0
    v1 = csf.min_control_speed(4000, 2.0, 1.225, 16, 10, -0.0015, 25)
    assert csf.min_control_speed(16000, 2.0, 1.225, 16, 10, -0.0015, 25) == pytest.approx(2 * v1)


# -- propeller-wing interaction ----------------------------------------------------------------------------------
from core import slipstream as slp  # noqa: E402


def test_wing_solver_matches_lifting_line() -> None:
    w = slp.WingSpec(span=10.0, root_chord=1.0, taper=1.0, alpha=5.0, washout=0.0, alpha0=0.0)
    r = slp.solve_wing(w, 50.0, 1.225)
    helmbold = 2 * math.pi * 10 / (2 + math.sqrt(104)) * math.radians(5)
    assert r.CL == pytest.approx(helmbold, rel=0.07)
    assert 0.94 < r.CL ** 2 / (math.pi * 10 * r.CDi) < 1.0           # rectangular wing: e just under 1


def test_slipstream_momentum_and_effects() -> None:
    p = slp.Propeller()
    s = slp.slipstream(p, 55.0, 1.225)
    t = 1.225 * p.area * (55.0 + 0.5 * s.v_far) * s.v_far                # momentum theory: T = ṁ v
    assert t == pytest.approx(p.thrust, rel=1e-9)
    assert s.v_far / 2 < s.v_wing < s.v_far and s.radius_wing < p.radius
    w = slp.WingSpec()
    up = slp.interaction(w, 55.0, 1.225, [slp.Propeller(y=5.5, inboard_up=True)])
    down = slp.interaction(w, 55.0, 1.225, [slp.Propeller(y=5.5, inboard_up=False)])
    assert up.powered.CL > up.clean.CL
    k = lambda it: it.powered.CDi / it.powered.CL ** 2  # noqa: E731
    assert k(up) < k(down)                                              # wingtip props: inboard-up is better
    none = slp.interaction(w, 55.0, 1.225, [slp.Propeller(thrust=0.0, power=0.0)])
    assert none.powered.CL == pytest.approx(none.clean.CL)


# -- atmospheric entry -------------------------------------------------------------------------------------------
from core import entry as ent  # noqa: E402


def test_ballistic_entry_matches_allen_eggers() -> None:
    # Allen & Eggers' assumptions: exponential atmosphere, flat planet and no gravity (it adds ~7 % here)
    planet = ent.Planet("Exponential", 6371e5, 1e-4, 1.7415e-4, 1.225, 7200.0)
    body = ent.Body("ball", 1.0, 1000.0, 1.0, 0.0, 0.5)
    tr = ent.simulate(planet, body, ent.EntryState(7500.0, -45.0, 150e3, 0.0, 0.0, 50.0))
    assert float(tr.g_load.max()) == pytest.approx(ent.allen_eggers_peak_g(planet, 7500.0, -45.0), rel=0.01)


def test_entry_heating_and_shield() -> None:
    earth = ent.PLANETS["Earth"]
    assert float(earth.density(0.0)) == pytest.approx(1.225) and float(earth.density(50e3)) == pytest.approx(1.027e-3)
    cap = ent.BODIES["Blunt capsule"]
    leo = ent.simulate(earth, cap, ent.EntryState(7800.0, -1.5))
    lunar = ent.simulate(earth, cap, ent.EntryState(11000.0, -6.5, 122e3, 45.0))
    assert leo.outcome.startswith("slowed") and lunar.outcome.startswith("slowed")
    assert float(leo.q_rad.max()) == 0.0 and float(lunar.q_rad.max()) > 0.0       # radiation only above 9 km/s
    assert lunar.heat_load > 2 * leo.heat_load and 2 < float(leo.g_load.max()) < 4
    s_leo = ent.size_shield(leo, ent.ABLATORS["PICA"])
    s_lun = ent.size_shield(lunar, ent.ABLATORS["PICA"])
    assert 0 < s_leo.recession < s_lun.recession and s_leo.total > s_leo.insulation
    skip = ent.simulate(earth, cap, ent.EntryState(11000.0, -5.0))
    assert skip.outcome.startswith("skipped")


# -- engine cycles and hybrids -----------------------------------------------------------------------------------
from core import engine_cycles as cyc  # noqa: E402
from core import hybrid as hyb  # noqa: E402


def test_cycles_against_real_engines() -> None:
    merlin = cyc.analyse("Gas generator", cyc.CycleInputs("LOX / RP-1 (kerosene)", 2.36, 9.7e6, 290.0, 330.0))
    assert 0.025 < merlin.extra["gg_fraction"] < 0.06 and 5.0 < merlin.isp_loss < 20.0
    rs25 = cyc.analyse("Staged combustion (fuel-rich)",
                       cyc.CycleInputs("LOX / LH2 (hydrogen)", 6.0, 20.6e6, 514.0, 452.0, turbine_temperature=1000.0))
    assert rs25.feasible and rs25.isp_loss == 0.0
    assert rs25.pump_discharge["fuel"] == pytest.approx(42e6, rel=0.15)       # HPFTP discharge ≈ 42 MPa
    assert rs25.pump_power["ox"] == pytest.approx(21.4e6, rel=0.15)           # HPOTP ≈ 21 MW
    rl10 = cyc.analyse("Expander (closed)", cyc.CycleInputs("LOX / LH2 (hydrogen)", 5.5, 4.4e6, 16.8, 444.0,
                                                             heat_load=7e6))
    assert rl10.feasible and 150.0 < rl10.turbine_inlet < 260.0
    hot = cyc.analyse("Expander (closed)", cyc.CycleInputs("LOX / LH2 (hydrogen)", 5.5, 20e6, 16.8, 444.0,
                                                            heat_load=7e6))
    assert not hot.feasible and hot.extra["pc_max"] < 20e6                    # expanders cannot reach 20 MPa
    assert not cyc.analyse("Expander (closed)", cyc.CycleInputs()).feasible   # kerosene cokes


def test_turbine_and_pump_laws() -> None:
    assert cyc.turbine_work(1000.0, 1000.0, 1.4, 1.0, 1.0) == 0.0
    assert cyc.turbine_work(1000.0, 1000.0, 1.4, 2.0 ** 3.5, 1.0) == pytest.approx(500e3)   # T_out = T_in / 2
    assert cyc.pump_power(100.0, 10e6, 1000.0, 1.0) == pytest.approx(1e6)


def test_hybrid_burn() -> None:
    assert hyb.thrust_coefficient(1.2, 1.0001, 1e6, 0.0) == pytest.approx(1.24, abs=0.01)
    half = hyb.burn(hyb.HybridMotor("Paraffin / N2O"))                     # n = 0.5: O/F does not shift
    assert half.of[-1] == pytest.approx(half.of[0], rel=1e-6)
    lox = hyb.burn(hyb.HybridMotor("HTPB / LOX"))                          # n = 0.68: drifts lean
    assert lox.of[-1] > lox.of[0] * 1.05
    assert half.total_impulse == pytest.approx(float(np.sum(0.5 * (half.thrust[1:] + half.thrust[:-1]) *
                                                            np.diff(half.t))), rel=0.02)
    m = hyb.HybridMotor("Paraffin / N2O")
    m2 = hyb.HybridMotor("Paraffin / N2O", length=hyb.port_length_for_of(m, 6.0))
    assert hyb.burn(m2).of[0] == pytest.approx(6.0, rel=1e-6)


# -- shape optimisation ------------------------------------------------------------------------------------------
from core import shape_opt as sopt  # noqa: E402


def test_shape_families() -> None:
    from core.shapes2d import naca_outline

    ref = naca_outline("2412", 120)
    mine = sopt.naca4(0.02, 0.4, 0.12, 120)
    assert sopt.thickness_of(mine) == pytest.approx(sopt.thickness_of(ref), abs=1e-4)
    assert mine[:, 1].max() == pytest.approx(ref[:, 1].max(), abs=1e-4)
    au, al = sopt.fit_cst(mine)
    assert sopt.thickness_of(sopt.cst(au, al)) == pytest.approx(0.12, abs=0.002)


def test_airfoil_optimisation_improves_and_respects_thickness() -> None:
    g = sopt.Goal(cl_design=0.6, t_min=0.12)
    r = sopt.optimise_airfoil(sopt.naca4(0.02, 0.4, 0.12), g, "NACA", (0.02, 0.4, 0.12), max_evals=30)
    assert r.best.value >= r.start.value and r.best.thickness >= 0.12 - 1e-3
    assert len(r.history) == 30 and r.history == sorted(r.history)          # best-so-far never gets worse
    stop = sopt.optimise_airfoil(sopt.naca4(0.02, 0.4, 0.12), g, "NACA", (0.02, 0.4, 0.12), max_evals=30,
                                 cancel=lambda: True)
    assert stop.cancelled


def test_wing_optimisation() -> None:
    w = sopt.optimise_wing(sopt.WingGoal(), 0.8, 0.0)
    assert w.cd <= w.start[2] + 1e-9 and w.stall_station <= 0.6 + 1e-6 and w.e > 0.95


# -- inverse design ----------------------------------------------------------------------------------------------
from core import inverse_design as invd  # noqa: E402


def test_inverse_design_recovers_a_known_airfoil() -> None:
    target = sopt.naca4(0.02, 0.4, 0.12)
    tu, tl, cl, _ = invd.surface_cp(target, 2.0)
    r = invd.design(tu, tl, 2.0, sopt.naca4(0.0, 0.4, 0.12))          # start from the symmetric 0012
    assert r.rms < 0.02 and r.cl == pytest.approx(cl, abs=0.01)
    assert r.thickness == pytest.approx(0.12, abs=0.005)


def test_rooftop_keeps_the_lift() -> None:
    tu, _, _, _ = invd.surface_cp(sopt.naca4(0.02, 0.4, 0.12), 2.0)
    xs = invd.X_FIT
    roof = invd.rooftop(xs, tu, 0.5)
    assert invd._area(-roof, xs) == pytest.approx(invd._area(-tu, xs), rel=1e-6)
    flat = (xs > 0.15) & (xs < 0.48)
    assert np.ptp(roof[flat]) < 1e-9                                   # flat suction up to the rooftop's end
    peak, _, _, _ = invd.surface_cp(sopt.naca4(0.02, 0.4, 0.12), 6.0)    # a real leading-edge suction peak
    soft = invd.soften_peak(xs, peak)
    assert np.all(soft >= peak - 1e-12) and soft.min() > peak.min() + 0.1  # less suction, never more
    assert np.allclose(soft[xs > 0.25], peak[xs > 0.25])


# -- weight and balance ------------------------------------------------------------------------------------------
from core import weight_balance as wbal  # noqa: E402


def test_weight_and_balance() -> None:
    ac = wbal.Aircraft([wbal.Item("empty", 600.0, 2.0, "Empty aircraft"), wbal.Item("pilot", 100.0, 1.0, "Crew"),
                        wbal.Item("fuel", 100.0, 3.0, "Fuel")], lemac=1.5, mac=1.0, mtow=750.0,
                       envelope=[(20.0, 500.0), (20.0, 750.0), (60.0, 750.0), (60.0, 500.0)])
    full = wbal.load(ac, "full", None, 1.0)
    assert full.mass == 800.0 and full.x_cg == pytest.approx((1200 + 100 + 300) / 800)
    assert full.cg_mac == pytest.approx((2.0 - 1.5) * 100) and not full.inside          # over the MTOW
    half = wbal.load(ac, "half", None, 0.5)
    assert half.mass == 750.0 and half.inside
    assert wbal.max_fuel_for_mtow(ac) == pytest.approx(0.5)
    assert wbal.inside(ac.envelope, 20.0, 600.0) and not wbal.inside(ac.envelope, 61.0, 600.0)
    x, m = wbal.fuel_line(ac)
    assert m[0] == 800.0 and m[-1] == 700.0
    assert wbal.Aircraft.from_dict(ac.to_dict()) == ac
    sample = {c.name: c for c in wbal.standard_cases(wbal.light_aircraft())}
    assert sample["Empty aircraft"].inside and not sample["Everything aboard, full fuel"].inside


# -- trajectory optimisation and landing -------------------------------------------------------------------------
from core import landing as land  # noqa: E402


def test_landing_burn_matches_closed_form() -> None:
    # no drag and an (almost) constant mass: h_ign = (v0² + 2 g h0) / (2 T / m)
    ld = land.Lander(dry_mass=25000.0, propellant=1000.0, isp=1e7, cd=0.0)
    r = land.suicide_burn(ld, 8000.0, 200.0)
    t, m, g = ld.thrust * ld.throttle, 26000.0, 9.80665
    assert r.ignition_altitude == pytest.approx((200.0 ** 2 + 2 * g * 8000.0) / (2 * t / m), abs=0.5)
    assert abs(r.touchdown_speed) < 0.05
    real = land.suicide_burn(land.Lander(), 5000.0)
    assert abs(real.touchdown_speed) < 0.05 and 0 < real.propellant_used < 15000.0 and not real.can_hover


def test_ascent_optimisation_cuts_losses() -> None:
    from core import engine_db
    from core import mission as ms

    eng = next(e for e in engine_db.builtin() if e.name.startswith("Sea-level booster"))
    vac = next(e for e in engine_db.builtin() if e.name.startswith("Vacuum upper stage"))
    stages = [ms.StageSpec(eng, 9, 400000.0, 25000.0), ms.StageSpec(vac, 1, 100000.0, 4500.0)]
    r = ms.optimise_ascent(stages, 10e3, 3.7, (89.0, 120.0), max_evals=12)
    assert r.score >= r.start[2] and len(r.history) == 12 and r.history == sorted(r.history)
    assert set(r.losses) == {"gravity", "drag", "steering"} and all(v >= 0 for v in r.losses.values())
