"""Validation report: benchmark cases run through the program's solvers and compared with measured data, exact
solutions and textbook values, each with a tolerance and a pass / fail verdict. Written as a print-ready HTML
report (PDF through the report export) so it can go with a design review.

References: Abbott & von Doenhoff, *Theory of Wing Sections* (1959); NACA Report 1135 (compressible-flow
tables, 1953); ISO 2533 / ICAO standard atmosphere; Helmbold's lifting-surface lift slope; momentum and
Betz theory; exact relations of each model where the check is a self-consistency one.
"""

from __future__ import annotations

import datetime as _dt
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


@dataclass
class Case:
    group: str
    name: str
    source: str
    reference: float
    computed: float
    tolerance: float              # relative (fraction) unless absolute is True
    absolute: bool = False
    unit: str = ""

    @property
    def error(self) -> float:
        if self.absolute:
            return abs(self.computed - self.reference)
        return abs(self.computed - self.reference) / max(abs(self.reference), 1e-12)

    @property
    def passed(self) -> bool:
        return bool(np.isfinite(self.computed)) and self.error <= self.tolerance


def _airfoils() -> list[Case]:
    from core import panel
    from core.shapes2d import naca_outline

    out = []
    n12 = panel.prepare(naca_outline("0012", 160), 160)
    p = panel.polar(n12, np.arange(-4.0, 20.0, 1.0), 6e6)
    out.append(Case("Airfoils (panel method)", "NACA 0012 lift slope, Re 6×10⁶", "Abbott & von Doenhoff (1959)",
                    0.106, float(np.polyfit(p.alpha[4:12], p.cl[4:12], 1)[0]), 0.10, unit="/°"))   # −0 … 7°
    out.append(Case("Airfoils (panel method)", "NACA 0012 zero-lift angle", "symmetry (exact)", 0.0,
                    p.alpha_zero_lift, 0.05, True, "°"))
    if np.isfinite(p.cl_max):
        out.append(Case("Airfoils (panel method)", "NACA 0012 CLmax, Re 6×10⁶", "Abbott & von Doenhoff (1959)", 1.60,
                        p.cl_max, 0.15))
    n24 = panel.prepare(naca_outline("2412", 160), 160)
    p24 = panel.polar(n24, np.arange(-4.0, 8.0, 1.0), 6e6)
    out.append(Case("Airfoils (panel method)", "NACA 2412 zero-lift angle", "Abbott & von Doenhoff (1959)", -2.1,
                    p24.alpha_zero_lift, 0.5, True, "°"))
    return out


def _wings() -> list[Case]:
    from core import lifting_line as ll

    w = ll.Wing(span=6.0, root_chord=1.0, taper=1.0)
    r = ll.solve(w, 5.0)
    ar = w.aspect_ratio
    helmbold = 2 * math.pi * ar / (2 + math.sqrt(ar * ar + 4)) * math.radians(5.0)
    t = ll.solve(ll.Wing(span=8.0, root_chord=1.43, taper=0.4), 4.0)
    return [Case("Wings (lifting line)", "Rectangular wing AR 6, CL at 5°", "Helmbold (1942)", helmbold, r.cl, 0.05),
            Case("Wings (lifting line)", "Taper 0.4 span efficiency", "Prandtl: near-elliptic loading, e ≈ 0.99",
                 0.99, t.e, 0.02)]


def _gas() -> list[Case]:
    from config.settings import isa_atmosphere
    from core import gasdynamics as gd

    s = gd.normal_shock(2.0)
    a = isa_atmosphere(11000.0)
    return [Case("Gas dynamics", "Normal shock M 2: p2/p1", "NACA Report 1135", 4.5, s.p_ratio, 1e-3),
            Case("Gas dynamics", "Normal shock M 2: M2", "NACA Report 1135", 0.57735, s.m2, 1e-3),
            Case("Gas dynamics", "Normal shock M 2: p02/p01", "NACA Report 1135", 0.72087, s.p0_ratio, 1e-3),
            Case("Gas dynamics", "Isentropic area ratio M 2", "NACA Report 1135", 1.6875, gd.area_ratio(2.0), 1e-3),
            Case("Gas dynamics", "Prandtl-Meyer angle M 2", "NACA Report 1135", 26.380, gd.prandtl_meyer_deg(2.0), 1e-3, unit="°"),
            Case("Atmosphere", "ISA 11 km temperature", "ISO 2533", 216.65, a.temperature_k, 1e-4, unit="K"),
            Case("Atmosphere", "ISA 11 km pressure", "ISO 2533", 22632.0, a.pressure_pa, 1e-3, unit="Pa")]


def _transonic() -> list[Case]:
    from core import transonic

    r = transonic.solve("0012", 0.5, 2.0, max_iter=3000)
    pg = 2 * math.pi * math.radians(2.0) / math.sqrt(1 - 0.25)
    s = transonic.solve("0012", 0.85, 0.0)
    return [Case("Transonic (TSD)", "NACA 0012 CL, M 0.5, 2°", "Prandtl-Glauert thin-airfoil theory", pg, r.cl, 0.03),
            Case("Transonic (TSD)", "Subsonic wave drag, M 0.5", "no shocks (exact)", 0.0, r.cd_wave, 1e-6, True),
            Case("Transonic (TSD)", "Shock position NACA 0012, M 0.85, 0°", "Euler solutions (AGARD AR-211): ≈ 0.80 c "
                 "(small-disturbance theory sits ahead)", 0.80, s.shock_x, 0.10, True, "x/c")]


def _rotors() -> list[Case]:
    from core import bem, drone, rotor, wind_turbine

    p = bem.Propeller(1.9, 2, 0.7)
    r = bem.solve(p, 2400, 40.0)
    ideal = bem.ideal_efficiency(r.thrust, 40.0, 1.225, 1.9)
    t = wind_turbine.Turbine()
    cp = float(wind_turbine.cp_curve(t)["cp"].max())
    d = drone.Drone(figure_of_merit=1.0, efficiency=1.0)
    w = d.mass * drone.G
    h = rotor.hover(rotor.Rotor(cd0=0.0, d2=0.0), 20000.0)
    return [Case("Rotors", "Propeller efficiency / Froude's ideal", "momentum theory: real propellers reach 0.80–0.90",
                 0.85, r.efficiency / ideal, 0.07),
            Case("Rotors", "Wind turbine CP max (Betz-optimum blade)", "modern rotors 0.45–0.50; Betz 0.593", 0.475, cp, 0.06),
            Case("Rotors", "Ideal hover power (drone, FM 1)", "actuator disc P = W^1.5/√(2ρA)",
                 w ** 1.5 / math.sqrt(2 * 1.225 * d.disc_area), drone.hover_power(d), 1e-9, unit="W"),
            Case("Rotors", "Inviscid rotor figure of merit", "induced-power factor κ 1.05–1.2 (Leishman): FM = 1/κ ≈ 0.83–0.95",
                 0.89, h.figure_of_merit, 0.07)]


def _consistency() -> list[Case]:
    from core import aeroelastic, glider, icing
    from core.shapes2d import naca_outline

    g = glider.Glider()
    p = glider.polar(g, n=2000)
    ld = 0.5 * math.sqrt(math.pi * g.oswald * g.aspect_ratio / g.cd0)
    ic = icing.accrete(naca_outline("0012", 200), 0.53, 67.0, 0.5, 20.0, -25.0, 10.0)
    mass = 0.5e-3 * 67.0 * ic.collection_efficiency * 0.12 * 0.53 * 600.0
    w = aeroelastic.Wing()
    a = aeroelastic.analyse(w, 1100.0, 60.0, load_factor=3.8)
    lift = float(np.sum(a.lift_elastic * np.diff(np.linspace(0.0, 0.5 * w.span, len(a.y) + 1))))
    return [Case("Conservation and consistency", "Glider best L/D", "parabolic polar ½√(πeAR/CD0)", ld, p.best_ld, 2e-3),
            Case("Conservation and consistency", "Ice mass = water caught (rime)", "mass conservation", mass,
                 ic.ice_mass_per_span, 0.03, unit="kg/m"),
            Case("Conservation and consistency", "Wing lift = n·W/2", "trim condition", 0.5 * 3.8 * 1100 * 9.80665, lift,
                 1e-6, unit="N")]


GROUPS: tuple[Callable[[], list[Case]], ...] = (_airfoils, _wings, _gas, _transonic, _rotors, _consistency)


def run_all(progress: Callable[[str], None] | None = None) -> list[Case]:
    out: list[Case] = []
    for fn in GROUPS:
        if progress:
            progress(fn.__name__.strip("_"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                out.extend(fn())
            except Exception as exc:  # noqa: BLE001 - a broken group is a failed check, not a crash
                out.append(Case(fn.__name__.strip("_"), f"error: {exc}", "", 0.0, math.nan, 0.0))
    return out


def write_report(path: str | Path, cases: list[Case]) -> Path:
    from config.settings import APP_NAME, APP_VERSION
    from core import report_book as rb

    passed = sum(c.passed for c in cases)
    sections = [rb.Section("Summary", f"{passed} of {len(cases)} checks pass. Each check runs the program's own solver "
                                      "and compares it with the reference within the stated tolerance.")]
    for group in dict.fromkeys(c.group for c in cases):
        rows = []
        for c in (c for c in cases if c.group == group):
            tol = f"± {c.tolerance:g} {c.unit}".strip() if c.absolute else f"± {c.tolerance * 100:g} %"
            rows.append((f"{'✔' if c.passed else '✖'} {c.name}",
                         f"{c.computed:.5g} vs {c.reference:.5g} {c.unit} ({tol}) — {c.source}"))
        sections.append(rb.Section(group, "", rows))
    meta = rb.ReportMeta(f"{APP_NAME} validation report", f"Version {APP_VERSION}", date=_dt.date.today().isoformat(),
                         notes="Benchmarks against measured data, exact solutions and textbook values.")
    return rb.write(path, meta, sections)
