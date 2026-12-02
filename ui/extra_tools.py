"""The 2.4 analysis tools, each a :class:`ui.quick_tool.QuickTool`: wind turbines, rotorcraft, transonic airfoils,
propeller noise, icing, aerodynamic heating, drone sizing, sailplane performance, static aeroelasticity and the
stability-derivative / flying-qualities table. :data:`EXTRA_TOOLS` lists them for the Tools menu and scripts."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from PySide6.QtWidgets import QVBoxLayout, QWidget

from config.settings import isa_atmosphere
from core.fluids import all_fluids
from ui.cfd_panel import button
from ui.quick_tool import Chart, Choice, Curve, Num, Output, QuickTool

NACA_CODES = ("0012", "0010", "0006", "0015", "2412", "4412", "2415")


def _rho(v: dict) -> float:
    return isa_atmosphere(v.get("alt", 0.0) * 1e3).density


# -- wind turbine ---------------------------------------------------------------------------------------------
class WindTurbineTool(QuickTool):
    TITLE = "Wind turbine (BEM, power curve, annual energy)"
    NOTE = ("Betz-optimum blade for the design tip-speed ratio; blade-element momentum with Prandtl tip/hub losses and "
            "Buhl's high-thrust correction; variable speed below rated wind, ideal pitch control above. The annual "
            "energy uses a Weibull wind distribution (shape 2 = Rayleigh).")
    INPUTS = (Num("d", "Rotor diameter", 1, 250, 80, 1, "m", 1), Num("b", "Blades", 1, 4, 3, 0, "", 1),
              Num("tsr", "Design tip-speed ratio", 2, 14, 7, 1, "", 0.5),
              Num("cl", "Design section CL", 0.4, 1.3, 0.9, 2, "", 0.05),
              Num("pitch", "Blade pitch", -5, 30, 0, 1, "°", 0.5),
              Num("rated", "Rated power", 0.1, 20000, 2000, 1, "kW", 50),
              Num("eta", "Drivetrain efficiency", 0.5, 1.0, 0.93, 2, "", 0.01),
              Num("vin", "Cut-in wind", 1, 8, 3.5, 1, "m/s", 0.5), Num("vout", "Cut-out wind", 10, 40, 25, 1, "m/s", 1),
              Num("tip", "Max tip speed", 30, 120, 80, 0, "m/s", 5),
              Num("mean", "Site mean wind", 2, 15, 7.5, 1, "m/s", 0.5),
              Num("k", "Weibull shape k", 1, 4, 2, 2, "", 0.1), Num("alt", "Site altitude", 0, 4, 0, 2, "km", 0.1))
    CHARTS = (Chart("Power coefficient against tip-speed ratio", "tip-speed ratio λ", "CP"),
              Chart("Power curve and wind distribution", "wind speed (m/s)", "power (kW)"),
              Chart("Blade chord and twist", "r / R", "chord (m) / twist (°)"),
              Chart("Axial induction along the blade (design point)", "r / R", "a"))

    def compute(self, v: dict) -> Output:
        from core import wind_turbine as wt

        t = wt.Turbine(v["d"], int(v["b"]), v["tsr"], v["cl"], pitch_deg=v["pitch"], rated_power=v["rated"] * 1e3,
                       efficiency=v["eta"], cut_in=v["vin"], cut_out=v["vout"], max_tip_speed=v["tip"])
        rho = _rho(v)
        cpc = wt.cp_curve(t, rho)
        pc = wt.power_curve(t, rho)
        e, cf = wt.annual_energy(pc["wind"], pc["power"], v["mean"], v["k"])
        best = float(pc["best_tsr"])
        pt = wt.solve(t, 8.0, best, rho)
        r, chord, twist = t.stations()
        k = int(np.argmax(cpc["cp"]))
        rated_wind = next((float(w) for w, p in zip(pc["wind"], pc["power"]) if p >= 0.999 * t.rated_power), math.nan)
        pdf = wt.weibull_pdf(pc["wind"], v["mean"], v["k"])
        text = (f"CP max      {cpc['cp'][k]:.3f} at λ {cpc['tsr'][k]:.1f}  (Betz {wt.BETZ:.3f})\n"
                f"Rated wind  {rated_wind:.1f} m/s\nAnnual energy {e / 1e9:.2f} GWh\nCapacity factor {cf * 100:.1f} %\n"
                f"Rotor area  {t.area:.0f} m²")
        return Output(text, [
            [Curve("CP", cpc["tsr"], cpc["cp"]), Curve("Betz limit", [1, 14], [wt.BETZ, wt.BETZ], "dash")],
            [Curve("power", pc["wind"], pc["power"] / 1e3),
             Curve("wind probability (scaled)", pc["wind"], pdf / max(pdf.max(), 1e-12) * t.rated_power / 1e3, "dot")],
            [Curve("chord (m)", r / t.radius, chord), Curve("twist (°)", r / t.radius, np.degrees(twist))],
            [Curve("a", pt.r / t.radius, pt.a), Curve("optimum 1/3", [0, 1], [1 / 3, 1 / 3], "dash")]],
            [cpc["tsr"][k], rated_wind, None, None])


# -- rotorcraft -----------------------------------------------------------------------------------------------
class RotorTool(QuickTool):
    TITLE = "Rotorcraft (hover, forward flight, autorotation)"
    NOTE = ("Hover by blade-element momentum theory with Prandtl tip loss; forward-flight power from Glauert's momentum "
            "theory, profile power (1 + 4.65 μ²) and the parasite drag area. Multicopters: each rotor carries its share "
            "of the weight (no rotor-rotor interference).")
    INPUTS = (Num("mass", "Gross mass", 0.2, 50000, 2500, 1, "kg", 50), Num("n", "Rotors", 1, 8, 1, 0, "", 1),
              Num("radius", "Rotor radius", 0.05, 20, 5, 2, "m", 0.1), Num("b", "Blades per rotor", 2, 8, 4, 0, "", 1),
              Num("chord", "Blade chord", 0.01, 2, 0.3, 3, "m", 0.01),
              Num("twist", "Linear twist", -20, 5, -8, 1, "°", 0.5),
              Num("tip", "Tip speed", 50, 260, 210, 0, "m/s", 5), Num("cd0", "Profile cd0", 0.006, 0.03, 0.011, 3, "", 0.001),
              Num("f", "Parasite drag area", 0.01, 10, 1.2, 2, "m²", 0.05),
              Num("kappa", "Induced-power factor κ", 1.0, 1.5, 1.15, 2, "", 0.01),
              Num("alt", "Altitude (ISA)", 0, 6, 0, 2, "km", 0.1))
    CHARTS = (Chart("Power required against forward speed", "speed (m/s)", "power (kW)"),
              Chart("Thrust along the blade (hover)", "r / R", "dCT / dr"),
              Chart("Inflow ratio (hover)", "r / R", "λ"),
              Chart("Section angle of attack (hover)", "r / R", "α (°)"))

    def compute(self, v: dict) -> Output:
        from core import rotor as rt

        rot = rt.Rotor(v["radius"], int(v["b"]), v["chord"], v["twist"], v["tip"], cd0=v["cd0"])
        rho = _rho(v)
        n = int(v["n"])
        h = rt.hover(rot, v["mass"] * rt.G / n, rho)
        ff = rt.forward_flight(rot, v["mass"], n, v["f"], rho, v["kappa"])
        text = (f"Hover power  {n * h.power / 1e3:9.1f} kW ({n} rotor{'s' if n > 1 else ''})\n"
                f"Figure of merit {h.figure_of_merit:.3f}\nCollective   {h.collective_deg:9.2f} °\n"
                f"CT / σ       {h.ct / rot.solidity:9.3f}" + ("  ⚠ near blade stall" if h.ct / rot.solidity > 0.12 else "")
                + f"\nDisc loading {h.disc_loading:9.0f} N/m²\nInduced vel. {h.v_induced:9.1f} m/s\n"
                f"Min power    {ff.total.min() / 1e3:9.1f} kW at {ff.v_min_power:.0f} m/s\n"
                f"Best range   {ff.v_max_range:9.0f} m/s\n"
                f"Autorotation {ff.autorotation_sink:9.1f} m/s sink (forward), {ff.vertical_autorotation_sink:.1f} vertical")
        return Output(text, [
            [Curve("total", ff.speed, ff.total / 1e3), Curve("induced", ff.speed, ff.induced / 1e3, "dash"),
             Curve("profile", ff.speed, ff.profile / 1e3, "dash"), Curve("parasite", ff.speed, ff.parasite / 1e3, "dash")],
            [Curve("", h.r, h.dct_dr)], [Curve("", h.r, h.inflow)], [Curve("", h.r, h.alpha_deg)]],
            [ff.v_min_power, None, None, None])


# -- transonic airfoil ----------------------------------------------------------------------------------------
class TransonicTool(QuickTool):
    TITLE = "Transonic airfoil (small-disturbance solver with shocks)"
    NOTE = ("Transonic small-disturbance equation, Murman-Cole type-dependent differencing (shocks captured), Kutta "
            "condition and compressible far-field vortex. Thin-airfoil theory: shocks sit a little forward and the wave "
            "drag is low against Euler solutions; no boundary layer.")
    INPUTS = (Choice("code", "NACA section", NACA_CODES), Num("mach", "Mach number", 0.3, 0.95, 0.80, 3, "", 0.01),
              Num("alpha", "Angle of attack", -4, 6, 0.0, 2, "°", 0.25))
    CHARTS = (Chart("Surface pressure (−Cp up)", "x / c", "−Cp"), Chart("Drag rise against Mach", "Mach", "CD wave"))
    COLUMNS = 1

    def add_controls(self, layout: QVBoxLayout) -> None:
        self._sweep: Optional[dict] = None
        b = button("Mach sweep (drag rise)", "ghost", "", "Solve 0.50 … 0.88 at this angle (about 10 s)")
        b.clicked.connect(self._run_sweep)
        layout.addWidget(b)

    def _run_sweep(self) -> None:
        from core import transonic as ts

        v = self.values()
        self.result.setText(self.result.text() + "\nMach sweep running…")

        def done(sweep: dict) -> None:
            sweep["code"] = v["code"]
            self._sweep = sweep
            self.recompute()

        self.run_async(lambda: ts.mach_sweep(v["code"], v["alpha"], np.linspace(0.5, 0.88, 12)), done)

    def compute(self, v: dict) -> Output:
        from core import transonic as ts

        r = ts.solve(v["code"], v["mach"], v["alpha"])
        t_c = int(v["code"][2:]) / 100.0
        mdd = ts.korn_mdd(t_c, max(r.cl, 0.0))
        text = (f"CL          {r.cl:8.4f}\nCD (wave)   {r.cd_wave:8.5f}\nCp min      {r.cp_min:8.3f}  (sonic {r.cp_star:.3f})\n"
                + (f"Shock at    x/c {r.shock_x:.2f}\n" if math.isfinite(r.shock_x) else "No shock\n")
                + f"Supersonic points {r.supersonic_points}\nKorn M_dd   {mdd:.3f}\n"
                f"Iterations  {r.iterations}" + ("" if r.residual < 1e-5 else "  ⚠ not fully converged"))
        sweep = []
        sw = getattr(self, "_sweep", None)
        if sw is not None and sw.get("code") == v["code"]:
            sweep = [Curve("CD wave", sw["mach"], sw["cd"]), Curve("", sw["mach"], sw["cd"], "scatter")]
        return Output(text, [
            [Curve("upper", r.x, -r.cp_upper), Curve("lower", r.x, -r.cp_lower),
             Curve("sonic", [0, 1], [-r.cp_star, -r.cp_star], "dash")], sweep], [None, mdd])


# -- propeller noise ------------------------------------------------------------------------------------------
class NoiseTool(QuickTool):
    TITLE = "Propeller and rotor noise"
    NOTE = ("Tonal (loading) noise by Gutin's theory from the blade-element thrust and torque; broadband vortex noise by "
            "the Schlegel-King-Mull correlation; A-weighting per IEC 61672. Free field, no ground reflection; ±5 dB.")
    INPUTS = (Num("d", "Diameter", 0.05, 20, 1.9, 2, "m", 0.05), Num("b", "Blades", 2, 8, 2, 0, "", 1),
              Num("pd", "Pitch / diameter", 0.2, 2.0, 0.7, 2, "", 0.05), Num("rpm", "Rotation speed", 100, 30000, 2400, 0, "rpm", 50),
              Num("v", "Flight speed", 0, 150, 40, 1, "m/s", 1), Num("dist", "Observer distance", 1, 5000, 100, 0, "m", 10),
              Num("angle", "Observer angle from axis", 5, 175, 90, 0, "°", 5), Num("alt", "Altitude (ISA)", 0, 10, 0, 1, "km", 0.5))
    CHARTS = (Chart("Tonal spectrum", "frequency (Hz)", "SPL (dB)"), Chart("Tonal directivity", "angle from axis (°)", "SPL (dB)"))

    def compute(self, v: dict) -> Output:
        from core import acoustics as ac
        from core import bem

        atm = isa_atmosphere(v["alt"] * 1e3)
        p = bem.Propeller(v["d"], int(v["b"]), v["pd"])
        r = bem.solve(p, v["rpm"], v["v"], atm.density)
        n = ac.noise(v["d"], int(v["b"]), v["rpm"], r.thrust, r.torque, v["dist"], v["angle"], v["v"],
                     c=atm.speed_of_sound)
        tip_m = math.hypot(math.pi * v["d"] * v["rpm"] / 60, v["v"]) / atm.speed_of_sound
        text = (f"Thrust      {r.thrust:9.1f} N\nTorque      {r.torque:9.1f} N·m\nBlade-pass  {n.freqs[0]:9.1f} Hz\n"
                f"1st tone    {n.tonal_spl[0]:9.1f} dB\nBroadband   {n.broadband_spl:9.1f} dB (peak ~{n.broadband_peak_hz:.0f} Hz)\n"
                f"Overall     {n.total_spl:9.1f} dB\nA-weighted  {n.total_dba:9.1f} dB(A)\nTip Mach    {tip_m:9.2f}"
                + ("\n⚠ tip Mach > 0.8: thickness noise (not modelled) grows fast" if tip_m > 0.8 else ""))
        return Output(text, [[Curve("harmonics", n.freqs, n.tonal_spl, "scatter"), Curve("", n.freqs, n.tonal_spl, "dot")],
                             [Curve("", n.directivity_deg, n.directivity_spl)]], [None, v["angle"]])


# -- icing ----------------------------------------------------------------------------------------------------
class IcingTool(QuickTool):
    TITLE = "Airfoil icing (accretion and penalty)"
    NOTE = ("Langmuir-Blodgett droplet collection, Messinger stagnation-point heat balance (rime / glaze), runback horns "
            "for glaze ice, and maximum-lift / drag penalties from the trends of Bragg et al. (2005). A first estimate: "
            "certification work uses LEWICE and icing tunnels.")
    INPUTS = (Choice("code", "NACA section", NACA_CODES), Num("chord", "Chord", 0.1, 10, 0.53, 2, "m", 0.05),
              Num("v", "Airspeed", 20, 200, 67, 0, "m/s", 1), Num("lwc", "Liquid water content", 0.05, 3, 0.5, 2, "g/m³", 0.05),
              Num("mvd", "Median droplet diameter", 5, 100, 20, 0, "µm", 1), Num("t", "Air temperature", -40, 0, -10, 1, "°C", 1),
              Num("time", "Time in cloud", 0.5, 60, 10, 1, "min", 1), Num("alt", "Altitude (pressure)", 0, 8, 3, 1, "km", 0.5))
    CHARTS = (Chart("Clean and iced section", "x (m)", "y (m)", equal=True), Chart("Local collection efficiency", "s / c", "β"))

    def compute(self, v: dict) -> Output:
        from core import icing
        from core.shapes2d import naca_outline

        r = icing.accrete(naca_outline(v["code"], 160), v["chord"], v["v"], v["lwc"], v["mvd"], v["t"], v["time"],
                          isa_atmosphere(v["alt"] * 1e3).pressure_pa, int(v["code"][2:]) / 100.0)
        text = (f"Ice type     {r.ice_type} (freezing fraction {r.freezing_fraction:.2f})\n"
                f"Collection E {r.collection_efficiency:.3f}, β0 {r.beta0:.3f}\nImpingement  ±{r.impingement_limit:.3f} s/c\n"
                f"Max ice      {r.max_thickness * 1000:.1f} mm  (k/c {r.k_over_c:.4f})\nIce mass     {r.ice_mass_per_span:.2f} kg per m of span\n"
                f"CLmax loss   {r.clmax_loss * 100:.0f} %\nDrag factor  ×{r.drag_factor:.1f}")
        order = np.argsort(r.s_over_c)
        return Output(text, [[Curve("clean", r.clean[:, 0], r.clean[:, 1]), Curve("iced", r.iced[:, 0], r.iced[:, 1])],
                             [Curve("", r.s_over_c[order], r.beta[order])]])


# -- aerodynamic heating --------------------------------------------------------------------------------------
class HeatingTool(QuickTool):
    TITLE = "Aerodynamic heating (skin temperature)"
    NOTE = ("Recovery temperature, Eckert's reference-temperature flat-plate heat transfer and the radiation-equilibrium "
            "skin temperature (insulated skin, long cruise: the upper limit). Nose heating by Sutton-Graves. Steady flight; "
            "for entry trajectories use Tools ▸ Atmospheric entry.")
    INPUTS = (Num("mach", "Mach number", 0.5, 8, 3.2, 2, "", 0.1), Num("alt", "Altitude (ISA)", 0, 40, 24, 1, "km", 1),
              Num("x", "Distance from leading edge", 0.01, 50, 1.0, 2, "m", 0.1), Num("len", "Surface length", 0.1, 100, 10, 1, "m", 1),
              Num("eps", "Emissivity", 0.05, 1.0, 0.8, 2, "", 0.05), Num("rn", "Nose radius", 0.005, 2, 0.1, 3, "m", 0.01),
              Choice("bl", "Boundary layer", ("turbulent", "laminar")))
    CHARTS = (Chart("Temperatures against Mach", "Mach", "temperature (°C)"),
              Chart("Equilibrium skin temperature along the surface", "x (m)", "temperature (°C)"))

    def compute(self, v: dict) -> Output:
        from core import aeroheating as ah

        atm = isa_atmosphere(v["alt"] * 1e3)
        turb = v["bl"] == "turbulent"
        s = ah.skin(atm.temperature_k, atm.pressure_pa, v["mach"], v["x"], v["eps"], turb, nose_radius=v["rn"])
        ms = np.linspace(0.5, 8.0, 20)
        tr = [ah.recovery_temperature(atm.temperature_k, m, turb) - 273.15 for m in ms]
        te = [ah.skin(atm.temperature_k, atm.pressure_pa, m, v["x"], v["eps"], turb).equilibrium_k - 273.15 for m in ms]
        xs, tx = ah.along_surface(atm.temperature_k, atm.pressure_pa, v["mach"], v["len"], v["eps"], turb)
        text = (f"Air          {atm.temperature_k - 273.15:8.1f} °C\nRecovery     {s.recovery_k - 273.15:8.1f} °C\n"
                f"Skin (equil.) {s.equilibrium_k - 273.15:7.1f} °C\nh            {s.h:8.1f} W/m²K\n"
                f"Cold-wall q  {s.q_cold_wall / 1e3:8.1f} kW/m² (wall 27 °C)\nNose q       {s.q_stagnation / 1e3:8.1f} kW/m²"
                + ("\n⚠ above ~150 °C aluminium loses strength" if s.equilibrium_k > 423 else ""))
        return Output(text, [[Curve("recovery", ms, tr), Curve("skin (radiation equilibrium)", ms, te)],
                             [Curve("", xs, tx - 273.15)]], [v["mach"], v["x"]])


# -- drone / eVTOL --------------------------------------------------------------------------------------------
class DroneTool(QuickTool):
    TITLE = "Drone / eVTOL sizing (battery, motors, endurance)"
    NOTE = ("Momentum theory with a figure of merit for hover, Glauert forward-flight power plus profile and body drag. The "
            "battery sweep shows the mass that maximises hover time; motor Kv is for the cell count given (80 % of the "
            "no-load speed in hover).")
    INPUTS = (Num("empty", "Empty mass (no battery)", 0.05, 2000, 1.2, 2, "kg", 0.1), Num("payload", "Payload", 0, 1000, 0.5, 2, "kg", 0.1),
              Num("batt", "Battery mass", 0.01, 2000, 0.8, 2, "kg", 0.05), Num("wh", "Battery specific energy", 50, 500, 180, 0, "Wh/kg", 10),
              Num("usable", "Usable fraction", 0.5, 1.0, 0.8, 2, "", 0.05), Num("rotors", "Rotors", 1, 12, 4, 0, "", 1),
              Num("dia", "Propeller diameter", 0.03, 5, 0.254, 3, "m", 0.01), Num("fm", "Figure of merit", 0.4, 0.8, 0.65, 2, "", 0.01),
              Num("eta", "Motor × ESC efficiency", 0.5, 0.98, 0.8, 2, "", 0.01), Num("cda", "Body drag area", 0.001, 5, 0.04, 3, "m²", 0.005),
              Num("cells", "Cells in series", 1, 24, 4, 0, "S", 1), Num("alt", "Altitude (ISA)", 0, 5, 0, 1, "km", 0.5))
    CHARTS = (Chart("Hover time against battery mass", "battery mass (kg)", "hover time (min)"),
              Chart("Power against forward speed", "speed (m/s)", "power (W)"))

    def compute(self, v: dict) -> Output:
        from core import drone as dr

        d = dr.Drone(v["empty"], v["payload"], v["batt"], v["wh"], v["usable"], int(v["rotors"]), v["dia"], v["fm"],
                     v["eta"], v["cda"], int(v["cells"]))
        rho = _rho(v)
        r = dr.analyse(d, rho)
        m, t = dr.endurance_vs_battery(d, rho)
        sv, sp = dr.power_curve(d, rho)
        text = (f"All-up mass  {r.mass:8.2f} kg\nHover power  {r.hover_power:8.0f} W\nHover time   {r.hover_minutes:8.1f} min\n"
                f"Disc loading {r.disc_loading:8.0f} N/m²\nHover speed  {r.hover_rpm:8.0f} rpm → motor ≈ {r.motor_kv:.0f} Kv\n"
                f"Best range   {r.range_km:8.1f} km at {r.best_range_speed:.0f} m/s\n"
                f"Best battery {r.best_endurance_battery:8.2f} kg for the longest hover\n"
                f"Thrust/weight needed ≥ 2 for control: {2 * r.mass * dr.G / d.rotors:.0f} N per motor")
        return Output(text, [[Curve("", m, t)], [Curve("", sv, sp)]], [v["batt"], r.best_range_speed])


# -- sailplane ------------------------------------------------------------------------------------------------
class GliderTool(QuickTool):
    TITLE = "Sailplane performance (polar, MacCready, thermals)"
    NOTE = ("Parabolic drag polar; MacCready speed-to-fly maximises the average cross-country speed for the expected climb; "
            "thermalling at 0.9 CLmax in a Gaussian thermal. No ballast, flaps or netto air between thermals.")
    INPUTS = (Num("mass", "Flying mass", 50, 1000, 450, 0, "kg", 10), Num("s", "Wing area", 3, 30, 10.5, 2, "m²", 0.1),
              Num("b", "Span", 5, 35, 18, 1, "m", 0.5), Num("cd0", "CD0", 0.005, 0.03, 0.0085, 4, "", 0.0005),
              Num("e", "Oswald factor", 0.6, 1.0, 0.95, 2, "", 0.01), Num("clmax", "CL max", 0.8, 2.0, 1.4, 2, "", 0.05),
              Num("mc", "MacCready setting", 0.2, 6, 2, 1, "m/s", 0.1), Num("w0", "Thermal core strength", 0.5, 8, 3.5, 1, "m/s", 0.1),
              Num("rth", "Thermal radius", 30, 300, 90, 0, "m", 5), Num("alt", "Altitude (ISA)", 0, 6, 1, 1, "km", 0.5))
    CHARTS = (Chart("Speed polar and MacCready tangent", "speed (km/h)", "vertical speed (m/s)"),
              Chart("Climb in the thermal against bank angle", "bank (°)", "climb (m/s)"))

    def compute(self, v: dict) -> Output:
        from core import glider as gl

        g = gl.Glider(v["mass"], v["s"], v["b"], v["cd0"], v["e"], v["clmax"])
        rho = _rho(v)
        p = gl.polar(g, rho)
        vstf, vavg = gl.speed_to_fly(g, v["mc"], rho)
        banks, climbs, best = gl.thermal_climb(g, v["w0"], v["rth"], rho)
        w_stf = float(gl.sink(g, vstf, rho))
        tan_v = np.array([0.0, vstf * 1.3])
        tan_w = v["mc"] - (v["mc"] + w_stf) / vstf * tan_v
        text = (f"Aspect ratio {g.aspect_ratio:7.1f}\nWing loading {g.mass * gl.G / g.wing_area:7.0f} N/m²\n"
                f"Best L/D     {p.best_ld:7.1f} at {p.v_best_ld * 3.6:.0f} km/h\nMin sink     {p.min_sink:7.2f} m/s at {p.v_min_sink * 3.6:.0f} km/h\n"
                f"Stall        {gl.stall_speed(g, rho) * 3.6:7.0f} km/h\nSpeed-to-fly {vstf * 3.6:7.0f} km/h (MacCready {v['mc']:.1f})\n"
                f"X-country    {vavg * 3.6:7.0f} km/h average\nBest bank    {best:7.0f} ° → climb {climbs.max():.2f} m/s")
        return Output(text, [[Curve("polar", p.v * 3.6, -p.w), Curve("MacCready tangent", tan_v * 3.6, tan_w, "dash")],
                             [Curve("", banks, climbs)]], [vstf * 3.6, best])


# -- static aeroelasticity ------------------------------------------------------------------------------------
class AeroelasticTool(QuickTool):
    TITLE = "Wing loads and static aeroelasticity"
    NOTE = ("Cantilever half wing with Schrenk lift distribution, torsion from the offset between the aerodynamic centre and "
            "the elastic axis, trimmed to carry n·W; divergence speed from the torsional flexibility; spar-cap mass from the "
            "bending moment (+30 % webs and ribs). Straight wings (no sweep coupling).")
    INPUTS = (Num("mass", "Aircraft mass", 50, 300000, 1100, 0, "kg", 50), Num("n", "Load factor", -3, 9, 3.8, 1, "g", 0.1),
              Num("v", "Airspeed (EAS)", 10, 300, 60, 0, "m/s", 5), Num("span", "Span", 1, 80, 11, 1, "m", 0.5),
              Num("c", "Root chord", 0.1, 15, 1.6, 2, "m", 0.05), Num("taper", "Taper ratio", 0.1, 1.0, 0.6, 2, "", 0.05),
              Num("tc", "Thickness t/c", 0.06, 0.25, 0.12, 2, "", 0.01), Num("ei", "Root bending stiffness EI", 0.1, 1e5, 2.0, 2, "MN·m²", 0.1),
              Num("gj", "Root torsional stiffness GJ", 0.05, 1e5, 1.0, 2, "MN·m²", 0.1),
              Num("e", "Elastic axis aft of a.c.", -0.2, 0.4, 0.10, 2, "× c", 0.01),
              Num("sigma", "Allowable stress", 50, 1500, 250, 0, "MPa", 10))
    CHARTS = (Chart("Lift per span", "y (m)", "N/m"), Chart("Bending moment", "y (m)", "kN·m"),
              Chart("Deflection", "y (m)", "m"), Chart("Elastic twist", "y (m)", "°"))

    def compute(self, v: dict) -> Output:
        from core import aeroelastic as ae

        w = ae.Wing(v["span"], v["c"], v["taper"], v["tc"], v["ei"] * 1e6, v["gj"] * 1e6, v["e"], v["sigma"] * 1e6)
        r = ae.analyse(w, v["mass"], v["v"], 1.225, v["n"])
        text = (f"Root angle   {r.root_alpha_elastic:7.2f} ° (rigid {r.root_alpha_rigid:.2f} °)\n"
                f"Root moment  {r.root_moment / 1e3:7.1f} kN·m\nTip deflection {r.tip_deflection:5.3f} m ({r.tip_deflection / (0.5 * w.span) * 100:.1f} % of half span)\n"
                f"Tip twist    {r.tip_twist_deg:7.2f} °\nDivergence   {r.divergence_speed:7.0f} m/s EAS"
                + ("" if r.divergence_speed > 1.25 * v["v"] else "  ⚠ within 25 % of this speed")
                + f"\nWing box     {r.box_mass:7.0f} kg (both halves)")
        return Output(text, [[Curve("elastic", r.y, r.lift_elastic), Curve("rigid", r.y, r.lift_rigid, "dash")],
                             [Curve("", r.y, r.moment / 1e3)], [Curve("", r.y, r.deflection)], [Curve("", r.y, r.twist_deg)]])


# -- stability derivatives and flying qualities ---------------------------------------------------------------
class StabilityTool(QuickTool):
    TITLE = "Stability derivatives and flying qualities"
    NOTE = ("First-pass (DATCOM-style) derivatives from the geometry; small-perturbation longitudinal and lateral equations; "
            "levels per MIL-F-8785C for Class I aircraft (1 = satisfactory, 2 = acceptable, 3 = controllable).")
    INPUTS = (Num("mass", "Mass", 100, 100000, 1100, 0, "kg", 50), Num("v", "Airspeed", 15, 300, 60, 0, "m/s", 5),
              Num("alt", "Altitude (ISA)", 0, 12, 1.5, 1, "km", 0.5), Num("s", "Wing area", 1, 500, 16.2, 1, "m²", 0.5),
              Num("b", "Span", 2, 80, 11, 1, "m", 0.5), Num("mac", "Mean chord", 0.2, 15, 1.5, 2, "m", 0.05),
              Num("sweep", "Sweep", 0, 45, 0, 0, "°", 1), Num("dihedral", "Dihedral", -5, 12, 2, 1, "°", 0.5),
              Num("sm", "Static margin", -0.1, 0.5, 0.12, 2, "× c̄", 0.01), Num("sh", "H-tail area", 0.1, 100, 2.0, 2, "m²", 0.1),
              Num("lh", "H-tail arm", 0.5, 40, 4.6, 2, "m", 0.1), Num("sv", "Fin area", 0.05, 80, 1.1, 2, "m²", 0.1),
              Num("lv", "Fin arm", 0.5, 40, 4.8, 2, "m", 0.1), Num("ixx", "Ixx", 10, 1e7, 1285, 0, "kg·m²", 50),
              Num("iyy", "Iyy", 10, 1e7, 1825, 0, "kg·m²", 50), Num("izz", "Izz", 10, 1e7, 2667, 0, "kg·m²", 50),
              Choice("cat", "Flight phase", ("B: cruise, climb, descent", "A: manoeuvring, tracking", "C: take-off, landing")))
    CHARTS = (Chart("Eigenvalues", "real part (1/s)", "imaginary part (rad/s)"),
              Chart("Response to a 5° sideslip", "time (s)", "angle (°)"))

    def compute(self, v: dict) -> Output:
        from core import stability as st

        ac = st.Aircraft(v["mass"], v["s"], v["b"], v["mac"], v["sweep"], 0.7, v["dihedral"], static_margin=v["sm"],
                         htail_area=v["sh"], htail_arm=v["lh"], vtail_area=v["sv"], vtail_arm=v["lv"], ixx=v["ixx"],
                         iyy=v["iyy"], izz=v["izz"])
        r = st.analyse(ac, v["v"], _rho(v), v["cat"][0])
        lines = ["Derivatives (per rad)"]
        lines += [f"  {k:<12}{val:9.4f}" for k, val in r.derivs.items()]
        lines.append("Modes")
        for mo in r.longitudinal + r.lateral:
            if not math.isnan(mo.zeta):
                desc = f"ωn {mo.wn:6.3f} rad/s  ζ {mo.zeta:6.3f}"
            elif not math.isnan(mo.tau):
                desc = f"τ {mo.tau:7.2f} s"
            else:
                desc = f"doubles in {mo.t_double:6.1f} s"
            lines.append(f"  {mo.name:<12} {desc}  Level {mo.level if mo.level < 4 else '>3'}")
        t, beta, phi = st.lateral_response(r)
        return Output("\n".join(lines), [
            [Curve("longitudinal", r.eig_long.real, r.eig_long.imag, "scatter"),
             Curve("lateral", r.eig_lat.real, r.eig_lat.imag, "scatter")],
            [Curve("sideslip β", t, beta), Curve("bank φ", t, phi)]])


# -- parametric aircraft builder and exports ------------------------------------------------------------------
class AircraftBuilderTool(QuickTool):
    TITLE = "Parametric aircraft builder"
    NOTE = ("Fuselage, tapered wing, tails and nacelles from a few dimensions. Load it into the wind tunnel for the Instant "
            "engine or OpenFOAM, or export it: STL (any CAD / CFD tool), AVL and XFLR5 (vortex lattice), the wing "
            "section as a Selig .dat and an SU2 O-grid around it.")
    INPUTS = (Num("length", "Fuselage length", 0.3, 80, 8, 2, "m", 0.1), Num("dia", "Fuselage diameter", 0.03, 8, 1.1, 2, "m", 0.05),
              Choice("code", "Wing section", ("2412", "4412", "0012", "2415", "4415", "0010")),
              Num("span", "Wing span", 0.3, 80, 10, 2, "m", 0.1), Num("chord", "Root chord", 0.05, 15, 1.6, 2, "m", 0.05),
              Num("taper", "Taper ratio", 0.1, 1.0, 0.6, 2, "", 0.05), Num("sweep", "LE sweep", -20, 60, 0, 1, "°", 1),
              Num("dihedral", "Dihedral", -10, 15, 4, 1, "°", 0.5), Num("wx", "Wing position (× length)", 0.05, 0.8, 0.3, 2, "", 0.01),
              Num("wz", "Wing height (−1 low … +1 high)", -1, 1, 0, 2, "", 0.1),
              Num("hs", "H-tail span", 0.1, 30, 3.4, 2, "m", 0.1), Num("hc", "H-tail chord", 0.03, 8, 0.9, 2, "m", 0.05),
              Num("vh", "Fin height", 0.05, 15, 1.5, 2, "m", 0.05), Num("vc", "Fin chord", 0.03, 8, 1.1, 2, "m", 0.05),
              Choice("tail", "Tail", ("conventional", "T-tail")), Choice("nac", "Nacelles", ("none", "2", "4")))
    CHARTS = (Chart("Top view", "x (m)", "y (m)", equal=True), Chart("Side view", "x (m)", "z (m)", equal=True))
    COLUMNS = 1

    def add_controls(self, layout: QVBoxLayout) -> None:
        for text, fn, tip in (("Load into the wind tunnel", self._load, "Replace the current geometry with this aircraft"),
                              ("Export STL…", self._export_stl, "Triangle surface for CAD and CFD programs"),
                              ("Export AVL / XFLR5 (.avl)…", self._export_avl, "Vortex-lattice model: wing, tail and fin"),
                              ("Export wing section (.dat)…", self._export_dat, "Selig airfoil file for XFOIL / XFLR5"),
                              ("Export SU2 airfoil mesh…", self._export_su2, "O-grid around the wing section + Euler config")):
            b = button(text, "ghost", "", tip)
            b.clicked.connect(fn)
            layout.addWidget(b)

    def model(self, v: Optional[dict] = None):
        from core.geometry_manager import build_parametric_aircraft

        v = v or self.values()
        return build_parametric_aircraft(v["length"], v["dia"], v["code"], v["span"], v["chord"], v["taper"], v["sweep"],
                                         v["dihedral"], v["wx"], v["wz"], v["hs"], v["hc"], v["vh"], v["vc"],
                                         v["tail"] == "T-tail", {"none": 0, "2": 2, "4": 4}[v["nac"]])

    def compute(self, v: dict) -> Output:
        m = self.model(v)
        pts = np.asarray(m.vertices)
        area = 0.5 * v["span"] * v["chord"] * (1 + v["taper"])
        text = (f"Wing area    {area:7.2f} m²\nAspect ratio {v['span'] ** 2 / area:7.2f}\n"
                f"Triangles    {len(m.faces):7d}\nSize         {np.ptp(pts[:, 0]):.2f} × {np.ptp(pts[:, 1]):.2f} × {np.ptp(pts[:, 2]):.2f} m")
        return Output(text, [[Curve("", pts[:, 0], pts[:, 1], "points")], [Curve("", pts[:, 0], pts[:, 2], "points")]])

    def _load(self) -> None:
        win = self.parent()
        if win is None or not hasattr(win, "geometry_mgr"):
            return
        win.geometry_mgr.set_model(self.model())
        win._model_changed(reset_camera=True)
        win.notify("Parametric aircraft loaded into the wind tunnel.")

    def _ask(self, title: str, filt: str, name: str) -> Optional[str]:
        from PySide6.QtWidgets import QFileDialog

        from config.settings import get_paths

        path, _ = QFileDialog.getSaveFileName(self, title, str(get_paths().exports / name), filt)
        return path or None

    def _export_stl(self) -> None:
        from core.geometry_manager import write_stl

        path = self._ask("Export STL", "STL (*.stl)", "aircraft.stl")
        if path:
            write_stl(self.model(), path)

    def avl_plane(self):
        from core.exporters import AvlPlane

        v = self.values()
        x_tail = v["length"] - 1.1 * max(v["hc"], v["vc"])
        t_tail = v["tail"] == "T-tail"
        r = 0.5 * v["dia"]
        return AvlPlane("AeroFlow parametric aircraft", 0.0, v["code"], v["span"], v["chord"], v["taper"], v["sweep"],
                        v["dihedral"], v["wx"] * v["length"], v["wz"] * 0.8 * r, v["hs"], v["hc"],
                        x_tail + (0.4 * v["vc"] if t_tail else 0.1 * v["hc"]), (0.5 * r + v["vh"]) if t_tail else 0.2 * r,
                        v["vh"], v["vc"], x_tail)

    def _export_avl(self) -> None:
        from core.exporters import write_avl

        path = self._ask("Export AVL", "AVL geometry (*.avl)", "aircraft.avl")
        if path:
            write_avl(path, self.avl_plane())

    def _export_dat(self) -> None:
        from core.exporters import write_airfoil_dat
        from core.shapes2d import naca_outline

        code = self.values()["code"]
        path = self._ask("Export airfoil", "Selig airfoil (*.dat)", f"naca{code}.dat")
        if path:
            write_airfoil_dat(path, f"NACA {code}", naca_outline(code, 100))

    def _export_su2(self) -> None:
        from core.exporters import write_su2_airfoil
        from core.shapes2d import naca_outline

        code = self.values()["code"]
        path = self._ask("Export SU2 mesh", "SU2 mesh (*.su2)", f"naca{code}.su2")
        if path:
            write_su2_airfoil(path, naca_outline(code, 100))


# -- measured-polar curve fit ---------------------------------------------------------------------------------
class PolarFitTool(QuickTool):
    TITLE = "Fit a measured polar"
    NOTE = ("Load wind-tunnel or flight-test data (CSV, TSV, XFOIL / XFLR5 polar files; columns alpha, CL, CD, Cm are "
            "recognised by their headers). The lift line is fitted over the attached-flow range only, the drag as a "
            "parabolic polar, the moment as a straight line; ± are standard errors.")
    INPUTS = (Num("ar", "Wing aspect ratio (for e; 0 = a 2-D section)", 0, 50, 0, 1, "", 0.5),)
    CHARTS = (Chart("Lift curve", "α (°)", "CL"), Chart("Drag polar", "CD", "CL"))

    def add_controls(self, layout: QVBoxLayout) -> None:
        self._data = None
        b = button("Load measured data…", "primary", "folder", "CSV / TSV / XFOIL polar file")
        b.clicked.connect(self._load)
        layout.addWidget(b)

    def _load(self, path: str = "") -> None:
        from PySide6.QtWidgets import QFileDialog

        from config.settings import get_paths
        from core import expdata

        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Measured polar", str(get_paths().root),
                                                  "Data (*.csv *.tsv *.txt *.dat *.pol);;All files (*)")
        if path:
            self._data = expdata.load(path)
            self.recompute()

    def compute(self, v: dict) -> Output:
        from core import polar_fit

        d = getattr(self, "_data", None)
        if d is None or d.cl is None:
            return Output("Load a data file with at least α and CL columns.")
        f = polar_fit.fit(d.alpha, d.cl, d.cd, d.cm, v["ar"] or None)
        lines = [f"{d.name}: {len(d.alpha)} points",
                 f"Lift slope  {f.lift_slope:.4f} ± {f.lift_slope_err:.4f} /° ({f.lift_slope * 180 / math.pi:.2f} /rad)",
                 f"Zero lift   {f.alpha0:.2f} ± {f.alpha0_err:.2f} °", f"CL max      {f.cl_max:.3f} at {f.alpha_stall:.1f} °",
                 f"Linear from {f.linear_range[0]:.1f} to {f.linear_range[1]:.1f} °"]
        if f.cd0 is not None:
            lines += [f"CD0         {f.cd0:.5f}", f"k           {f.k:.4f}", f"CL at min CD {f.cl_min_drag:.3f}"]
            if f.oswald is not None:
                lines.append(f"Span efficiency e {f.oswald:.3f}")
        if f.best_ld is not None:
            lines.append(f"Best L/D    {f.best_ld:.1f}")
        if f.cm_alpha is not None:
            lines += [f"Cm0         {f.cm0:.4f}", f"Cm slope    {f.cm_alpha:.5f} /°", f"x_ac / c    {f.x_ac:.3f}"]
        a = np.linspace(float(np.min(d.alpha)), float(np.max(d.alpha)), 60)
        lift = [Curve("measured", d.alpha, d.cl, "scatter"), Curve("fit", a, f.cl(a))]
        drag = []
        if d.cd is not None:
            drag.append(Curve("measured", d.cd, d.cl, "scatter"))
            if f.cd0 is not None:
                cls = np.linspace(float(np.min(d.cl)), float(np.max(d.cl)), 60)
                drag.append(Curve("fit", f.cd(cls), cls))
        return Output("\n".join(lines), [lift, drag])


# -- fluid library --------------------------------------------------------------------------------------------
class FluidsTool(QuickTool):
    TITLE = "Fluids (properties and your own fluids)"
    NOTE = ("The fluids every solver can use (Flow conditions ▸ Fluid). Liquids: handbook tables at 1 atm; gases: ideal "
            "gas with Sutherland viscosity. Your fluids have constant properties and are saved in the data folder.")
    INPUTS = (Choice("fluid", "Fluid", tuple(all_fluids())),
              Num("t", "Temperature", -200, 400, 15, 1, "°C", 1), Num("alt", "Altitude (ambient pressure)", 0, 15, 0, 1, "km", 0.5),
              Num("v", "Flow speed (for Re, σ)", 0, 300, 10, 1, "m/s", 1), Num("l", "Length (for Re)", 0.001, 100, 1, 3, "m", 0.1))
    CHARTS = (Chart("Density", "temperature (°C)", "kg/m³"), Chart("Dynamic viscosity", "temperature (°C)", "mPa·s"))

    def add_controls(self, layout: QVBoxLayout) -> None:
        b = button("Add your fluid…", "ghost", "", "A fluid with constant density, viscosity and speed of sound")
        b.clicked.connect(self._add)
        layout.addWidget(b)

    def _add(self) -> None:
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QLineEdit

        from core import fluids
        from ui.unit_spin import make_spin

        dlg = QDialog(self)
        dlg.setWindowTitle("Add a fluid")
        name = QLineEdit()
        rho = make_spin(0.01, 25000, 1000, 2, "kg/m³", 10)
        mu = make_spin(0.0001, 1e6, 1.0, 4, "mPa·s", 0.1)
        a = make_spin(10, 6000, 1400, 0, "m/s", 10)
        pv = make_spin(0, 1e4, 2.3, 3, "kPa", 0.1)
        form = QFormLayout(dlg)
        for label, w in (("Name", name), ("Density", rho), ("Viscosity", mu), ("Speed of sound", a),
                         ("Vapour pressure", pv)):
            form.addRow(label, w)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QDialog.DialogCode.Accepted or not name.text().strip():
            return
        mine = list(fluids.user_fluids().values())
        mine = [f for f in mine if f.name != name.text().strip()]
        mine.append(fluids.constant_fluid(name.text().strip(), rho.value(), mu.value() * 1e-3, a.value(), pv.value() * 1e3))
        fluids.save_user_fluids(mine)
        self.fluid.clear()
        self.fluid.addItems(list(fluids.all_fluids()))
        self.fluid.setCurrentText(name.text().strip())
        win = self.parent()
        combo = getattr(getattr(win, "cfd_panel", None), "fluid", None)
        if combo is not None and combo.findText(name.text().strip()) < 0:
            combo.addItem(name.text().strip())

    def compute(self, v: dict) -> Output:
        from config.settings import isa_atmosphere
        from core import fluids

        f = fluids.get(v["fluid"])
        p = isa_atmosphere(v["alt"] * 1e3).pressure_pa
        tk = v["t"] + 273.15
        if f is None:                                    # air: ideal gas at the ambient pressure
            f = fluids.Fluid("Air", fluids.GAS)
        rho, mu, a, pv = f.properties(tk, p)
        lo, hi = f.range_c if f.kind == fluids.LIQUID else (-50.0, 300.0)
        ts = np.linspace(lo, hi, 60)
        props = [f.properties(t + 273.15, p) for t in ts]
        re = rho * v["v"] * v["l"] / mu if mu > 0 else math.inf
        text = (f"{f.name} ({f.kind}){': ' + f.note if f.note else ''}\nDensity     {rho:10.4g} kg/m³\n"
                f"Viscosity   {mu * 1e3:10.4g} mPa·s\nKinematic   {mu / rho:10.4g} m²/s\nSpeed of sound {a:7.0f} m/s\n"
                f"Reynolds    {re:10.3g}\nMach        {v['v'] / a:10.4f}")
        if f.kind == fluids.LIQUID:
            sigma = (p - pv) / (0.5 * rho * v["v"] ** 2) if v["v"] > 0 else math.inf
            text += f"\nVapour pressure {pv / 1e3:.3g} kPa\nCavitation σ {sigma:.2f}"
            if not lo <= v["t"] <= hi:
                text += f"\n⚠ outside the table ({lo:g} … {hi:g} °C): values are held at the end"
        return Output(text, [[Curve("", ts, [q[0] for q in props])], [Curve("", ts, [q[1] * 1e3 for q in props])]],
                      [v["t"], v["t"]])


# -- turbocharger / centrifugal compressor ---------------------------------------------------------------------
class TurboTool(QuickTool):
    TITLE = "Turbocharger and centrifugal compressor"
    NOTE = ("Meanline model: Euler work with Wiesner slip and backsweep, efficiency falling away from the design flow, "
            "surge at the peak of each speed line, choke at the inducer throat; a radial turbine driven by the exhaust "
            "and the shaft speed at which the powers balance. For the 3-D flow inside the wheel use OpenFOAM with a "
            "rotating zone.")
    INPUTS = (Num("air", "Engine air flow", 0.005, 2.0, 0.12, 3, "kg/s", 0.01),
              Num("texh", "Exhaust temperature", 400, 1300, 1000, 0, "K", 10),
              Num("wg", "Wastegate open", 0, 90, 0, 0, "%", 5),
              Num("d2", "Compressor wheel diameter", 20, 300, 50, 1, "mm", 1),
              Num("b2", "Exit blade height / D2", 0.03, 0.2, 0.08, 3, "", 0.005),
              Num("z", "Blades", 6, 24, 12, 0, "", 1), Num("beta", "Backsweep", 0, 50, 30, 0, "°", 1),
              Num("eta", "Peak compressor efficiency", 50, 90, 78, 0, "%", 1),
              Num("at", "Turbine effective area", 0.5, 50, 6.5, 2, "cm²", 0.25),
              Num("etat", "Turbine efficiency", 40, 90, 70, 0, "%", 1),
              Num("nmax", "Speed limit", 20, 400, 250, 0, "k rpm", 5),
              Num("t01", "Intake temperature", -30, 50, 20, 0, "°C", 1))
    CHARTS = (Chart("Compressor map (operating point ●)", "mass flow (kg/s)", "pressure ratio"),
              Chart("Impeller exit velocity triangle", "tangential (m/s)", "meridional (m/s)", equal=True))

    def compute(self, v: dict) -> Output:
        from core import turbo as tb

        c = tb.Compressor(v["d2"] / 1e3, v["b2"], int(v["z"]), v["beta"], v["eta"] / 100.0)
        t = tb.Turbine(v["etat"] / 100.0, v["at"] * 1e-4)
        t01 = v["t01"] + 273.15
        r = tb.match(c, t, v["air"], v["texh"], wastegate=v["wg"] / 100.0, t01=t01, rpm_max=v["nmax"] * 1e3)
        mp = tb.compressor_map(c, v["nmax"] * 1e3, t01)
        curves = [Curve(f"{n / 1e3:.0f}k rpm", m, pr) for n, (m, pr, _e) in zip(mp.speeds_rpm, mp.lines)]
        curves += [Curve("surge", *mp.surge, "dash"), Curve("choke", *mp.choke, "dot"),
                   Curve("operating point", [v["air"]], [r.boost_ratio], "scatter")]
        tri = tb.velocity_triangle(c, v["air"], r.rpm, t01)
        vec = []
        for name, (x, y) in (("U2 (blade)", tri["U"]), ("C2 (absolute)", tri["C"])):
            vec.append(Curve(name, [0, x], [0, y]))
        vec.append(Curve("W2 (relative)", [tri["U"][0], tri["U"][0] + tri["W"][0]], [0, tri["W"][1]]))
        text = (f"Shaft speed  {r.rpm / 1e3:8.0f} k rpm\nBoost        {r.boost_kpa:8.0f} kPa (PR {r.boost_ratio:.2f})\n"
                f"Comp. η      {r.compressor_eff * 100:8.1f} %\nOutlet temp  {r.outlet_temp - 273.15:8.0f} °C\n"
                f"Power        {r.compressor_power / 1e3:8.1f} kW\nTurbine ER   {r.expansion_ratio:8.2f}\n"
                f"Surge margin {r.surge_margin * 100:8.0f} %"
                + ("\n⚠ in surge: a smaller wheel or less boost" if r.surge_margin < 0 else "")
                + ("\n⚠ choked: the compressor is too small for this air flow" if r.choked else "")
                + ("\n⚠ at the speed limit: open the wastegate or a bigger wheel" if r.rpm >= v["nmax"] * 1e3 * 0.999 else ""))
        return Output(text, [curves, vec])


# -- Instant engine calibration against OpenFOAM ---------------------------------------------------------------
class CalibrationTool(QuickTool):
    TITLE = "Engine calibration (Instant vs OpenFOAM)"
    NOTE = ("Every OpenFOAM run is paired automatically with an Instant-engine solve of the same case. The band below "
            "is how far the Instant engine typically is from OpenFOAM on your geometries; Instant results show it in "
            "the status bar. Nothing is corrected silently.")
    INPUTS = (Choice("which", "Pairs", ("All geometries", "The current geometry")),)
    CHARTS = (Chart("Lift: OpenFOAM against Instant", "CL Instant", "CL OpenFOAM"),
              Chart("Drag: OpenFOAM against Instant", "CD Instant", "CD OpenFOAM"))

    def add_controls(self, layout: QVBoxLayout) -> None:
        b = button("Forget all pairs", "ghost", "", "Start the calibration again")
        b.clicked.connect(lambda: (__import__("core.calibration", fromlist=["x"]).clear(), self.recompute()))
        layout.addWidget(b)

    def compute(self, v: dict) -> Output:
        from core import calibration as cal

        pairs = cal.load()
        geo = None
        if v["which"] == "The current geometry":
            m = getattr(getattr(self.parent(), "geometry_mgr", None), "model", None)
            geo = m.name if m is not None else None
            pairs = [p for p in pairs if p.geometry == geo]
        if not pairs:
            return Output("No pairs yet: run OpenFOAM on a geometry (Simulation ▸ Use OpenFOAM, then Run); each run "
                          "adds one.")
        b = cal.band(pairs)
        ci = [p.cl_instant for p in pairs]
        co = [p.cl_openfoam for p in pairs]
        di = [p.cd_instant for p in pairs]
        do = [p.cd_openfoam for p in pairs]
        text = f"{len(pairs)} pair(s)" + (f" for {geo}" if geo else "")
        if b is not None:
            text += (f"\nCL: median difference ±{b.cl_error:.4f}; fit CL_OF ≈ {b.cl_fit[0]:+.4f} + {b.cl_fit[1]:.3f} × CL_I"
                     f"\nCD: median difference ±{b.cd_error_rel * 100:.1f} %; fit CD_OF ≈ {b.cd_fit[0]:+.5f} + "
                     f"{b.cd_fit[1]:.3f} × CD_I")
        else:
            text += "\nThree pairs are needed for a band."
        lo1, hi1 = min(ci + co), max(ci + co)
        lo2, hi2 = min(di + do), max(di + do)
        return Output(text, [[Curve("pairs", ci, co, "scatter"), Curve("equal", [lo1, hi1], [lo1, hi1], "dash")],
                             [Curve("pairs", di, do, "scatter"), Curve("equal", [lo2, hi2], [lo2, hi2], "dash")]])


#: key -> (menu text, class, tooltip)
EXTRA_TOOLS: dict[str, tuple[str, type, str]] = {
    "windturbine": ("Wind turbine (power curve, annual energy)…", WindTurbineTool,
                    "Blade-element momentum for wind turbines: CP against tip-speed ratio, power curve, annual energy"),
    "rotor": ("Rotorcraft (hover, forward flight, autorotation)…", RotorTool,
              "Helicopter and multicopter rotors: hover power, figure of merit, forward-flight power, autorotation"),
    "transonic": ("Transonic airfoil (shocks, drag rise)…", TransonicTool,
                  "Transonic small-disturbance solver: shock position, surface pressures, wave drag against Mach"),
    "noise": ("Propeller and rotor noise…", NoiseTool, "Tonal and broadband noise in dB and dB(A) at an observer"),
    "icing": ("Airfoil icing…", IcingTool, "Ice shape on a section in a cloud, and the lift and drag penalty"),
    "heating": ("Aerodynamic heating (skin temperature)…", HeatingTool,
                "Skin temperature and heat flux at high speed: recovery, radiation equilibrium, nose heating"),
    "drone": ("Drone / eVTOL sizing…", DroneTool, "Battery, motor and propeller matching: hover time, range, Kv"),
    "glider": ("Sailplane performance…", GliderTool, "Speed polar, MacCready speed-to-fly, thermalling bank angle"),
    "aeroelastic": ("Wing loads and static aeroelasticity…", AeroelasticTool,
                    "Bending, deflection and twist under load, divergence speed and wing-box mass"),
    "stability": ("Stability derivatives and flying qualities…", StabilityTool,
                  "Derivative table, longitudinal and lateral modes and their MIL-F-8785C levels"),
    "builder": ("Parametric aircraft builder (and AVL / XFLR5 / SU2 export)…", AircraftBuilderTool,
                "Build a fuselage, wing, tails and nacelles from sliders; load into the wind tunnel or export"),
    "turbo": ("Turbocharger and centrifugal compressor…", TurboTool,
              "Compressor map with surge and choke, turbine matching, boost pressure and the velocity triangle"),
    "calibration": ("Engine calibration (Instant vs OpenFOAM)…", CalibrationTool,
                    "How far the Instant engine is from OpenFOAM on your own runs"),
    "fluids": ("Fluids (water, oils, fuels, gases, your own)…", FluidsTool,
               "Properties against temperature of every fluid the solvers can use; add your own"),
    "polarfit": ("Fit a measured polar…", PolarFitTool,
                 "Lift slope, zero-lift angle, CLmax, drag polar and aerodynamic centre from tunnel or flight data"),
}


def open_extra(window: QWidget, key: str):
    """Open (or raise) one of :data:`EXTRA_TOOLS` through the main window's tool machinery."""
    return window._show_tool(key, EXTRA_TOOLS[key][1])
