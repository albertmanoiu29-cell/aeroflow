"""Hands-on tutorials, one per workspace, lab and the main tools: each sets up a small exercise (a geometry,
conditions or a tool window with chosen inputs) and walks through it card by card with the tour overlay, so the
user does the steps on a real case and sees what to look for."""

from __future__ import annotations

from typing import Any, Callable

from ui.tour import Step, TourOverlay


def _wind_tunnel(w: Any) -> tuple[Any, list[Step]]:
    from config.settings import GeometryPreset
    from config.settings import AppMode

    def setup() -> None:
        w._set_mode(AppMode.CFD)
        w._on_preset(GeometryPreset.NACA_2412, "2412", 6.0, 1.0, 0.0)

    return w, [
        Step("Tutorial: your first wing", "We load a 6 m NACA 2412 wing, find its lift at cruise, then its stall. About "
             "five minutes. <b>→</b> for the next step, Esc to stop.", None, setup),
        Step("1 · The conditions", "Set the <b>speed to 50 m/s</b> and the <b>angle of attack to 4°</b> here. The flow "
             "re-solves as you type.", lambda: w.left_dock),
        Step("2 · Read the lift", "The results panel shows CL ≈ 0.5 and L/D. Lift = ½ ρ V² S CL: check it with the "
             "aero calculator (Ctrl+Shift+U) if you like.", lambda: w.right_dock),
        Step("3 · Look at the flow", "Blue on the upper surface is low pressure, the suction that makes most of the "
             "lift. The streamlines curl up at the tips: the tip vortices behind induced drag.", lambda: w.cfd_view),
        Step("4 · Find the stall", "Simulation ▸ run a <b>polar</b> from −4° to 16°. CL climbs linearly, then flattens "
             "and falls: the stall. Note CLmax and its angle.", lambda: w.right_dock),
        Step("5 · Compare a change", "Simulation ▸ <b>Pin result</b>, then change the span to 8 m and solve again; "
             "Simulation ▸ <b>Compare</b> shows how the higher aspect ratio cuts the induced drag. Done!"),
    ]


def _airfoil(w: Any) -> tuple[Any, list[Step]]:
    w.open_airfoil_tool()
    dlg = w._tools.get("airfoil")
    return dlg, [
        Step("Tutorial: an airfoil's polar", "The panel method solves a 2-D section in milliseconds. We compare a "
             "symmetric and a cambered section."),
        Step("1 · NACA 0012", "Type <b>0012</b> as the code. At 0° the lift is zero (symmetric section); the lift "
             "slope is close to 2π per radian, 0.11 per degree."),
        Step("2 · Add camber", "Now <b>2412</b>: the curve shifts left, zero lift moves to about −2°, and the section "
             "lifts at 0°. That is what camber buys."),
        Step("3 · Reynolds number", "Lower the Reynolds number to 200,000 (a model aircraft): drag rises and CLmax "
             "falls, because the boundary layer separates sooner."),
        Step("4 · More sections", "Tools ▸ <b>Airfoil database</b> has 1,600 measured shapes (Clark Y, Eppler, Selig…) "
             "to open here. Done!"),
    ]


def _supersonic(w: Any) -> tuple[Any, list[Step]]:
    w.open_supersonic()
    lab = w._supersonic
    return lab.window(), [
        Step("Tutorial: shock waves", "The Supersonic Lab solves the compressible Euler equations live. We watch a "
             "shock form and check its angle with theory."),
        Step("1 · Mach 2 over a wedge", "Choose the <b>wedge</b> body and set <b>Mach 2</b>. An oblique shock leans "
             "back from the nose; behind it the flow is slower, hotter and denser."),
        Step("2 · Check the angle", "For a 10° wedge at Mach 2 theory gives a 39° shock (θ-β-M relation). Measure it "
             "on screen or read it in the lab's numbers."),
        Step("3 · Slow down", "Lower Mach towards 1.3: the shock steepens; below about Mach 1.25 for 10° it detaches and "
             "stands off the nose as a bow shock."),
        Step("4 · A blunt body", "Switch to the cylinder: a curved bow shock with a subsonic pocket behind it. Done!"),
    ]


def _nozzle(w: Any) -> tuple[Any, list[Step]]:
    w.open_nozzle()
    lab = w._nozzle
    return lab.window(), [
        Step("Tutorial: a rocket nozzle", "The Nozzle Lab simulates the flow from the chamber to the exit. We see "
             "why nozzles are bell-shaped and what over-expansion looks like."),
        Step("1 · Ignite", "Start the run: the flow chokes at the throat (Mach 1) and accelerates in the bell to the "
             "exit Mach set by the area ratio."),
        Step("2 · Back pressure", "Raise the ambient pressure (lower altitude): the exit is over-expanded, shock "
             "diamonds appear in the plume, thrust drops."),
        Step("3 · Altitude", "Lower the ambient pressure: the plume balloons (under-expanded). The best thrust is when "
             "the exit pressure matches the ambient one. Done!"),
    ]


def _transonic(w: Any) -> tuple[Any, list[Step]]:
    dlg = w.open_extra("transonic")
    return dlg, [
        Step("Tutorial: the sound barrier on a wing", "The transonic solver shows how a shock appears on an airfoil "
             "below Mach 1 and why airliners cruise at Mach 0.78-0.85."),
        Step("1 · Subsonic", "Set <b>Mach 0.6</b>: the pressure is smooth, nowhere is the flow supersonic."),
        Step("2 · Critical Mach", "Raise to <b>0.75</b>: the suction peak crosses the dashed sonic line, a pocket of "
             "supersonic flow forms on the upper surface."),
        Step("3 · The shock", "At <b>0.82</b> the pocket ends in a sharp pressure jump: a shock. Press <b>Mach "
             "sweep</b>: the drag rises steeply past the drag-divergence Mach (Korn). Done!"),
    ]


def _wind_turbine(w: Any) -> tuple[Any, list[Step]]:
    dlg = w.open_extra("windturbine")
    return dlg, [
        Step("Tutorial: a wind turbine", "Blade-element momentum for a 2 MW turbine: how much of the wind's power a "
             "rotor can take."),
        Step("1 · The Betz limit", "The power coefficient peaks near 0.47, below the Betz limit of 0.593: no rotor can "
             "take more, because the air must keep moving through it."),
        Step("2 · Tip-speed ratio", "Change the design tip-speed ratio from 7 to 4: the blades get wider and the peak "
             "moves; three-bladed rotors work best near 7."),
        Step("3 · The site", "Change the site mean wind from 7.5 to 6 m/s: the annual energy falls by about 40 % "
             "(power goes with wind speed cubed). Done!"),
    ]


#: key -> (menu text, builder)
TUTORIALS: dict[str, tuple[str, Callable[[Any], tuple[Any, list[Step]]]]] = {
    "wind_tunnel": ("Your first wing (wind tunnel)", _wind_tunnel),
    "airfoil": ("An airfoil's polar (airfoil analysis)", _airfoil),
    "supersonic": ("Shock waves (Supersonic Lab)", _supersonic),
    "nozzle": ("A rocket nozzle (Nozzle Lab)", _nozzle),
    "transonic": ("The sound barrier on a wing (transonic)", _transonic),
    "wind_turbine": ("A wind turbine", _wind_turbine),
}


def start(window: Any, key: str) -> TourOverlay:
    host, steps = TUTORIALS[key][1](window)
    return TourOverlay(host, steps, interactive=True)
