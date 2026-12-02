"""The scripting API: ``af`` in the scripting console (and in scripts run from it).

Everything a script needs to drive the program::

    af.preset("NACA 2412 Cambered Wing", span=8)      # or af.load("wing.stl")
    af.set(alpha=4, speed=60, altitude=1000)
    r = af.solve()                                      # dict: CL, CD, CM, L/D, lift, drag, Re, Mach …
    p = af.polar(-4, 16, 2)                             # PolarData (alpha_deg, cl, cd, cm, …)
    for a in range(0, 12, 2):
        af.set(alpha=a); print(a, af.solve()["CL"])
    af.export_csv("polar.csv"); af.screenshot("view.png")
    af.tool("wing")                                     # open a tool window and get it back

The physics modules are there too (``panel``, ``lifting_line``, ``entry``, ``unsteady``, ``corrections``,
``control_surface``, ``slipstream``, ``engine_cycles``, ``hybrid``, ``shape_opt``, ``weight_balance`` …) with
``np`` for NumPy. Waiting calls (solve, polar) keep the window responsive.
"""

from __future__ import annotations

import importlib
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

MODULES = ("panel", "lifting_line", "boundary_layer", "entry", "unsteady", "corrections", "control_surface",
           "slipstream", "engine_cycles", "hybrid", "shape_opt", "inverse_design", "weight_balance", "landing",
           "mission", "trajectory", "nozzle", "gasdynamics", "bem", "doe", "expdata", "materials", "wind_turbine",
           "rotor", "transonic", "acoustics", "icing", "aeroheating", "drone", "glider", "aeroelastic", "stability",
           "exporters", "airfoil_db", "validation", "fluids", "pipes", "turbo", "ducts", "calibration", "openfoam_internal", "internal_geometries")

TOOLS = {"airfoil": "open_airfoil_tool", "aircraft": "open_aircraft_tool", "mission": "open_mission_tool",
         "wing": "open_wing_tool", "calc": "open_aero_calc", "propeller": "open_propeller_tool",
         "unsteady": "open_unsteady", "controls": "open_control_surfaces", "slipstream": "open_slipstream",
         "entry": "open_entry", "shapeopt": "open_shape_opt", "inverse": "open_inverse", "wb": "open_weight_balance",
         "corrections": "open_corrections", "share": "open_share", "pipes": "open_pipes"}


class ScriptError(RuntimeError):
    pass


class AeroFlowAPI:
    """Thin, documented wrapper around the main window for scripts."""

    def __init__(self, window: Any) -> None:
        self._w = window

    # -- helpers ----------------------------------------------------------------------------------------------
    _stop = False

    def _pump(self, seconds: float = 0.0) -> None:
        from PySide6.QtWidgets import QApplication

        t0 = time.perf_counter()
        while True:
            QApplication.processEvents()
            if self._stop:
                self._stop = False
                raise ScriptError("stopped by the Stop button")
            if time.perf_counter() - t0 >= seconds:
                break

    def _wait(self, busy, timeout: float) -> None:
        t0 = time.perf_counter()
        while busy():
            if time.perf_counter() - t0 > timeout:
                raise ScriptError(f"Timed out after {timeout:.0f} s")
            self._pump(0.02)

    def help(self) -> str:
        """What ``af`` can do."""
        names = [n for n in dir(self) if not n.startswith("_")]
        lines = []
        for n in names:
            doc = (getattr(self, n).__doc__ or "").strip().splitlines()
            lines.append(f"af.{n}: {doc[0] if doc else ''}")
        return "\n".join(lines)

    # -- geometry ---------------------------------------------------------------------------------------------
    def presets(self) -> list[str]:
        """Names of the built-in geometries."""
        from config.settings import GeometryPreset

        return [p.value for p in GeometryPreset]

    def preset(self, name: str = "NACA 2412 Cambered Wing", span: float = 6.0, chord: float = 1.0,
               code: str = "2412", tail: float = 0.0) -> None:
        """Load a built-in geometry (see af.presets())."""
        from config.settings import GeometryPreset

        p = next((g for g in GeometryPreset if g.value.lower() == name.lower() or g.name.lower() == name.lower()),
                 None)
        if p is None:
            raise ScriptError(f"No preset called {name!r}; choose from {self.presets()}")
        self._w._on_preset(p, code, span, chord, tail)
        self._pump(0.2)

    def load(self, path: str) -> None:
        """Import a mesh file (STL, OBJ, PLY, STEP …)."""
        self._w.load_file(str(Path(path)))
        self._wait(lambda: not self._w.geometry_mgr.has_model, 120.0)
        self._pump(0.2)

    # -- conditions and solving -------------------------------------------------------------------------------
    def conditions(self) -> dict:
        """The current flow conditions."""
        c = self._w.cfd_panel.conditions()
        return {"alpha": c.alpha_deg, "beta": c.beta_deg, "speed": c.velocity_ms, "altitude": c.altitude_m}

    def set(self, alpha: Optional[float] = None, speed: Optional[float] = None, beta: Optional[float] = None,
            altitude: Optional[float] = None) -> dict:
        """Change the flow conditions (degrees, m/s, metres); returns them."""
        c = self._w.cfd_panel.conditions()
        kw = {}
        for key, val in (("alpha_deg", alpha), ("velocity_ms", speed), ("beta_deg", beta), ("altitude_m", altitude)):
            if val is not None:
                kw[key] = float(val)
        self._w.cfd_panel.set_conditions(replace(c, **kw), commit=False)
        self._pump(0.05)
        return self.conditions()

    def solve(self, timeout: float = 600.0) -> dict:
        """Run the solver on the current geometry and conditions; returns the coefficients."""
        w = self._w
        if not w.geometry_mgr.has_model:
            raise ScriptError("Load a geometry first (af.preset(...) or af.load(...))")
        self._wait(w._solve_running, timeout)
        before = w.result
        w.run_simulation()
        self._pump(0.05)
        self._wait(lambda: w._solve_running() or w.result is before, timeout)
        return self.result()

    def result(self) -> dict:
        """Coefficients of the last solve."""
        r = self._w.result
        if r is None:
            return {}
        k = r.kpis
        return {"alpha": k.alpha_deg, "beta": k.beta_deg, "speed": k.velocity_ms, "CL": k.cl, "CD": k.cd,
                "CM": k.cm, "L/D": k.cl / k.cd if k.cd else float("nan"), "lift": k.lift_n, "drag": k.drag_n,
                "moment": k.moment_nm, "Re": k.reynolds, "Mach": k.mach, "Cp_min": k.cp_min,
                "engine": r.engine, "seconds": r.elapsed_s}

    def polar(self, start: float = -4.0, stop: float = 16.0, step: float = 2.0, timeout: float = 1800.0):
        """Sweep the angle of attack; returns the polar (also shown on the Polar page)."""
        w = self._w
        if not w.geometry_mgr.has_model:
            raise ScriptError("Load a geometry first")
        before = w.polar
        w.run_sweep(start, stop, step)
        self._pump(0.1)
        self._wait(lambda: w._sweep_running() or w.polar is before, timeout)
        return w.polar

    # -- output -----------------------------------------------------------------------------------------------
    def export_csv(self, path: str) -> str:
        """Write the last polar as CSV."""
        from core.polar_generator import export_polar_csv

        if self._w.polar is None:
            raise ScriptError("Run a polar first")
        return str(export_polar_csv(self._w.polar, Path(path)))

    def screenshot(self, path: str) -> str:
        """Save the visible 3-D view (or page) as PNG."""
        pix = self._w.stack.currentWidget().grab()
        pix.save(str(path))
        return str(path)

    def notify(self, text: str) -> None:
        """Show a message in the window."""
        self._w.notify(str(text))

    def tool(self, name: str) -> Any:
        """Open a tool window by name (see af.tools()) and return it."""
        from ui.extra_tools import EXTRA_TOOLS

        fn = TOOLS.get(name)
        if fn is not None:
            getattr(self._w, fn)()
        elif name in EXTRA_TOOLS:
            self._w.open_extra(name)
        else:
            raise ScriptError(f"No tool {name!r}; choose from {self.tools()}")
        self._pump(0.1)
        return self._w._tools.get(name)

    def tools(self) -> list[str]:
        """Names for af.tool()."""
        from ui.extra_tools import EXTRA_TOOLS

        return sorted(set(TOOLS) | set(EXTRA_TOOLS))

    @property
    def window(self) -> Any:
        """The main window itself (for advanced scripts)."""
        return self._w


def namespace(window: Any) -> dict:
    """The globals scripts run with."""
    import math

    import numpy as np

    ns: dict = {"af": AeroFlowAPI(window), "np": np, "math": math, "__name__": "__aeroflow__"}
    for mod in MODULES:
        try:
            ns[mod] = importlib.import_module(f"core.{mod}")
        except ImportError:
            pass
    return ns


__all__ = ["AeroFlowAPI", "ScriptError", "namespace", "MODULES", "TOOLS"]
