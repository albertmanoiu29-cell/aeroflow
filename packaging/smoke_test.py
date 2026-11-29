"""Smoke test for an installed copy:  <install>\\.venv\\Scripts\\python.exe packaging\\smoke_test.py <install folder>

CI runs it after a silent install, so a release whose installer or libraries do not work fails before it is
published. It checks every required library imports and that the Instant engine and the panel method, loaded
from the installed program folder, give sensible numbers. It opens no window: CI runners have no GPU and only
basic OpenGL, so the 3-D views (VTK) could not start there."""

import importlib
import sys
from pathlib import Path

app = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
sys.path.insert(0, str(app))

for mod in ("PySide6.QtWidgets", "vtk", "pyvista", "pyvistaqt", "pyqtgraph", "numpy", "scipy", "matplotlib", "PIL",
            "trimesh", "numba"):
    importlib.import_module(mod)
print("libraries: ok")

from config.settings import FlowConditions, GeometryPreset  # noqa: E402
from core.geometry_manager import build_preset  # noqa: E402
from core.instant_solver import InstantSolver  # noqa: E402

r = InstantSolver().solve(build_preset(GeometryPreset.NACA_2412), FlowConditions(velocity_ms=50.0, alpha_deg=4.0),
                          compute_field=False)
assert 0.2 < r.kpis.cl < 0.8, r.kpis.cl
print(f"instant engine: CL {r.kpis.cl:.3f} ok")

from core import panel  # noqa: E402
from core.shapes2d import naca_outline  # noqa: E402

p = panel.polar(panel.prepare(naca_outline("0012", 120), 120), [0.0, 4.0], 1e6)
assert abs(p.cl[0]) < 1e-3 and 0.35 < p.cl[1] < 0.55, p.cl
print("panel method: ok")
assert Path(importlib.import_module("core").__file__).resolve().parents[1] == app.resolve(), "not the installed copy"
print("SMOKE TEST PASSED")
