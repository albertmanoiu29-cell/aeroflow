"""Smoke test for an installed copy, run as  main.py --batch packaging/smoke_test.py  (CI runs it after a silent
install, so a release whose installer or libraries do not work fails before it is published).

Checks that every required library imports, that the main window builds, and that one Instant-engine solve and
one panel-method polar give sensible numbers."""

import importlib

for mod in ("PySide6", "vtk", "pyvista", "pyvistaqt", "pyqtgraph", "numpy", "scipy", "matplotlib", "PIL", "trimesh"):
    importlib.import_module(mod)
print("libraries: ok")

af.preset("NACA 2412 Cambered Wing")  # noqa: F821 - provided by the batch namespace
af.set(alpha=4.0, speed=50.0)  # noqa: F821
r = af.solve(timeout=600)  # noqa: F821
assert 0.2 < r["CL"] < 0.8, r
print(f"instant engine: CL {r['CL']:.3f} ok")

from core import panel  # noqa: E402
from core.shapes2d import naca_outline  # noqa: E402

p = panel.polar(panel.prepare(naca_outline("0012", 120), 120), [0.0, 4.0], 1e6)
assert abs(p.cl[0]) < 1e-3 and 0.35 < p.cl[1] < 0.55, p.cl
print("panel method: ok")
print("SMOKE TEST PASSED")
