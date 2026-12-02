"""Internal flow with OpenFOAM (see :mod:`core.openfoam_internal`): flow through a part from its inlet to its
outlet, with an optional impeller zone that can be switched on and off, and a 3-D view of the streamlines entering
at the inlet (with a replay)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QPlainTextEdit,
    QSpinBox, QVBoxLayout, QWidget,
)

from config.settings import APP_NAME, FlowConditions, GridQuality, get_paths
from config.theme import mono_font
from core import fluids
from core import openfoam_bridge as ofb
from core import openfoam_internal as oi
from ui.cfd_panel import button
from ui.unit_spin import make_spin


class _Bridge(QObject):
    line = Signal(str)
    done = Signal(object, str)                     # (result or None, error)


class InternalFlowDialog(QDialog):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Internal flow (OpenFOAM) — {APP_NAME}")
        self.resize(900, 820)
        self._model = None
        self._stl_name = ""
        self.source = QLabel("Geometry: the current 3-D model")
        b_model = button("Use the current model", "ghost", "", "The part loaded in the wind tunnel")
        b_stl = button("Load STL…", "ghost", "folder", "A closed surface around the fluid: the inside of the part, ends capped")
        b_model.clicked.connect(self._use_model)
        b_stl.clicked.connect(self._load_stl)
        self.axis = QComboBox()
        self.axis.addItems(["x", "y", "z"])
        self.speed = make_spin(0.001, 300, 2.0, 3, "m/s", 0.1, "Mean velocity at the inlet")
        self.fluid = QComboBox()
        self.fluid.addItems([n for n in fluids.all_fluids() if n != fluids.AIR] + [fluids.AIR])
        self.temp = make_spin(-50, 300, 20, 1, "°C", 1)
        self.quality = QComboBox()
        for q in (GridQuality.COARSE, GridQuality.MEDIUM, GridQuality.FINE):
            self.quality.addItem(q.value, q)
        self.quality.setCurrentIndex(1)
        self.layers = QSpinBox()
        self.layers.setRange(0, 10)
        self.layers.setValue(3)
        self.turb = QComboBox()
        for key, (label, _f) in ofb.TURBULENCE_MODELS.items():
            self.turb.addItem(label, key)
        self.iters = QSpinBox()
        self.iters.setRange(50, 20000)
        self.iters.setValue(800)
        self.procs = QSpinBox()
        self.procs.setRange(1, 64)
        self.procs.setValue(1)
        form = QFormLayout()
        for label, w in (("Flow along axis (inlet at the low end)", self.axis), ("Inlet speed", self.speed),
                         ("Fluid", self.fluid), ("Temperature", self.temp), ("Mesh", self.quality),
                         ("Wall layers", self.layers), ("Turbulence", self.turb), ("Iterations", self.iters),
                         ("Processors", self.procs)):
            form.addRow(label, w)
        # impeller zone
        self.rotor = QGroupBox("Impeller / fan zone (rotating, MRF)")
        self.rotor.setCheckable(True)
        self.rotor.setChecked(False)
        self.rotor_on = QCheckBox("Running (switch off to see the flow without it)")
        self.rotor_on.setChecked(True)
        self.rpm = make_spin(0, 100000, 3000, 0, "rpm", 100)
        self.cx, self.cy, self.cz = (make_spin(-100, 100, 0.0, 4, "m", 0.01) for _ in range(3))
        self.raxis = QComboBox()
        self.raxis.addItems(["x", "y", "z"])
        self.radius = make_spin(0.001, 10, 0.05, 4, "m", 0.005, "Encloses the impeller blades")
        self.length = make_spin(0.001, 10, 0.03, 4, "m", 0.005, "Axial length of the zone")
        rf = QFormLayout(self.rotor)
        rf.addRow(self.rotor_on)
        for label, w in (("Speed", self.rpm), ("Centre x", self.cx), ("Centre y", self.cy), ("Centre z", self.cz),
                         ("Axis", self.raxis), ("Radius", self.radius), ("Length", self.length)):
            rf.addRow(label, w)
        self.b_check = button("Check inlet / outlet", "ghost", "", "Find the capping faces at both ends")
        self.b_run = button("Run OpenFOAM", "primary", "", "Mesh the inside of the part and solve")
        self.b_abort = button("Abort", "ghost", "", "Stop the run")
        self.b_view = button("Show 3-D flow", "ghost", "", "Streamlines from the inlet, coloured by speed")
        self.b_replay = button("Replay streamlines", "ghost", "", "Watch the flow enter at the inlet and leave at the outlet")
        self.b_abort.setEnabled(False)
        self.b_check.clicked.connect(self._check)
        self.b_run.clicked.connect(self._run)
        self.b_abort.clicked.connect(self._abort)
        self.b_view.clicked.connect(lambda: self._view(replay=False))
        self.b_replay.clicked.connect(lambda: self._view(replay=True))
        self.result = QLabel("")
        self.result.setFont(mono_font(11))
        self.result.setWordWrap(True)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        note = QLabel("The geometry must be a closed surface around the fluid volume (the inside of the pipe or housing, "
                      "with its open ends capped by flat faces). Needs OpenFOAM (Simulation ▸ OpenFOAM setup guide).")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        top = QHBoxLayout()
        top.addWidget(self.source, 1)
        top.addWidget(b_model)
        top.addWidget(b_stl)
        btns = QHBoxLayout()
        for b in (self.b_check, self.b_run, self.b_abort, self.b_view, self.b_replay):
            btns.addWidget(b)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addLayout(form)
        lay.addWidget(self.rotor)
        lay.addLayout(btns)
        lay.addWidget(self.result)
        lay.addWidget(self.log, 1)
        lay.addWidget(note)
        self._bridge = _Bridge()
        self._bridge.line.connect(self.log.appendPlainText)
        self._bridge.done.connect(self._finished)
        self._runner = None
        self._last = None                      # (case_dir, ends, case)
        self._use_model()

    def recompute(self) -> None:               # tool-state restore hook
        pass

    # -- geometry ---------------------------------------------------------------------------------------
    def _use_model(self) -> None:
        win = self.parent()
        m = getattr(getattr(win, "geometry_mgr", None), "model", None)
        self._model, self._stl_name = m, ""
        self.source.setText(f"Geometry: {m.name}" if m is not None else "Geometry: none — load an STL")

    def _load_stl(self) -> None:
        from core.geometry_manager import load_geometry_file

        path, _ = QFileDialog.getOpenFileName(self, "Fluid volume", str(get_paths().root), "Surface (*.stl *.obj *.ply)")
        if not path:
            return
        try:
            self._model = load_geometry_file(path).model
        except Exception as exc:  # noqa: BLE001
            self.log.appendPlainText(f"Could not load: {exc}")
            return
        self._stl_name = Path(path).name
        self.source.setText(f"Geometry: {self._stl_name}")

    def case(self) -> oi.InternalCase:
        cond = FlowConditions(velocity_ms=self.speed.value(), fluid=self.fluid.currentText(),
                              temperature_offset_k=self.temp.value() - 15.0)
        rz = None
        if self.rotor.isChecked():
            ax = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}[self.raxis.currentText()]
            rz = oi.RotorZone((self.cx.value(), self.cy.value(), self.cz.value()), ax, self.radius.value(),
                              self.length.value(), self.rpm.value(), self.rotor_on.isChecked())
        env = getattr(self.parent(), "of_env", None)
        esi = bool(getattr(env, "is_esi", False))
        return oi.InternalCase(cond, self.axis.currentText(), self.quality.currentData(), self.iters.value(),
                               self.layers.value(), self.turb.currentData(), self.procs.value(), esi, rz)

    def _check(self) -> None:
        if self._model is None:
            self.result.setText("Load a geometry first.")
            return
        try:
            e = oi.find_ends(self._model, self.axis.currentText())
        except ValueError as exc:
            self.result.setText(f"⚠ {exc}")
            return
        self.result.setText(f"Inlet  {e.inlet_area * 1e4:.3f} cm² at {np.round(e.inlet_centre, 4)}\n"
                            f"Outlet {e.outlet_area * 1e4:.3f} cm² at {np.round(e.outlet_centre, 4)}\n"
                            f"Flow rate at this speed {e.inlet_area * self.speed.value() * 1e3:.3f} L/s")

    # -- run -------------------------------------------------------------------------------------------
    def _run(self) -> None:
        if self._model is None:
            self.result.setText("Load a geometry first.")
            return
        case = self.case()
        model = self._model
        self.b_run.setEnabled(False)
        self.b_abort.setEnabled(True)
        self.log.clear()

        def work() -> None:
            try:
                env = ofb.detect_openfoam()
                if not env.available:
                    raise RuntimeError("OpenFOAM was not found (Simulation ▸ OpenFOAM setup guide).")
                case_ = case if not getattr(env, "is_esi", False) else oi.InternalCase(**{**case.__dict__, "esi": True})
                layout, settings, ends = oi.write_internal_case(model, case_)
                self._bridge.line.emit(f"Case: {layout.case_dir}  ({layout.cells[0]}×{layout.cells[1]}×{layout.cells[2]} base cells)")
                self._runner = ofb.OpenFOAMRunner(env, on_log=self._bridge.line.emit)
                self._runner.run(layout, settings)
                res = oi.read_results(layout.case_dir, case_, ends)
                self._bridge.done.emit((res, layout.case_dir, ends, case_), "")
            except Exception as exc:  # noqa: BLE001 - shown in the window
                self._bridge.done.emit(None, str(exc))

        threading.Thread(target=work, name="internal-flow", daemon=True).start()

    def _abort(self) -> None:
        if self._runner is not None:
            self._runner.abort()

    def _finished(self, payload, error: str) -> None:
        self.b_run.setEnabled(True)
        self.b_abort.setEnabled(False)
        self._runner = None
        if payload is None:
            self.result.setText(f"⚠ {error}")
            return
        r, case_dir, ends, case = payload
        self._last = (case_dir, ends, case)
        st = case.conditions.atmosphere
        y0 = oi.first_cell_height(r.v_in, abs(ends.outlet_centre - ends.inlet_centre).max(), st.dynamic_viscosity / st.density)
        ymin, ymax, ymean = r.yplus
        text = (f"Flow rate        {r.flow_rate * 1e3:10.4f} L/s\nPressure drop    {r.dp_static:10.1f} Pa static, "
                f"{r.dp_total:.1f} Pa total\nLoss coefficient {r.loss_coefficient:10.3f}  (K = Δp_total / ½ρV²)\n"
                f"Inlet / outlet speed {r.v_in:.3f} / {r.v_out:.3f} m/s\nReynolds (inlet) {r.reynolds:10.3g}")
        if np.isfinite(ymean):
            text += f"\ny+ on the walls  {ymin:.1f} … {ymax:.1f} (mean {ymean:.1f})"
            if ymean < 30 or ymean > 300:
                text += (f"\n⚠ the wall functions want y+ 30-300: a first cell about {y0 * 1e3:.3g} mm high gives "
                         "y+ ≈ 50 (change the mesh level or the layers)")
        self.result.setText(text)

    # -- 3-D view ----------------------------------------------------------------------------------------
    def _view(self, replay: bool) -> None:
        if self._last is None:
            self.result.setText("Run a case first.")
            return
        import pyvista as pv
        from pyvistaqt import BackgroundPlotter

        from visualization.replay import StreamlineReplay

        case_dir, ends, case = self._last
        path = ofb.find_vtk_output(Path(case_dir))
        if path is None:
            self.result.setText("No VTK output (foamToVTK) in the case.")
            return
        mesh = pv.read(str(path))
        mesh = mesh.combine() if isinstance(mesh, pv.MultiBlock) else mesh
        mesh = mesh.cell_data_to_point_data() if "U" not in mesh.point_data else mesh
        k = oi.AXES[case.axis]
        pts = np.asarray(mesh.points)
        lo = pts[:, k].min()
        span = pts[:, k].max() - lo
        near = pts[pts[:, k] < lo + 0.04 * span]
        rng = np.random.default_rng(1)
        seeds = near[rng.choice(len(near), size=min(160, len(near)), replace=False)]
        lines = mesh.streamlines_from_source(pv.PolyData(seeds), vectors="U", integration_direction="forward",
                                             max_steps=20000, initial_step_length=0.2, step_unit="cl")
        p = BackgroundPlotter(title=f"Internal flow — {Path(case_dir).name}")
        p.add_mesh(mesh.extract_surface(), color="#9AA3AF", opacity=0.12)
        v_ref = max(case.conditions.velocity_ms, 1e-9)
        if replay:
            rp = StreamlineReplay(p, lines, v_ref, (1.0, 0.0, 0.0), "speed", vectors="U")
            state = {"tau": 0.0}
            timer = QTimer(p.app_window)

            def tick() -> None:
                state["tau"] = state["tau"] + rp.T / 240.0
                if state["tau"] > rp.T * 1.15:
                    state["tau"] = 0.0
                rp.frame(state["tau"])

            timer.timeout.connect(tick)
            timer.start(33)
            self._replay_timer = timer
        else:
            speed = np.linalg.norm(np.asarray(lines.point_data["U"]), axis=1) / v_ref
            lines.point_data["V/V_in"] = speed
            p.add_mesh(lines.tube(radius=0.004 * span), scalars="V/V_in", cmap="viridis")
        p.add_axes()
        p.reset_camera()
        self._plotter = p
