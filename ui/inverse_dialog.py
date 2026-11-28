"""Inverse airfoil design: drag the target pressure distribution, and the program finds the airfoil that produces it
(see :mod:`core.inverse_design`)."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSpinBox, QVBoxLayout,
    QWidget,
)

from config.settings import APP_NAME, get_paths
from config.theme import PALETTE, mono_font
from core import inverse_design as inv
from core import shape_opt as so
from ui.wing_dialog import _plot, _spin
from visualization.telemetry_charts import _card

PRESETS = ("The start airfoil's pressures", "Laminar rooftop (flat suction, then recovery)",
           "Softer suction peak (gentler leading edge)")


class _Job(QThread):
    done = Signal(object)

    def __init__(self, fn, parent=None) -> None:
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:
        try:
            self.done.emit(self._fn())
        except Exception as exc:  # noqa: BLE001
            self.done.emit(exc)


class InverseDialog(QDialog):
    HANDLES = 9

    def __init__(self, open_airfoil: Optional[Callable[[str, np.ndarray], None]] = None,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Inverse airfoil design (shape from pressures) — {APP_NAME}")
        self.resize(1260, 800)
        self._open_airfoil = open_airfoil
        self.start = QLineEdit("2412")
        self.start.setToolTip("Start airfoil (NACA 4-digit): its shape is where the search begins")
        self.alpha = _spin(-5.0, 12.0, 2.0, 1, "°", 0.5, "Design angle of attack")
        self.preset = QComboBox()
        self.preset.addItems(list(PRESETS))
        self.roof = _spin(0.2, 0.8, 0.5, 2, "x/c", 0.05, "Where the rooftop ends and the pressure recovery starts")
        self.order = QSpinBox()
        self.order.setRange(3, 9)
        self.order.setValue(5)
        self.order.setToolTip("CST order: more coefficients reach more detailed targets (and need more care)")
        self.smooth = _spin(0.0, 0.5, 0.02, 3, "", 0.01, "Pull towards the start shape (keeps the shape smooth)")
        self.tmin = _spin(0.0, 0.25, 0.08, 3, "", 0.01, "Minimum thickness / chord (0: free)")
        b_reset = QPushButton("Reset the target")
        b_reset.clicked.connect(self._reset_target)
        self.b_run = QPushButton("Find the shape")
        self.b_run.setProperty("role", "primary")
        self.b_run.clicked.connect(self._run)
        self.info = QLabel("")
        self.info.setFont(mono_font(10))
        self.info.setWordWrap(True)
        self.b_use = QPushButton("Open in the airfoil tool")
        self.b_use.clicked.connect(self._use)
        self.b_save = QPushButton("Save coordinates (.dat)…")
        self.b_save.clicked.connect(self._save)
        for b in (self.b_use, self.b_save):
            b.setEnabled(False)
        form = QFormLayout()
        for t, w in (("Start airfoil (NACA)", self.start), ("Design angle", self.alpha), ("Target", self.preset),
                     ("Rooftop ends at", self.roof), ("CST order", self.order), ("Smoothing", self.smooth),
                     ("Minimum thickness", self.tmin)):
            form.addRow(t, w)
        brow = QHBoxLayout()
        brow.addWidget(self.b_use)
        brow.addWidget(self.b_save)
        note = QLabel("Drag the round handles on the pressure chart to shape the target (upper surface: cyan, lower: "
                      "amber), then Find the shape. Inviscid panel pressures; the lift is the area between the curves. "
                      "Not every target is reachable: the remaining difference is shown.")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        left = QVBoxLayout()
        left.addLayout(form)
        left.addWidget(b_reset)
        left.addWidget(self.b_run)
        left.addWidget(self.info, 1)
        left.addLayout(brow)
        left.addWidget(note)
        lw = QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(400)
        self.p_cp = _plot("x / c", "−Cp", legend=True)
        self.c_start_u = self.p_cp.plot(name="start", pen=pg.mkPen(PALETTE.text_muted, width=1.2,
                                                                   style=Qt.PenStyle.DashLine))
        self.c_start_l = self.p_cp.plot(pen=pg.mkPen(PALETTE.text_muted, width=1.2, style=Qt.PenStyle.DashLine))
        self.c_tgt_u = self.p_cp.plot(name="target", pen=pg.mkPen(PALETTE.cyan, width=1.5, style=Qt.PenStyle.DotLine))
        self.c_tgt_l = self.p_cp.plot(pen=pg.mkPen(PALETTE.warning, width=1.5, style=Qt.PenStyle.DotLine))
        self.c_got_u = self.p_cp.plot(name="designed", pen=pg.mkPen(PALETTE.cyan, width=2.2))
        self.c_got_l = self.p_cp.plot(pen=pg.mkPen(PALETTE.warning, width=2.2))
        self.roi_u: Optional[pg.PolyLineROI] = None
        self.roi_l: Optional[pg.PolyLineROI] = None
        self.p_shape = _plot("x / c", "y / c", legend=True)
        self.p_shape.setAspectLocked(True)
        self.c_sh0 = self.p_shape.plot(name="start", pen=pg.mkPen(PALETTE.text_muted, width=1.4,
                                                                  style=Qt.PenStyle.DashLine))
        self.c_sh1 = self.p_shape.plot(name="designed", pen=pg.mkPen(PALETTE.cyan, width=2.2))
        right = QVBoxLayout()
        right.addWidget(_card("Pressure distribution: drag the handles", self.p_cp), 3)
        right.addWidget(_card("Airfoil", self.p_shape), 2)
        root = QHBoxLayout(self)
        root.addWidget(lw)
        root.addLayout(right, 1)
        self.result: Optional[inv.InverseResult] = None
        self._job: Optional[_Job] = None
        self.start.editingFinished.connect(self._reset_target)
        self.alpha.valueChanged.connect(lambda _v: self._reset_target())
        self.preset.currentIndexChanged.connect(lambda _i: self._reset_target())
        self.roof.valueChanged.connect(lambda _v: self._reset_target())
        self._reset_target()

    # -- target -------------------------------------------------------------------------------------------------
    def _start_outline(self) -> np.ndarray:
        from utils.validators import parse_naca4

        c = parse_naca4(self.start.text().strip() or "2412")
        return so.naca4(c.max_camber, c.camber_position if c.camber_position > 0 else 0.4, c.thickness)

    def _reset_target(self) -> None:
        try:
            self.start_shape = self._start_outline()
        except Exception as exc:  # noqa: BLE001
            self.info.setText(f"Not a NACA 4-digit code: {exc}")
            return
        xs = inv.X_FIT
        cu, cl_, self.cl0, self.cm0 = inv.surface_cp(self.start_shape, self.alpha.value(), xs)
        self.cp0 = (cu, cl_)
        k = self.preset.currentIndex()
        tu = cu if k == 0 else inv.rooftop(xs, cu, self.roof.value()) if k == 1 else inv.soften_peak(xs, cu)
        self.c_start_u.setData(xs, -cu)
        self.c_start_l.setData(xs, -cl_)
        self.c_sh0.setData(self.start_shape[:, 0], self.start_shape[:, 1])
        self._place_handles(tu, cl_)
        for c in (self.c_got_u, self.c_got_l):
            c.setData([], [])
        self.roof.setEnabled(k == 1)

    def _place_handles(self, tu: np.ndarray, tl: np.ndarray) -> None:
        for roi in (self.roi_u, self.roi_l):
            if roi is not None:
                self.p_cp.removeItem(roi)
        hx = 0.5 * (1.0 - np.cos(np.linspace(0.12, np.pi - 0.12, self.HANDLES)))
        xs = inv.X_FIT
        rois = []
        for target, colour in ((tu, PALETTE.cyan), (tl, PALETTE.warning)):
            pts = [[float(x), float(-np.interp(x, xs, target))] for x in hx]
            roi = pg.PolyLineROI(pts, closed=False, movable=False, pen=pg.mkPen(colour + "90", width=1),
                                 handlePen=pg.mkPen(colour, width=2))
            roi.sigRegionChanged.connect(self._target_changed)
            self.p_cp.addItem(roi)
            rois.append(roi)
        self.roi_u, self.roi_l = rois
        self._target_changed()

    def target(self) -> tuple[np.ndarray, np.ndarray]:
        out = []
        for roi in (self.roi_u, self.roi_l):
            origin = roi.pos()                     # the ROI itself never moves: handles are in chart units
            pts = np.array([[origin.x() + p.x(), origin.y() + p.y()] for _, p in roi.getLocalHandlePositions()])
            o = np.argsort(pts[:, 0])
            xs, ys = pts[o, 0], pts[o, 1]
            xs = xs + np.arange(len(xs)) * 1e-9     # strictly increasing for the interpolator
            # a shape-preserving cubic through the handles (no overshoot between them)
            from scipy.interpolate import PchipInterpolator

            f = PchipInterpolator(xs, ys, extrapolate=True)
            out.append(-f(inv.X_FIT))
        return out[0], out[1]

    def _target_changed(self) -> None:
        if self.roi_u is None or self.roi_l is None:
            return
        tu, tl = self.target()
        self.c_tgt_u.setData(inv.X_FIT, -tu)
        self.c_tgt_l.setData(inv.X_FIT, -tl)
        lift = inv._area(tl - tu, inv.X_FIT)
        self.info.setText(f"start: CL {self.cl0:.3f}, CM {self.cm0:+.4f}\ntarget lift (area between the curves) "
                          f"≈ CL {lift:.3f}")

    # -- solving ------------------------------------------------------------------------------------------------
    def _run(self) -> None:
        if self._job is not None:
            return
        tu, tl = self.target()
        args = (tu, tl, self.alpha.value(), self.start_shape, self.order.value(), self.smooth.value())
        tmin = self.tmin.value()
        self.b_run.setEnabled(False)
        self.b_run.setText("Searching…")
        self._job = _Job(lambda: inv.design(*args, t_min=tmin), self)
        self._job.done.connect(self._done)
        self._job.start()

    def _done(self, out) -> None:
        self._job = None
        self.b_run.setEnabled(True)
        self.b_run.setText("Find the shape")
        if isinstance(out, Exception):
            self.info.setText(f"Could not find a shape: {out}")
            return
        self.result = r = out
        xs = inv.X_FIT
        self.c_got_u.setData(xs, -r.cp_up)
        self.c_got_l.setData(xs, -r.cp_lo)
        self.c_sh1.setData(r.outline[:, 0], r.outline[:, 1])
        quality = "close match" if r.rms < 0.02 else "fair match" if r.rms < 0.06 else "the target is only partly " \
                                                                                     "reachable"
        self.info.setText("\n".join([
            f"start: CL {self.cl0:.3f}, CM {self.cm0:+.4f}",
            f"designed: CL {r.cl:.3f}, CM {r.cm:+.4f}, thickness {r.thickness * 100:.1f} %",
            f"RMS ΔCp {r.rms:.4f} ({quality}) after {r.evaluations} panel solves"]))
        for b in (self.b_use, self.b_save):
            b.setEnabled(True)

    def _use(self) -> None:
        if self.result is not None and self._open_airfoil is not None:
            self._open_airfoil("Inverse-designed airfoil", self.result.outline)

    def _save(self) -> None:
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save airfoil", str(get_paths().exports / "inverse.dat"),
                                              "Airfoil coordinates (*.dat)")
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("AeroFlow inverse-designed airfoil\n")
                for x, y in self.result.outline:
                    fh.write(f" {x:.6f}  {y:.6f}\n")


__all__ = ["InverseDialog"]
