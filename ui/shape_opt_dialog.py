"""Shape optimisation: the program changes an airfoil (NACA family or CST shape) or a wing's taper and twist to reach
a goal (see :mod:`core.shape_opt`). Runs in the background; the best shape so far is shown as it improves."""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QProgressBar,
    QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from config.settings import APP_NAME, get_paths
from config.theme import PALETTE, mono_font
from core import panel as pm
from core import shape_opt as so
from ui.wing_dialog import _plot, _spin
from visualization.telemetry_charts import _card


class _Worker(QThread):
    progress = Signal(int, object, object)
    done = Signal(object)

    def __init__(self, fn: Callable, parent=None) -> None:
        super().__init__(parent)
        self._fn = fn
        self.cancel = False

    def run(self) -> None:
        try:
            out = self._fn(lambda n, ev, best: self.progress.emit(n, ev, best), lambda: self.cancel)
        except Exception as exc:  # noqa: BLE001 - report, never crash the window
            out = exc
        self.done.emit(out)


def _form(rows) -> QFormLayout:
    f = QFormLayout()
    for t, w in rows:
        f.addRow(t, w)
    return f


def _info() -> QLabel:
    lbl = QLabel("")
    lbl.setFont(mono_font(10))
    lbl.setWordWrap(True)
    lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lbl


class ShapeOptDialog(QDialog):
    def __init__(self, open_airfoil: Optional[Callable[[str, np.ndarray], None]] = None,
                 open_wing: Optional[Callable[[dict], None]] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Shape optimisation (airfoil and wing) — {APP_NAME}")
        self.resize(1280, 820)
        self._open_airfoil, self._open_wing = open_airfoil, open_wing
        self._worker: Optional[_Worker] = None
        self.result: Optional[so.OptResult] = None
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_airfoil(), "Airfoil")
        self.tabs.addTab(self._build_wing(), "Wing")
        root = QVBoxLayout(self)
        root.addWidget(self.tabs)

    # -- airfoil ------------------------------------------------------------------------------------------------
    def _build_airfoil(self) -> QWidget:
        self.start = QLineEdit("2412")
        self.start.setToolTip("Start shape: a NACA 4-digit code")
        self.family = QComboBox()
        self.family.addItem("NACA 4-digit family (camber, its position, thickness)", "NACA")
        self.family.addItem("CST free shape (8 coefficients)", "CST")
        self.objective = QComboBox()
        self.objective.addItems(list(so.OBJECTIVES))
        self.cl = _spin(0.0, 1.8, 0.5, 2, "", 0.05, "Design lift coefficient (cruise)")
        self.re = _spin(5e4, 5e7, 3e6, 0, "", 5e5, "Chord Reynolds number")
        self.mach = _spin(0.0, 0.75, 0.0, 2, "", 0.05, "Mach number (compressibility on the loads, wave drag)")
        self.tmin = _spin(0.04, 0.25, 0.12, 3, "", 0.005, "Minimum thickness / chord (spar depth, fuel volume)")
        self.cmmin = _spin(-0.3, 0.0, -0.10, 3, "", 0.01, "Most nose-down quarter-chord moment allowed (trim drag)")
        self.evals = QSpinBox()
        self.evals.setRange(20, 2000)
        self.evals.setValue(150)
        self.evals.setToolTip("Maximum number of airfoils analysed (about 0.1-0.2 s each)")
        self.b_run = QPushButton("Optimise")
        self.b_run.setProperty("role", "primary")
        self.b_run.clicked.connect(self._run_airfoil)
        self.bar = QProgressBar()
        self.bar.setTextVisible(True)
        self.a_info = _info()
        self.b_use = QPushButton("Open in the airfoil tool")
        self.b_use.clicked.connect(self._use_airfoil)
        self.b_save = QPushButton("Save coordinates (.dat)…")
        self.b_save.clicked.connect(self._save_dat)
        for b in (self.b_use, self.b_save):
            b.setEnabled(False)
        brow = QHBoxLayout()
        brow.addWidget(self.b_use)
        brow.addWidget(self.b_save)
        left = QVBoxLayout()
        left.addLayout(_form((("Start airfoil (NACA)", self.start), ("Shape family", self.family),
                              ("Goal", self.objective), ("Design CL", self.cl), ("Reynolds number", self.re),
                              ("Mach number", self.mach), ("Minimum thickness", self.tmin), ("Moment limit", self.cmmin),
                              ("Evaluations", self.evals))))
        left.addWidget(self.b_run)
        left.addWidget(self.bar)
        left.addWidget(self.a_info, 1)
        left.addLayout(brow)
        note = QLabel("Each candidate is analysed with the viscous panel method (boundary layer, transition, "
                      "separation). Derivative-free Nelder-Mead search; constraints as penalties. Check the result "
                      "at other Reynolds numbers before you trust it.")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        left.addWidget(note)
        lw = QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(410)
        self.p_shape = _plot("x / c", "y / c", legend=True)
        self.p_shape.setAspectLocked(True)
        self.c_s0 = self.p_shape.plot(name="start", pen=pg.mkPen(PALETTE.text_muted, width=1.4,
                                                                 style=Qt.PenStyle.DashLine))
        self.c_s1 = self.p_shape.plot(name="best", pen=pg.mkPen(PALETTE.cyan, width=2.2))
        self.p_hist = _plot("evaluation", "goal (best so far)")
        self.c_hist = self.p_hist.plot(pen=pg.mkPen(PALETTE.success, width=2))
        self.p_pol = _plot("CD", "CL", legend=True)
        self.c_p0 = self.p_pol.plot(name="start", pen=pg.mkPen(PALETTE.text_muted, width=1.4,
                                                               style=Qt.PenStyle.DashLine))
        self.c_p1 = self.p_pol.plot(name="best", pen=pg.mkPen(PALETTE.cyan, width=2))
        self.l_cl = pg.InfiniteLine(angle=0, pen=pg.mkPen(PALETTE.warning, width=1, style=Qt.PenStyle.DotLine))
        self.p_pol.addItem(self.l_cl)
        self.p_cp = _plot("x / c", "−Cp at the design point", legend=True)
        self.c_c0 = self.p_cp.plot(name="start", pen=pg.mkPen(PALETTE.text_muted, width=1.4,
                                                              style=Qt.PenStyle.DashLine))
        self.c_c1 = self.p_cp.plot(name="best", pen=pg.mkPen(PALETTE.cyan, width=2))
        g = QGridLayout()
        g.addWidget(_card("Shape", self.p_shape), 0, 0)
        g.addWidget(_card("Convergence", self.p_hist), 0, 1)
        g.addWidget(_card("Drag polar", self.p_pol), 1, 0)
        g.addWidget(_card("Pressure distribution", self.p_cp), 1, 1)
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.addWidget(lw)
        lay.addLayout(g, 1)
        self.objective.currentIndexChanged.connect(lambda i: self.cl.setEnabled(i == 0))
        return w

    def _goal(self) -> so.Goal:
        return so.Goal(self.objective.currentText(), self.cl.value(), self.re.value(), self.tmin.value(),
                       self.cmmin.value(), self.mach.value())

    def _start_shape(self) -> tuple[np.ndarray, tuple[float, float, float]]:
        from core.shapes2d import parse_naca4

        code = parse_naca4(self.start.text().strip() or "2412")
        m, p, t = code.max_camber, code.camber_position, code.thickness
        return so.naca4(m, p if p > 0 else 0.4, t), (m, p if p > 0 else 0.4, t)

    def _run_airfoil(self) -> None:
        if self._worker is not None:
            self._worker.cancel = True
            self.b_run.setText("Stopping…")
            return
        try:
            shape, params = self._start_shape()
        except Exception as exc:  # noqa: BLE001
            self.a_info.setText(f"Not a NACA 4-digit code: {exc}")
            return
        g, fam, n = self._goal(), self.family.currentData(), self.evals.value()
        self.bar.setRange(0, n)
        self.bar.setValue(0)
        self.c_hist.setData([], [])
        self._hist: list[float] = []
        self.c_s0.setData(shape[:, 0], shape[:, 1])
        self._start_eval = None

        def job(progress, cancel):
            return so.optimise_airfoil(shape, g, fam, params, n, progress, cancel)

        self._worker = _Worker(job, self)
        self._worker.progress.connect(self._on_progress)
        self._worker.done.connect(self._on_done)
        self.b_run.setText("Stop")
        for b in (self.b_use, self.b_save):
            b.setEnabled(False)
        self._worker.start()

    def _on_progress(self, n: int, _ev: so.Evaluation, best: so.Evaluation) -> None:
        self.bar.setValue(min(n, self.bar.maximum()))
        self._hist.append(best.value)
        self.c_hist.setData(np.arange(1, len(self._hist) + 1), self._hist)
        self.c_s1.setData(best.outline[:, 0], best.outline[:, 1])

    def _on_done(self, out) -> None:
        self._worker = None
        self.b_run.setText("Optimise")
        if isinstance(out, Exception):
            self.a_info.setText(f"The optimisation stopped: {out}")
            return
        self.result = r = out
        self.bar.setValue(self.bar.maximum())
        b0, b1 = r.start, r.best
        self.c_s1.setData(b1.outline[:, 0], b1.outline[:, 1])
        for curve, ev in ((self.c_p0, b0), (self.c_p1, b1)):
            if ev.polar is not None:
                k = int(np.argmax(ev.polar.cl)) + 1
                curve.setData(ev.polar.cd[:k], ev.polar.cl[:k])
        self.l_cl.setPos(self.cl.value())
        for curve, ev in ((self.c_c0, b0), (self.c_c1, b1)):
            if math.isfinite(ev.alpha):
                s = pm.solve(pm.prepare(ev.outline, 160), ev.alpha)
                curve.setData(s.x, -s.cp)
        what = {so.OBJECTIVES[0]: "L/D", so.OBJECTIVES[1]: "CL^1.5/CD", so.OBJECTIVES[2]: "CL,max"}[self._goal().objective]
        gain = (b1.value / b0.value - 1.0) * 100.0 if b0.value and math.isfinite(b0.value) else math.nan
        self.a_info.setText("\n".join([
            f"{'stopped' if r.cancelled else 'finished'} after {len(r.history)} airfoils",
            f"{what}: {b0.value:.2f} → {b1.value:.2f} ({gain:+.1f} %)",
            f"at α {b1.alpha:.2f}°: CL {b1.cl:.3f}, CD {b1.cd:.5f}, CM {b1.cm:+.4f}",
            f"thickness {b1.thickness * 100:.1f} % (min {self.tmin.value() * 100:.1f} %), CL,max {b1.cl_max:.2f}",
            r.description,
            "" if b1.ok else "note: " + b1.note]))
        for b in (self.b_use, self.b_save):
            b.setEnabled(True)

    def _use_airfoil(self) -> None:
        if self.result is not None and self._open_airfoil is not None:
            self._open_airfoil("Optimised airfoil", self.result.best.outline)

    def _save_dat(self) -> None:
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save airfoil", str(get_paths().exports / "optimised.dat"),
                                              "Airfoil coordinates (*.dat)")
        if not path:
            return
        pts = self.result.best.outline
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("AeroFlow optimised airfoil\n")
            for x, y in pts:
                fh.write(f" {x:.6f}  {y:.6f}\n")

    # -- wing ---------------------------------------------------------------------------------------------------
    def _build_wing(self) -> QWidget:
        self.w_span = _spin(0.5, 100.0, 10.0, 2, "m", 0.5)
        self.w_area = _spin(0.05, 1000.0, 16.0, 2, "m²", 0.5, "Wing area (kept fixed: the root chord follows)")
        self.w_cl = _spin(0.05, 1.5, 0.5, 2, "", 0.05, "Cruise lift coefficient")
        self.w_code = QLineEdit("2412")
        self.w_re = _spin(5e4, 5e7, 3e6, 0, "", 5e5)
        self.w_taper = _spin(0.15, 1.0, 1.0, 2, "", 0.05, "Start taper ratio")
        self.w_wash = _spin(-3.0, 8.0, 0.0, 1, "°", 0.5, "Start washout")
        self.w_stall = _spin(0.1, 0.95, 0.6, 2, "b/2", 0.05, "The wing must stall first inboard of this station "
                             "(the ailerons stay effective)")
        self.b_wrun = QPushButton("Optimise the wing")
        self.b_wrun.setProperty("role", "primary")
        self.b_wrun.clicked.connect(self._run_wing)
        self.b_wuse = QPushButton("Open in the wing tool")
        self.b_wuse.setEnabled(False)
        self.b_wuse.clicked.connect(self._use_wing)
        self.w_info = _info()
        left = QVBoxLayout()
        left.addLayout(_form((("Span", self.w_span), ("Area", self.w_area), ("Cruise CL", self.w_cl),
                              ("Section (NACA)", self.w_code), ("Reynolds number", self.w_re),
                              ("Start taper", self.w_taper), ("Start washout", self.w_wash),
                              ("First stall inboard of", self.w_stall))))
        left.addWidget(self.b_wrun)
        left.addWidget(self.w_info, 1)
        left.addWidget(self.b_wuse)
        note = QLabel("Prandtl lifting line with the section's lift slope, zero-lift angle, CL,max and drag from the "
                      "panel method. Least total drag at the cruise CL, with the stall kept away from the tips.")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        left.addWidget(note)
        lw = QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(410)
        self.p_plan = _plot("y (m)", "x (m)", legend=True)
        self.p_plan.setAspectLocked(True)
        self.p_plan.getPlotItem().invertY(True)
        self.c_w0 = self.p_plan.plot(name="start", pen=pg.mkPen(PALETTE.text_muted, width=1.4,
                                                                style=Qt.PenStyle.DashLine))
        self.c_w1 = self.p_plan.plot(name="best", pen=pg.mkPen(PALETTE.cyan, width=2))
        self.p_load = _plot("y (m)", "local Cl at the cruise CL", legend=True)
        self.c_l0 = self.p_load.plot(name="start", pen=pg.mkPen(PALETTE.text_muted, width=1.4,
                                                                style=Qt.PenStyle.DashLine))
        self.c_l1 = self.p_load.plot(name="best", pen=pg.mkPen(PALETTE.cyan, width=2))
        g = QVBoxLayout()
        g.addWidget(_card("Planform", self.p_plan), 1)
        g.addWidget(_card("Spanwise lift", self.p_load), 1)
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.addWidget(lw)
        lay.addLayout(g, 1)
        return w

    def _wing_goal(self) -> so.WingGoal:
        from core.shapes2d import naca_outline

        sec = pm.polar(pm.prepare(naca_outline(self.w_code.text().strip() or "2412", 200), 140),
                       np.arange(-8.0, 24.01, 0.5), self.w_re.value())
        clm = sec.cl_max if math.isfinite(sec.cl_max) else float(sec.cl.max())
        return so.WingGoal(self.w_span.value(), self.w_area.value(), self.w_cl.value(), sec.cl_alpha,
                           sec.alpha_zero_lift, clm, float(sec.cd.min()), self.w_stall.value())

    def _run_wing(self) -> None:
        from PySide6.QtWidgets import QApplication

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            g = self._wing_goal()
            r = so.optimise_wing(g, self.w_taper.value(), self.w_wash.value())
        except Exception as exc:  # noqa: BLE001
            self.w_info.setText(f"Could not optimise: {exc}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.wing_result = r
        from core import lifting_line as ll

        half = 0.5 * g.span
        for curve, (taper, _wash) in ((self.c_w0, r.start[:2]), (self.c_w1, (r.taper, r.washout))):
            c_r = 2.0 * g.area / (g.span * (1.0 + taper))
            c_t = c_r * taper
            curve.setData([0, half, half, 0, -half, -half, 0],
                          [-0.25 * c_r, -0.25 * c_t, 0.75 * c_t, 0.75 * c_r, 0.75 * c_t, -0.25 * c_t, -0.25 * c_r])
        for curve, (taper, wash) in ((self.c_l0, r.start[:2]), (self.c_l1, (r.taper, r.washout))):
            w = ll.Wing(g.span, 2.0 * g.area / (g.span * (1.0 + taper)), taper, wash, g.section_cl_alpha,
                        g.section_alpha0, g.section_cl_max, g.section_cd0)
            alphas = np.arange(-4.0, 16.01, 0.25)
            cls = np.array([ll.solve(w, a).cl for a in alphas])
            a = float(np.interp(g.cl_cruise, cls, alphas))
            s = ll.solve(w, a)
            curve.setData(s.y, s.cl_local)
        t0, w0, cd0, st0 = r.start
        self.w_info.setText("\n".join([
            f"start: taper {t0:.2f}, washout {w0:.1f}° → CD {cd0:.5f}, first stall at {st0 * 100:.0f} % b/2",
            f"best:  taper {r.taper:.2f}, washout {r.washout:.1f}° → CD {r.cd:.5f} ({(r.cd / cd0 - 1) * 100:+.1f} %)",
            f"root chord {r.root_chord:.3f} m, tip {r.root_chord * r.taper:.3f} m; span efficiency e {r.e:.3f}",
            f"first stall at {r.stall_station * 100:.0f} % of the half span (limit {g.max_stall_station * 100:.0f} %)"]))
        self.b_wuse.setEnabled(self._open_wing is not None)

    def _use_wing(self) -> None:
        r = getattr(self, "wing_result", None)
        if r is not None and self._open_wing is not None:
            self._open_wing({"span": self.w_span.value(), "root": r.root_chord, "taper": r.taper,
                             "washout": r.washout, "code": self.w_code.text().strip() or "2412",
                             "re": self.w_re.value()})

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._worker is not None:
            self._worker.cancel = True
            self._worker.wait(5000)
        super().closeEvent(event)


__all__ = ["ShapeOptDialog"]
