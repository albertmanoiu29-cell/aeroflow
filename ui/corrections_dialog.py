"""Polar corrections: ground effect (takeoff and landing) and wind-tunnel wall corrections (see
:mod:`core.corrections`). Works on the current polar or on imported measurements."""

from __future__ import annotations

import dataclasses
from typing import Callable, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QPushButton, QTabWidget,
    QVBoxLayout, QWidget,
)

from config.settings import APP_NAME
from config.theme import PALETTE, mono_font
from core import corrections as cr
from core.results import PolarData
from ui.wing_dialog import _plot, _spin
from visualization.telemetry_charts import _card


def _sample_polar() -> PolarData:
    """A rectangular NACA 2412 wing of aspect ratio 8, so the tool can be explored without a sweep."""
    from core import lifting_line as ll

    w = ll.Wing(8.0, 1.0, 1.0, 0.0, 6.0, -2.1, 1.45, 0.0075)
    a = np.arange(-6.0, 18.01, 1.0)
    p = ll.polar(w, a)
    return PolarData(a, p.cl, p.cd, -0.05 + 0.0 * a, reynolds=3e6, ref_area_m2=w.area, ref_length_m=1.0,
                     span_m=8.0, aspect_ratio=8.0, geometry_name="Sample wing (NACA 2412, AR 8)")


class CorrectionsDialog(QDialog):
    def __init__(self, polar_source: Callable[[], Optional[PolarData]], data_source: Callable[[], list],
                 pin: Callable[[str, PolarData], None], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Polar corrections (ground effect, tunnel walls) — {APP_NAME}")
        self.resize(1180, 760)
        self._polar_source, self._data_source, self._pin = polar_source, data_source, pin
        self.source = QComboBox()
        self.source.setToolTip("The polar to correct: the last polar sweep, or a data set imported on the Polar page")
        b_reload = QPushButton("Reload")
        b_reload.setToolTip("Pick up a new polar sweep or newly imported data")
        b_reload.clicked.connect(self._fill_sources)
        srow = QHBoxLayout()
        srow.addWidget(self.source, 1)
        srow.addWidget(b_reload)
        self.tabs = QTabWidget()
        # ground effect
        self.g_height = _spin(0.01, 100.0, 1.5, 2, "m", 0.1, "Height of the wing (quarter chord) above the ground")
        self.g_span = _spin(0.05, 200.0, 10.0, 2, "m", 0.5, "Wing span (from the polar when it has one)")
        self.g_ar = _spin(0.5, 60.0, 8.0, 2, "", 0.5, "Aspect ratio (from the polar when it has one)")
        gf = QFormLayout()
        gf.addRow("Height above ground", self.g_height)
        gf.addRow("Span", self.g_span)
        gf.addRow("Aspect ratio", self.g_ar)
        gw = QWidget()
        gw.setLayout(gf)
        # tunnel
        self.t_width = _spin(0.1, 50.0, 2.1, 2, "m", 0.1, "Test-section width B")
        self.t_height = _spin(0.1, 50.0, 1.5, 2, "m", 0.1, "Test-section height H")
        self.t_open = QCheckBox("Open jet")
        self.t_open.setToolTip("An open test section: a free jet with no walls around the stream")
        self.t_vol = _spin(0.0, 50.0, 0.02, 4, "m³", 0.005, "Volume of the model (wing + body): solid blockage")
        self.t_area = _spin(0.001, 100.0, 0.5, 4, "m²", 0.05, "Model reference area S")
        self.t_span = _spin(0.01, 50.0, 1.5, 3, "m", 0.1, "Model span b")
        self.t_tau2 = _spin(0.0, 0.5, 0.10, 3, "", 0.01, "Streamline-curvature factor τ2 (≈ 0.1 for a wing alone)")
        self.t_delta = _spin(-0.5, 0.5, 0.0, 3, "", 0.01, "Boundary-correction factor δ; 0 estimates it from B, "
                             "H and the span (Pope's charts)")
        tf = QFormLayout()
        for text, w in (("Section width", self.t_width), ("Section height", self.t_height), ("", self.t_open),
                        ("Model volume", self.t_vol), ("Model area", self.t_area), ("Model span", self.t_span),
                        ("Curvature τ2", self.t_tau2), ("Boundary δ (0 = auto)", self.t_delta)):
            tf.addRow(text, w)
        tw = QWidget()
        tw.setLayout(tf)
        self.tabs.addTab(gw, "Ground effect")
        self.tabs.addTab(tw, "Tunnel walls")
        self.info = QLabel("")
        self.info.setFont(mono_font(10))
        self.info.setWordWrap(True)
        self.b_pin = QPushButton("Show on the Polar page")
        self.b_pin.setToolTip("Add the corrected polar as a dashed reference curve on the Polar page")
        self.b_pin.clicked.connect(self._pin_corrected)
        note = QLabel("Ground effect: McCormick's image-vortex factor and Helmbold's lift slope. Tunnel walls: "
                      "Barlow, Rae & Pope's blockage, downwash and streamline-curvature corrections for measured data "
                      "→ free air.")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        left = QVBoxLayout()
        left.addWidget(QLabel("Polar"))
        left.addLayout(srow)
        left.addWidget(self.tabs)
        left.addWidget(self.info, 1)
        left.addWidget(self.b_pin)
        left.addWidget(note)
        lw = QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(400)
        self.p_cl = _plot("α (°)", "CL", legend=True)
        self.p_cd = _plot("CD", "CL", legend=True)
        self.p_ld = _plot("α (°)", "L/D", legend=True)
        self.p_cm = _plot("α (°)", "CM", legend=True)
        base = pg.mkPen(PALETTE.text_muted, width=1.5, style=Qt.PenStyle.DashLine)
        corr = pg.mkPen(PALETTE.cyan, width=2.2)
        self.curves = []
        for p in (self.p_cl, self.p_cd, self.p_ld, self.p_cm):
            self.curves.append((p.plot(name="as given", pen=base), p.plot(name="corrected", pen=corr)))
        grid = QGridLayout()
        grid.addWidget(_card("Lift curve", self.p_cl), 0, 0)
        grid.addWidget(_card("Drag polar", self.p_cd), 0, 1)
        grid.addWidget(_card("Efficiency", self.p_ld), 1, 0)
        grid.addWidget(_card("Pitching moment", self.p_cm), 1, 1)
        root = QHBoxLayout(self)
        root.addWidget(lw)
        root.addLayout(grid, 1)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self.recompute)
        for w in (self.g_height, self.g_span, self.g_ar, self.t_width, self.t_height, self.t_vol, self.t_area,
                  self.t_span, self.t_tau2, self.t_delta):
            w.valueChanged.connect(lambda _v: self._timer.start())
        self.t_open.toggled.connect(lambda _v: self._timer.start())
        self.tabs.currentChanged.connect(lambda _i: self._timer.start())
        self.source.currentIndexChanged.connect(self._on_source)
        self._items: list = []
        self.corrected: Optional[cr.CorrectedPolar] = None
        self._fill_sources()

    # -- sources ------------------------------------------------------------------------------------
    def _fill_sources(self) -> None:
        self._items = []
        pol = self._polar_source()
        if pol is not None:
            self._items.append(("polar", pol))
        for ds in self._data_source() or []:
            if ds.has("cl"):
                self._items.append(("data", ds))
        if not self._items:
            self._items.append(("polar", _sample_polar()))
        self.source.blockSignals(True)
        self.source.clear()
        for kind, it in self._items:
            self.source.addItem(f"Polar sweep: {it.geometry_name or 'current'}" if kind == "polar"
                                else f"Measured: {it.name}")
        self.source.blockSignals(False)
        self._on_source(0)

    def _arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
        kind, it = self._items[max(self.source.currentIndex(), 0)]
        if kind == "polar":
            return it.alpha_deg, it.cl, it.cd, it.cm, it.geometry_name or "polar"
        n = len(it.alpha)
        nan = np.full(n, np.nan)
        return (it.alpha, it.cl, it.cd if it.has("cd") else np.full(n, 0.0), it.cm if it.has("cm") else nan,
                it.name)

    def _on_source(self, _i: int) -> None:
        kind, it = self._items[max(self.source.currentIndex(), 0)]
        if kind == "polar":
            # only the ground-effect inputs: a full-size wing never fits a tunnel, so its model stays as entered
            for sp, v in ((self.g_span, it.span_m), (self.g_ar, it.aspect_ratio)):
                if v and v > 0:
                    sp.blockSignals(True)
                    sp.setValue(float(v))
                    sp.blockSignals(False)
        # measured data are what tunnel corrections are for
        self.tabs.setCurrentIndex(1 if kind == "data" else self.tabs.currentIndex())
        self.recompute()

    # -- computing ----------------------------------------------------------------------------------
    def recompute(self) -> None:
        a, cl, cd, cm, _name = self._arrays()
        if self.tabs.currentIndex() == 0:
            c = cr.ground_effect(a, cl, cd, cm, self.g_ar.value(), self.g_span.value(), self.g_height.value())
        else:
            t = cr.Tunnel(self.t_width.value(), self.t_height.value(), self.t_open.isChecked(), self.t_vol.value(),
                          self.t_area.value(), self.t_span.value(), delta=self.t_delta.value(),
                          tau2=self.t_tau2.value())
            c = cr.tunnel_correct(a, cl, cd, cm, t)
        self.corrected = c
        ld0 = cl / np.where(np.abs(cd) > 1e-9, cd, np.nan)
        for (b, k), (x0, y0, x1, y1) in zip(self.curves, ((a, cl, c.alpha, c.cl), (cd, cl, c.cd, c.cl),
                                                          (a, ld0, c.alpha, c.ld), (a, cm, c.alpha, c.cm))):
            b.setData(*_finite(x0, y0))
            k.setData(*_finite(x1, y1))
        lines = list(c.notes)
        i0, i1 = int(np.nanargmax(cl)), int(np.nanargmax(c.cl))
        lines.append(f"CL,max {cl[i0]:.3f} @ {a[i0]:.1f}° → {c.cl[i1]:.3f} @ {c.alpha[i1]:.1f}°")
        ok0, ok1 = np.isfinite(ld0), np.isfinite(c.ld)
        if ok0.any() and ok1.any() and np.any(cd != 0):
            lines.append(f"best L/D {np.nanmax(ld0):.1f} → {np.nanmax(c.ld):.1f}")
        self.info.setText("\n".join(lines))

    def _pin_corrected(self) -> None:
        if self.corrected is None:
            return
        kind, it = self._items[max(self.source.currentIndex(), 0)]
        c = self.corrected
        what = "in ground effect" if self.tabs.currentIndex() == 0 else "tunnel-corrected"
        cm = np.nan_to_num(c.cm)
        if kind == "polar":
            p = dataclasses.replace(it, alpha_deg=c.alpha, cl=c.cl, cd=c.cd, cm=cm,
                                    geometry_name=f"{it.geometry_name} {what}")
        else:
            p = PolarData(c.alpha, c.cl, c.cd, cm, reynolds=it.reynolds, geometry_name=f"{it.name} {what}")
        label = f"{p.geometry_name}" + (f" (h {self.g_height.value():.2f} m)" if self.tabs.currentIndex() == 0 else "")
        self._pin(label, p)


def _finite(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    return x[m], y[m]


__all__ = ["CorrectionsDialog"]
