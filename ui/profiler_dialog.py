"""Performance view: time per solver step (calls, total, mean, last, worst) and the CPU / GPU load, live."""

from __future__ import annotations

import os
from collections import deque
from typing import Optional

import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QDialog, QHBoxLayout, QHeaderView, QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from config.settings import APP_NAME
from config.theme import PALETTE, mono_font
from core import profiler
from ui.cfd_panel import button
from visualization.telemetry_charts import _card, _style_plot


class ProfilerDialog(QDialog):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Performance — {APP_NAME}")
        self.resize(900, 600)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Step", "Calls", "Total (s)", "Mean (ms)", "Last (ms)", "Worst (ms)"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.load = QLabel("")
        self.load.setFont(mono_font(11))
        self.plot = pg.PlotWidget()
        _style_plot(self.plot, "seconds ago", "load (%)")
        self.plot.addLegend(offset=(-8, 8), labelTextColor=PALETTE.text_muted)
        self.c_cpu = self.plot.plot(name="CPU (this program, % of all cores)", pen=pg.mkPen(PALETTE.cyan, width=2))
        self.c_gpu = self.plot.plot(name="GPU", pen=pg.mkPen(PALETTE.warning, width=2))
        self.hist_cpu: deque = deque(maxlen=120)
        self.hist_gpu: deque = deque(maxlen=120)
        reset = button("Reset timings", "ghost", "", "Start counting again")
        reset.clicked.connect(lambda: (profiler.reset(), self.refresh()))
        row = QHBoxLayout()
        row.addWidget(self.load, 1)
        row.addWidget(reset)
        lay = QVBoxLayout(self)
        lay.addWidget(self.table, 3)
        lay.addLayout(row)
        lay.addWidget(_card("Load", self.plot), 2)
        self.cores = os.cpu_count() or 1
        profiler.cpu_percent()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(1000)
        self.refresh()

    def recompute(self) -> None:          # tool-state restore hook
        self.refresh()

    def refresh(self) -> None:
        st = profiler.stats()
        self.table.setRowCount(len(st))
        for r, s in enumerate(st):
            vals = (s.name, str(s.calls), f"{s.total:.2f}", f"{s.mean * 1e3:.1f}", f"{s.last * 1e3:.1f}", f"{s.worst * 1e3:.1f}")
            for c, val in enumerate(vals):
                item = QTableWidgetItem(val)
                if c:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(r, c, item)
        cpu = profiler.cpu_percent() / self.cores
        gpu = profiler.gpu_load()
        self.hist_cpu.append(cpu)
        self.hist_gpu.append(gpu[0] if gpu else float("nan"))
        n = len(self.hist_cpu)
        xs = list(range(-n + 1, 1))
        self.c_cpu.setData(xs, list(self.hist_cpu))
        self.c_gpu.setData(xs, list(self.hist_gpu), connect="finite")
        text = f"CPU {cpu:5.1f} % of {self.cores} cores"
        text += f"   ·   GPU {gpu[0]:.0f} %, memory {gpu[1]:.0f} / {gpu[2]:.0f} MB" if gpu else "   ·   no NVIDIA GPU load available"
        if not st:
            text += "\nNo solver calls yet: run a simulation or open a tool."
        self.load.setText(text)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.timer.stop()
        super().closeEvent(event)
