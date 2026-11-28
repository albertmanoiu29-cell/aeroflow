"""The scripting console: a Python prompt inside the program, with ``af`` (see :mod:`core.scripting`) to drive it,
the physics modules and NumPy. Ctrl+Enter runs; Ctrl+Up / Ctrl+Down walk the history."""

from __future__ import annotations

import contextlib
import io
import sys
import traceback
from pathlib import Path
from typing import Any, Optional

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QKeyEvent, QTextCursor
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QSplitter, QVBoxLayout, QWidget,
)

from config.settings import APP_NAME, get_paths
from config.theme import mono_font
from core import scripting

EXAMPLES = {
    "Angle-of-attack sweep, printed": (
        "af.preset('NACA 2412 Cambered Wing', span=8)\n"
        "for a in range(-2, 13, 2):\n"
        "    af.set(alpha=a, speed=50)\n"
        "    r = af.solve()\n"
        "    print(f\"α {a:3d}°  CL {r['CL']:.3f}  CD {r['CD']:.4f}  L/D {r['L/D']:.1f}\")\n"),
    "Polar and CSV": (
        "af.preset('NACA 0012 Symmetric Wing', span=6)\n"
        "p = af.polar(-4, 16, 2)\n"
        "print('CL,max', round(p.cl_max, 3), 'best L/D', round(p.ld_max, 1))\n"
        "af.export_csv('polar_0012.csv')\n"),
    "Speed study at fixed α": (
        "af.set(alpha=4)\n"
        "for v in (20, 40, 60, 80):\n"
        "    af.set(speed=v)\n"
        "    r = af.solve()\n"
        "    print(v, 'm/s  Re', f\"{r['Re']:.2e}\", ' lift', round(r['lift']), 'N')\n"),
    "Panel method directly (no window)": (
        "from core.shapes2d import naca_outline\n"
        "nodes = panel.prepare(naca_outline('4412', 200), 160)\n"
        "pol = panel.polar(nodes, np.arange(-4, 16, 1.0), 2e6)\n"
        "print('CL,max', round(pol.cl_max, 2), 'at', pol.stall_alpha, '°')\n"),
    "Entry trajectory": (
        "tr = entry.simulate(entry.PLANETS['Earth'], entry.BODIES['Blunt capsule'], entry.EntryState(7800, -1.5))\n"
        "print(tr.outcome, 'peak', round(tr.g_load.max(), 1), 'g', round(tr.q_total.max() / 1e4), 'W/cm²')\n"),
    "Flutter speed against mass ratio": (
        "for mu in (10, 20, 40, 80):\n"
        "    r = unsteady.flutter(unsteady.TypicalSection(mu=mu))\n"
        "    print(mu, round(r.flutter_speed, 3))\n"),
}


class _Writer(io.TextIOBase):
    def __init__(self, sink) -> None:
        super().__init__()
        self._sink = sink

    def write(self, s: str) -> int:
        self._sink(s)
        return len(s)


class ScriptConsole(QDialog):
    def __init__(self, window: Any, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Scripting console (Python) — {APP_NAME}")
        self.resize(980, 720)
        self.ns = scripting.namespace(window)
        self.api: scripting.AeroFlowAPI = self.ns["af"]
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        self.out.setFont(mono_font(10))
        self.out.setMaximumBlockCount(20000)
        self.inp = QPlainTextEdit()
        self.inp.setFont(mono_font(11))
        self.inp.setPlaceholderText("Python here - af.help() lists the commands. Ctrl+Enter runs.")
        self.inp.setTabStopDistance(4 * self.inp.fontMetrics().horizontalAdvance(" "))
        self.inp.installEventFilter(self)
        self.examples = QComboBox()
        self.examples.addItem("Examples…")
        self.examples.addItems(list(EXAMPLES))
        self.examples.activated.connect(self._example)
        b_run = QPushButton("Run (Ctrl+Enter)")
        b_run.setProperty("role", "primary")
        b_run.clicked.connect(self.run_input)
        self.b_stop = QPushButton("Stop")
        self.b_stop.setEnabled(False)
        self.b_stop.clicked.connect(self._stop)
        b_file = QPushButton("Run file…")
        b_file.clicked.connect(self.run_file)
        b_save = QPushButton("Save as…")
        b_save.clicked.connect(self._save)
        b_clear = QPushButton("Clear")
        b_clear.clicked.connect(self.out.clear)
        row = QHBoxLayout()
        for w in (self.examples, b_run, self.b_stop, b_file, b_save, b_clear):
            row.addWidget(w)
        row.addStretch(1)
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.out)
        box = QWidget()
        bl = QVBoxLayout(box)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.addWidget(self.inp)
        bl.addLayout(row)
        split.addWidget(box)
        split.setSizes([460, 220])
        note = QLabel("Scripts run inside the program with full access to it and to your files: run only code you "
                      "trust. Modules: " + ", ".join(m for m in scripting.MODULES if m in self.ns) + ", np, math.")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        root = QVBoxLayout(self)
        root.addWidget(split, 1)
        root.addWidget(note)
        self.history: list[str] = []
        self._hist_i = 0
        self._running = False
        self._print(f"{APP_NAME} scripting console. Try:  af.help()   or pick an example.\n")

    # -- input ------------------------------------------------------------------------------------------------
    def eventFilter(self, obj: QObject, ev: QEvent) -> bool:  # noqa: N802
        if obj is self.inp and ev.type() == QEvent.Type.KeyPress:
            k: QKeyEvent = ev
            ctrl = bool(k.modifiers() & Qt.KeyboardModifier.ControlModifier)
            if ctrl and k.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.run_input()
                return True
            if ctrl and k.key() == Qt.Key.Key_Up and self.history:
                self._hist_i = max(self._hist_i - 1, 0)
                self.inp.setPlainText(self.history[self._hist_i])
                return True
            if ctrl and k.key() == Qt.Key.Key_Down and self.history:
                self._hist_i = min(self._hist_i + 1, len(self.history))
                self.inp.setPlainText(self.history[self._hist_i] if self._hist_i < len(self.history) else "")
                return True
        return False

    def _example(self, i: int) -> None:
        if i > 0:
            self.inp.setPlainText(EXAMPLES[self.examples.itemText(i)])
            self.examples.setCurrentIndex(0)

    # -- running ----------------------------------------------------------------------------------------------
    def _print(self, s: str) -> None:
        cur = self.out.textCursor()
        cur.movePosition(QTextCursor.MoveOperation.End)
        cur.insertText(s)
        self.out.setTextCursor(cur)
        self.out.ensureCursorVisible()

    def run_input(self) -> None:
        src = self.inp.toPlainText()
        if not src.strip():
            return
        if not self.history or self.history[-1] != src:
            self.history.append(src)
        self._hist_i = len(self.history)
        self._print("".join((">>> " if k == 0 else "... ") + ln + "\n" for k, ln in enumerate(src.splitlines())))
        self.inp.clear()
        self.execute(src)

    def execute(self, src: str, filename: str = "<console>") -> bool:
        """Run ``src``; a lone expression has its value printed. True when it ran without an error."""
        if self._running:
            self._print("(a script is still running)\n")
            return False
        self._running = True
        self.b_stop.setEnabled(True)
        self.api._stop = False
        sink = _Writer(self._print)
        ok = True
        try:
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                try:
                    code = compile(src, filename, "eval")
                except SyntaxError:
                    exec(compile(src, filename, "exec"), self.ns)        # noqa: S102 - the user's own script
                else:
                    value = eval(code, self.ns)                          # noqa: S307
                    if value is not None:
                        self.ns["_"] = value
                        print(repr(value) if not isinstance(value, str) else value)
        except scripting.ScriptError as exc:
            ok = False
            self._print(f"stopped: {exc}\n")
        except Exception:  # noqa: BLE001 - show the user's error, keep the console alive
            ok = False
            etype, exc, tb = sys.exc_info()
            tb = tb.tb_next if tb is not None else None      # drop the console's own frame
            self._print("".join(traceback.format_exception(etype, exc, tb)))
        finally:
            self._running = False
            self.b_stop.setEnabled(False)
        return ok

    def _stop(self) -> None:
        self.api._stop = True

    def run_file(self, path: str = "") -> None:
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Run a script", str(get_paths().root), "Python (*.py)")
        if not path:
            return
        src = Path(path).read_text(encoding="utf-8")
        self._print(f">>> # running {Path(path).name}\n")
        self.execute(src, str(path))

    def _save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save script", str(get_paths().root / "script.py"), "Python (*.py)")
        if path:
            text = self.inp.toPlainText() or (self.history[-1] if self.history else "")
            Path(path).write_text(text, encoding="utf-8")


__all__ = ["ScriptConsole", "EXAMPLES"]
