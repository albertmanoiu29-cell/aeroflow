"""Run an OpenFOAM case on another computer over SSH (see :mod:`core.remote_run`)."""

from __future__ import annotations

import threading
from typing import Optional

from PySide6.QtCore import QObject, QSettings, Signal
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QSpinBox, QVBoxLayout, QWidget,
)

from config.settings import APP_NAME, ORG_NAME, get_paths
from core import remote_run as rr
from ui.cfd_panel import button


class _Bridge(QObject):
    line = Signal(str)
    done = Signal(bool, str)


class RemoteRunDialog(QDialog):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Run on another computer (SSH) — {APP_NAME}")
        self.resize(820, 600)
        st = QSettings(ORG_NAME, APP_NAME)
        self.host = QLineEdit(str(st.value("remote/host", "")))
        self.host.setPlaceholderText("workstation.lab.example or 192.168.1.20")
        self.user = QLineEdit(str(st.value("remote/user", "")))
        self.port = QSpinBox()
        self.port.setRange(1, 65535)
        self.port.setValue(int(st.value("remote/port", 22)))
        self.rdir = QLineEdit(str(st.value("remote/dir", "aeroflow_cases")))
        self.env = QLineEdit(str(st.value("remote/env", "")))
        self.env.setPlaceholderText("source /opt/openfoam12/etc/bashrc")
        self.key = QLineEdit(str(st.value("remote/key", "")))
        self.key.setPlaceholderText("optional: private key file (default keys are used otherwise)")
        self.case = QLineEdit(self._latest_case())
        pick = button("…", "ghost", "", "Choose the case folder")
        pick.clicked.connect(self._pick)
        row = QHBoxLayout()
        row.addWidget(self.case, 1)
        row.addWidget(pick)
        form = QFormLayout()
        form.addRow("Computer", self.host)
        form.addRow("User", self.user)
        form.addRow("SSH port", self.port)
        form.addRow("Folder there", self.rdir)
        form.addRow("OpenFOAM environment", self.env)
        form.addRow("Key file", self.key)
        form.addRow("Case folder here", row)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.b_test = button("Test connection", "ghost", "", "Log in and look for blockMesh")
        self.b_run = button("Send, run and fetch results", "primary", "", "Copy the case, run Allrun there, copy back")
        self.b_cancel = button("Cancel", "ghost", "", "Stop the copy or the run")
        self.b_view = button("View the flow field", "ghost", "", "Open the case's VTK output in a 3-D window")
        self.b_cancel.setEnabled(False)
        self.b_test.clicked.connect(lambda: self._start(test=True))
        self.b_run.clicked.connect(lambda: self._start(test=False))
        self.b_cancel.clicked.connect(lambda: self._cancel.set())
        self.b_view.clicked.connect(self._view)
        self._cancel = threading.Event()
        buttons = QHBoxLayout()
        buttons.addWidget(self.b_test)
        buttons.addWidget(self.b_run)
        buttons.addWidget(self.b_cancel)
        buttons.addWidget(self.b_view)
        buttons.addStretch(1)
        note = QLabel("Uses the OpenSSH client with key login (no passwords are asked or stored): create a key with "
                      "ssh-keygen and copy it to the computer with ssh-copy-id first. After the run the force coefficients are shown here and the "
                      "whole case (mesh, fields, VTK) is back in the case folder.")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addLayout(buttons)
        lay.addWidget(self.log, 1)
        lay.addWidget(note)
        self._bridge = _Bridge()
        self._bridge.line.connect(self.log.appendPlainText)
        self._bridge.done.connect(self._finished)

    def recompute(self) -> None:          # tool-state restore hook
        pass

    @staticmethod
    def _latest_case() -> str:
        cases = sorted((p for p in get_paths().cases.glob("*") if (p / "system" / "controlDict").is_file()),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        return str(cases[0]) if cases else ""

    def _pick(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "OpenFOAM case folder", self.case.text() or str(get_paths().cases))
        if d:
            self.case.setText(d)

    def _host(self) -> rr.RemoteHost:
        st = QSettings(ORG_NAME, APP_NAME)
        for k, w in (("host", self.host), ("user", self.user), ("dir", self.rdir), ("env", self.env), ("key", self.key)):
            st.setValue(f"remote/{k}", w.text().strip())
        st.setValue("remote/port", self.port.value())
        return rr.RemoteHost(self.host.text().strip(), self.user.text().strip(), self.port.value(),
                             self.rdir.text().strip() or "aeroflow_cases", self.env.text().strip(), self.key.text().strip())

    def _start(self, test: bool) -> None:
        h = self._host()
        if not h.host:
            self.log.appendPlainText("Enter the computer's name or address first.")
            return
        case = self.case.text().strip()
        self.b_test.setEnabled(False)
        self.b_run.setEnabled(False)
        self.b_cancel.setEnabled(True)
        self._cancel.clear()

        def work() -> None:
            try:
                if test:
                    out = rr.test_connection(h, self._bridge.line.emit)
                    self._bridge.done.emit(True, "Connected: " + out.replace("\n", " · "))
                else:
                    rr.run_case(case, h, self._bridge.line.emit, cancel=self._cancel)
                    from pathlib import Path

                    from core.openfoam_bridge import read_force_coefficients

                    try:
                        coeffs = read_force_coefficients(Path(case))
                        self._bridge.line.emit("Force coefficients: " + ", ".join(f"{k} {v:.4f}" for k, v in coeffs.items()))
                    except Exception as exc:  # noqa: BLE001 - the copy worked; the coefficients are a bonus
                        self._bridge.line.emit(f"(no force coefficients read: {exc})")
                    self._bridge.done.emit(True, "Finished: the results are in " + case + " (open case.foam in ParaView "
                                           "for the flow field)")
            except Exception as exc:  # noqa: BLE001 - report every failure in the log
                self._bridge.done.emit(False, str(exc))

        threading.Thread(target=work, name="remote-run", daemon=True).start()

    def _finished(self, ok: bool, text: str) -> None:
        self.log.appendPlainText(("✔ " if ok else "✖ ") + text)
        self.b_test.setEnabled(True)
        self.b_run.setEnabled(True)
        self.b_cancel.setEnabled(False)

    def _view(self) -> None:
        """The case's foamToVTK output (pressure on the internal field) in a separate 3-D window."""
        from pathlib import Path

        from core.openfoam_bridge import find_vtk_output

        path = find_vtk_output(Path(self.case.text().strip()))
        if path is None:
            self.log.appendPlainText("No VTK output in that case folder yet (the run writes it at the end).")
            return
        import pyvista as pv
        from pyvistaqt import BackgroundPlotter

        mesh = pv.read(str(path))
        if isinstance(mesh, pv.MultiBlock):
            mesh = mesh.combine()
        field = next((f for f in ("p", "U", "p_rgh") if f in mesh.array_names), None)
        self._plotter = BackgroundPlotter(title=f"{path.parent.parent.name} — flow field")
        self._plotter.add_mesh(mesh.slice(normal="z") if mesh.n_cells > 200_000 else mesh, scalars=field,
                               cmap="coolwarm", show_edges=False)
        self._plotter.add_axes()
        self.log.appendPlainText(f"Showing {path.name}" + (f", coloured by {field}" if field else ""))
