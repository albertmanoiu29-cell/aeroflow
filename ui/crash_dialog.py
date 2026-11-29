"""Crash reporter: an unexpected error shows what happened and packs everything support needs into one zip file
(the error, the system report and the recent log files), or opens a pre-filled GitHub issue."""

from __future__ import annotations

import datetime as _dt
import os
import traceback
import zipfile
from pathlib import Path
from types import TracebackType
from typing import Optional

from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QFileDialog, QLabel, QPlainTextEdit, QVBoxLayout

from config.settings import APP_NAME, APP_VERSION, get_paths

_showing = False


def write_crash_zip(path: str | Path, error_text: str) -> Path:
    """The crash report as a zip: error.txt, system.txt and the newest log files."""
    from utils.sysinfo import system_report

    path = Path(path)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("error.txt", f"{APP_NAME} {APP_VERSION}\n{_dt.datetime.now().isoformat()}\n\n{error_text}")
        try:
            zf.writestr("system.txt", system_report())
        except Exception as exc:  # noqa: BLE001 - the report is best effort
            zf.writestr("system.txt", f"(system report failed: {exc})")
        logs = sorted(get_paths().logs.glob("*.log*"), key=lambda p: p.stat().st_mtime, reverse=True)[:3]
        for log in logs:
            zf.write(log, f"logs/{log.name}")
    return path


class CrashDialog(QDialog):
    def __init__(self, error_text: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{APP_NAME} — unexpected error")
        self.resize(720, 480)
        self.error_text = error_text
        msg = QLabel("Something went wrong. Your work is still open: save your project if you can.\n"
                     "Saving a crash report packs the error, your system details and the recent logs into one zip "
                     "file you can attach to an e-mail or a GitHub issue (nothing is sent automatically).")
        msg.setWordWrap(True)
        box = QPlainTextEdit(error_text)
        box.setReadOnly(True)
        buttons = QDialogButtonBox()
        b_save = buttons.addButton("Save crash report…", QDialogButtonBox.ButtonRole.ActionRole)
        b_issue = buttons.addButton("Report on GitHub…", QDialogButtonBox.ButtonRole.ActionRole)
        buttons.addButton(QDialogButtonBox.StandardButton.Close)
        b_save.clicked.connect(self._save)
        b_issue.clicked.connect(self._issue)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(msg)
        lay.addWidget(box, 1)
        lay.addWidget(buttons)

    def _save(self) -> None:
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        path, _ = QFileDialog.getSaveFileName(self, "Save crash report",
                                              str(get_paths().exports / f"aeroflow-crash-{stamp}.zip"), "Zip (*.zip)")
        if path:
            write_crash_zip(path, self.error_text)

    def _issue(self) -> None:
        from ui.dialogs import open_issue_page
        from utils.sysinfo import system_report

        open_issue_page(system_report() + "\n\nError:\n" + self.error_text[-3000:])


def show_crash(exc_type: type[BaseException], exc: BaseException, tb: Optional[TracebackType]) -> None:
    """Show the crash dialog for an uncaught exception (once at a time, GUI thread only)."""
    global _showing
    app = QApplication.instance()
    # no dialog without a screen (tests, CI, batch runs): it would wait for a click forever
    if app is None or _showing or app.property("aeroflow_batch") or os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        return
    _showing = True
    try:
        CrashDialog("".join(traceback.format_exception(exc_type, exc, tb)), app.activeWindow()).exec()
    finally:
        _showing = False
