"""Update check UI: background checker, the "update available" dialog and the in-app installer download."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QObject, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QProgressBar, QPushButton, QTextBrowser, QVBoxLayout, QWidget,
)

from config.settings import APP_NAME, APP_VERSION
from config.theme import make_logo_pixmap
from core import updates
from core.updates import ReleaseInfo, UpdateError


class UpdateChecker(QObject):
    """Runs :func:`core.updates.latest_release` on a worker thread; results arrive on the GUI thread."""

    finished = Signal(object, str)          # (ReleaseInfo or None, error message or "")

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._busy = False

    @property
    def busy(self) -> bool:
        return self._busy

    def start(self) -> None:
        if self._busy:
            return
        self._busy = True

        def run() -> None:
            try:
                info, err = updates.latest_release(), ""
            except UpdateError as exc:
                info, err = None, str(exc)
            except Exception as exc:  # noqa: BLE001 - never crash the app over an update check
                info, err = None, f"Unexpected error: {exc}"
            self._busy = False
            self.finished.emit(info, err)

        threading.Thread(target=run, name="aeroflow-update-check", daemon=True).start()


class _Downloader(QObject):
    progress = Signal(int, int)
    done = Signal(str, str)                 # (installer path or "", error or "")


class UpdateDialog(QDialog):
    """Shows the new version and its notes; downloads and starts the installer on request."""

    install_started = Signal()              # the installer is running: the app should quit

    def __init__(self, info: ReleaseInfo, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.info = info
        self.setWindowTitle(f"{APP_NAME} — Update available")
        self.setMinimumSize(560, 460)
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        head = QHBoxLayout()
        logo = QLabel()
        logo.setPixmap(make_logo_pixmap(48))
        head.addWidget(logo)
        title = QLabel(f"{APP_NAME} {info.version} is available")
        title.setProperty("role", "title")
        sub = QLabel(f"You have version {APP_VERSION}. Your cases, exports and settings are kept.")
        sub.setProperty("role", "muted")
        col = QVBoxLayout()
        col.addWidget(title)
        col.addWidget(sub)
        head.addLayout(col, 1)
        root.addLayout(head)
        notes = QTextBrowser()
        notes.setOpenExternalLinks(True)
        notes.setMarkdown(info.notes or "_No release notes._")
        root.addWidget(notes, 1)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.hide()
        self.status = QLabel("")
        self.status.setProperty("role", "muted")
        self.status.setWordWrap(True)
        root.addWidget(self.bar)
        root.addWidget(self.status)
        buttons = QDialogButtonBox()
        from config.portable import is_portable

        self._portable = is_portable()
        can_install = sys.platform == "win32" and bool(info.installer_url) and not self._portable
        self.btn_install = QPushButton("Update now")
        self.btn_install.setToolTip("Downloads the new version, checks it, installs it in the background and "
                                    "restarts AeroFlow Studio - no questions asked")
        if self._portable:                    # a portable copy is replaced by the new zip, not installed over
            self.btn_zip = QPushButton("Download the portable version")
            self.btn_zip.setToolTip("Unzip it next to this one and copy your 'data' folder across")
            self.btn_zip.setProperty("role", "primary")
            self.btn_zip.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(info.portable_url or info.page_url)))
        self.btn_install.setProperty("role", "primary")
        self.btn_install.setVisible(can_install)
        self.btn_page = QPushButton("Open release page")
        self.btn_later = QPushButton("Later")
        buttons.addButton(self.btn_install, QDialogButtonBox.ButtonRole.AcceptRole)
        if self._portable:
            buttons.addButton(self.btn_zip, QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(self.btn_page, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.addButton(self.btn_later, QDialogButtonBox.ButtonRole.RejectRole)
        root.addWidget(buttons)
        self.btn_install.clicked.connect(self._download)
        self.btn_page.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(info.page_url)))
        self.btn_later.clicked.connect(self._cancel_or_close)
        self._cancel = threading.Event()
        self._dl: Optional[_Downloader] = None

    def _cancel_or_close(self) -> None:
        if self._dl is not None:
            self._cancel.set()
        else:
            self.reject()

    def _download(self) -> None:
        self.btn_install.setEnabled(False)
        self.btn_later.setText("Cancel")
        self.bar.show()
        self.status.setText("Downloading the installer…")
        self._cancel.clear()
        dl = _Downloader(self)
        dl.progress.connect(self._on_progress)
        dl.done.connect(self._on_done)
        self._dl = dl
        dest = Path(tempfile.gettempdir()) / "aeroflow_update"

        def run() -> None:
            try:
                path = updates.download(self.info, dest, progress=lambda d, t: dl.progress.emit(d, t),
                                        cancelled=self._cancel.is_set)
                dl.done.emit(str(path), "")
            except UpdateError as exc:
                dl.done.emit("", str(exc))
            except Exception as exc:  # noqa: BLE001
                dl.done.emit("", f"Unexpected error: {exc}")

        threading.Thread(target=run, name="aeroflow-update-download", daemon=True).start()

    def _on_progress(self, done: int, total: int) -> None:
        if total > 0:
            self.bar.setValue(int(1000 * done / total))
            self.status.setText(f"Downloading the installer… {done / 1e6:.1f} of {total / 1e6:.1f} MB")

    def _on_done(self, path: str, error: str) -> None:
        self._dl = None
        self.btn_later.setText("Later")
        if error:
            self.bar.hide()
            self.btn_install.setEnabled(True)
            self.status.setText(error)
            return
        self.bar.setValue(1000)
        self.status.setText("Installing - AeroFlow Studio closes now and restarts by itself when the update is "
                            "done (a progress window shows the installation).")
        try:
            flags = 0
            if sys.platform == "win32":
                flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
            # One click: /SILENT installs into the same folder with only a progress window, /SUPPRESSMSGBOXES
            # answers prompts with their defaults, /CLOSEAPPLICATIONS closes anything still holding the old
            # files; the installer starts the new version itself when it is run silently.
            subprocess.Popen([path, "/SILENT", "/SUPPRESSMSGBOXES", "/NOCANCEL", "/CLOSEAPPLICATIONS"],  # noqa: S603
                             creationflags=flags, close_fds=True, cwd=os.path.dirname(path))
        except OSError as exc:
            self.btn_install.setEnabled(True)
            self.status.setText(f"Could not start the installer: {exc}. It was saved to {path}.")
            return
        self.install_started.emit()
        self.accept()
