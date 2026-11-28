"""Share results on the local network: pick reports, PDFs, CSVs, images or videos and give others a link they open
in any browser on the same network (see :mod:`core.share_server`)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout,
    QWidget,
)

from config.settings import APP_NAME, get_paths
from config.theme import mono_font
from core.share_server import ShareServer

SHAREABLE = {".html", ".pdf", ".csv", ".png", ".jpg", ".jpeg", ".gif", ".mp4", ".vtm", ".vtu", ".vtp", ".stl",
             ".dat", ".json", ".txt", ".aeroflow", ".zip"}


class ShareDialog(QDialog):
    def __init__(self, server: ShareServer, make_report: Optional[Callable[[], None]] = None,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Share on the local network — {APP_NAME}")
        self.resize(720, 620)
        self.server = server
        self.title = QLineEdit(server.title)
        self.title.setToolTip("Heading of the share page")
        self.notes = QLineEdit(server.notes)
        self.notes.setPlaceholderText("A short note for the people you share with (optional)")
        self.list = QListWidget()
        b_add = QPushButton("Add files…")
        b_add.clicked.connect(self._add_files)
        b_rep = QPushButton("Make a combined report…")
        b_rep.setToolTip("Build a report (HTML + PDF) now; it appears in the list")
        b_rep.clicked.connect(lambda: (make_report(), self._fill()) if make_report else None)
        b_rep.setEnabled(make_report is not None)
        b_ref = QPushButton("Refresh")
        b_ref.clicked.connect(self._fill)
        row = QHBoxLayout()
        row.addWidget(b_add)
        row.addWidget(b_rep)
        row.addStretch(1)
        row.addWidget(b_ref)
        self.b_share = QPushButton()
        self.b_share.setProperty("role", "primary")
        self.b_share.clicked.connect(self._toggle)
        self.link = QLineEdit()
        self.link.setReadOnly(True)
        self.link.setFont(mono_font(11))
        self.b_copy = QPushButton("Copy link")
        self.b_copy.clicked.connect(lambda: QGuiApplication.clipboard().setText(self.link.text()))
        self.b_open = QPushButton("Open")
        self.b_open.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(self.server.local_url())))
        self.b_new = QPushButton("New link")
        self.b_new.setToolTip("Make a new link: whoever has the old one can no longer open the files")
        self.b_new.clicked.connect(self._new_link)
        lrow = QHBoxLayout()
        lrow.addWidget(self.link, 1)
        for b in (self.b_copy, self.b_open, self.b_new):
            lrow.addWidget(b)
        self.status = QLabel("")
        self.status.setProperty("role", "muted")
        self.status.setWordWrap(True)
        note = QLabel("Only the ticked files are offered, read-only, to people on the same network who have the "
                      "link. Nothing is uploaded anywhere. Windows may ask once whether AeroFlow Studio may accept "
                      "connections on private networks: allow it for sharing to work. Sharing stops when you press "
                      "Stop or close the program.")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        root = QVBoxLayout(self)
        root.addWidget(QLabel("Page title"))
        root.addWidget(self.title)
        root.addWidget(self.notes)
        root.addWidget(QLabel("Files (newest first; tick what to share)"))
        root.addWidget(self.list, 1)
        root.addLayout(row)
        root.addWidget(self.b_share)
        root.addLayout(lrow)
        root.addWidget(self.status)
        root.addWidget(note)
        self._extra: list[Path] = []
        self.list.itemChanged.connect(lambda _i: self._apply())
        self.title.editingFinished.connect(self._apply)
        self.notes.editingFinished.connect(self._apply)
        self._timer = QTimer(self)
        self._timer.setInterval(2000)
        self._timer.timeout.connect(self._update_status)
        self._timer.start()
        self._fill()
        self._sync()

    def _candidates(self) -> list[Path]:
        root = get_paths().exports
        found = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SHAREABLE] if root.exists() else []
        found += [p for p in self._extra if p.is_file()]
        uniq = {p.resolve(): p for p in found}
        return sorted(uniq.values(), key=lambda p: p.stat().st_mtime, reverse=True)[:200]

    def _fill(self) -> None:
        shared = {p for p in self.server.files.values()}
        self.list.blockSignals(True)
        self.list.clear()
        for p in self._candidates():
            it = QListWidgetItem(f"{p.name}    ({p.parent.name})")
            it.setData(Qt.ItemDataRole.UserRole, str(p))
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if p.resolve() in shared else Qt.CheckState.Unchecked)
            it.setToolTip(str(p))
            self.list.addItem(it)
        self.list.blockSignals(False)

    def _add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Files to share", str(get_paths().exports))
        for p in paths:
            self._extra.append(Path(p))
        self._fill()
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.data(Qt.ItemDataRole.UserRole) in paths:
                it.setCheckState(Qt.CheckState.Checked)

    def chosen(self) -> list[Path]:
        return [Path(self.list.item(i).data(Qt.ItemDataRole.UserRole)) for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.CheckState.Checked]

    def _apply(self) -> None:
        self.server.title = self.title.text().strip() or "AeroFlow Studio"
        self.server.notes = self.notes.text().strip()
        self.server.set_files(self.chosen())
        self._update_status()

    def _toggle(self) -> None:
        if self.server.running:
            self.server.stop()
        else:
            self._apply()
            try:
                self.server.start()
            except OSError as exc:
                self.status.setText(f"Could not start sharing: {exc}")
                return
        self._sync()

    def _new_link(self) -> None:
        self.server.new_token()
        self._sync()

    def _sync(self) -> None:
        on = self.server.running
        self.b_share.setText("Stop sharing" if on else "Start sharing")
        self.link.setText(self.server.url if on else "")
        for b in (self.b_copy, self.b_open, self.b_new):
            b.setEnabled(on)
        self._update_status()

    def _update_status(self) -> None:
        if not self.server.running:
            self.status.setText("Not sharing.")
            return
        n = len(self.server.files)
        self.status.setText(f"Sharing {n} file{'s' if n != 1 else ''} · {self.server.hits} downloads and page views "
                            "so far. Anyone on your network with the link can open the page.")


__all__ = ["ShareDialog"]
