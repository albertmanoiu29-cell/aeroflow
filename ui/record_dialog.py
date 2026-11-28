"""Record an animation of any window (lab, tool, 3-D view, charts) as MP4 or GIF with a title card (see
:mod:`visualization.animation`)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QProgressBar, QPushButton,
    QSpinBox, QVBoxLayout, QWidget,
)

from config.settings import APP_NAME, get_paths
from visualization.animation import WindowRecorder
from ui.unit_spin import make_spin


class RecordDialog(QDialog):
    def __init__(self, sources: Callable[[], list[tuple[str, QWidget]]], notify: Callable[[str, str], None],
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Record an animation — {APP_NAME}")
        self.resize(560, 460)
        self._sources, self._notify = sources, notify
        self.source = QComboBox()
        self.seconds = make_spin(1.0, 600.0, 10.0, 0, "s", 1.0, "Length of the recording (after the title card)")
        self.fps = QSpinBox()
        self.fps.setRange(5, 60)
        self.fps.setValue(24)
        self.fps.setSuffix(" fps")
        self.fmt = QComboBox()
        self.fmt.addItem("MP4 video (H.264)", ".mp4")
        self.fmt.addItem("Animated GIF (max 20 fps, 960 px wide)", ".gif")
        self.scale = QComboBox()
        for text, v in (("Full size", 1.0), ("75 %", 0.75), ("50 %", 0.5)):
            self.scale.addItem(text, v)
        self.title = QLineEdit("")
        self.title.setPlaceholderText("Title card (empty: no card)")
        self.subtitle = QLineEdit("")
        self.subtitle.setPlaceholderText("Subtitle (optional)")
        self.card = make_spin(0.0, 10.0, 2.5, 1, "s", 0.5, "How long the title card stays before the recording")
        b_ref = QPushButton("Refresh")
        b_ref.clicked.connect(self._fill)
        srow = QHBoxLayout()
        srow.addWidget(self.source, 1)
        srow.addWidget(b_ref)
        form = QFormLayout()
        form.addRow("Window", srow)
        form.addRow("Length", self.seconds)
        form.addRow("Frame rate", self.fps)
        form.addRow("Format", self.fmt)
        form.addRow("Size", self.scale)
        form.addRow("Title", self.title)
        form.addRow("Subtitle", self.subtitle)
        form.addRow("Title card", self.card)
        self.b_rec = QPushButton("Record")
        self.b_rec.setProperty("role", "primary")
        self.b_rec.clicked.connect(self._record)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.status = QLabel("Start the lab or the motion you want to film first; this window hides while it "
                             "records. Anything covering the chosen window is recorded too.")
        self.status.setWordWrap(True)
        self.status.setProperty("role", "muted")
        self.b_open = QPushButton("Open the video")
        self.b_folder = QPushButton("Show in folder")
        for b in (self.b_open, self.b_folder):
            b.setEnabled(False)
        self.b_open.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last))))
        self.b_folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last.parent))))
        orow = QHBoxLayout()
        orow.addWidget(self.b_open)
        orow.addWidget(self.b_folder)
        root = QVBoxLayout(self)
        root.addLayout(form)
        root.addWidget(self.b_rec)
        root.addWidget(self.bar)
        root.addWidget(self.status)
        root.addLayout(orow)
        self.rec: Optional[WindowRecorder] = None
        self.last: Optional[Path] = None
        self._fill()

    def _fill(self) -> None:
        cur = self.source.currentText()
        self._items = self._sources()
        self.source.clear()
        for label, _w in self._items:
            self.source.addItem(label)
        if cur:
            self.source.setCurrentText(cur)

    def _record(self, path: str = "") -> None:
        if self.rec is not None:
            self.rec.stop()
            return
        if not self._items:
            return
        label, widget = self._items[max(self.source.currentIndex(), 0)]
        ext = self.fmt.currentData()
        if not path:
            safe = "".join(c if c.isalnum() else "_" for c in label)[:40]
            path, _ = QFileDialog.getSaveFileName(self, "Save the animation", str(get_paths().exports / f"{safe}{ext}"),
                                                  "Video (*.mp4);;GIF (*.gif)" if ext == ".mp4" else
                                                  "GIF (*.gif);;Video (*.mp4)")
        if not path:
            return
        self.rec = WindowRecorder(widget, path, self.seconds.value(), self.fps.value(), self.scale.currentData(),
                                  self.title.text(), self.subtitle.text(), self.card.value(), self)
        self.rec.progress.connect(lambda f: self.bar.setValue(int(f * 100)))
        self.rec.finished.connect(self._done)
        self.b_rec.setText("Stop")
        self.hide()
        widget.window().raise_()
        QTimer.singleShot(600, self._start)              # let this window vanish from the screen first

    def _start(self) -> None:
        if self.rec is not None:
            self.rec.start()

    def _done(self, path, err: str) -> None:
        self.rec = None
        self.b_rec.setText("Record")
        self.show()
        self.raise_()
        if path is None:
            self.status.setText(f"Recording failed: {err}")
            self._notify(f"Recording failed: {err}", "warning")
            return
        self.last = Path(path)
        for b in (self.b_open, self.b_folder):
            b.setEnabled(True)
        size = self.last.stat().st_size / 1e6 if self.last.exists() else 0.0
        self.status.setText(f"Saved {self.last.name} ({size:.1f} MB).")
        self._notify(f"Animation saved: {self.last.name}", "success")


__all__ = ["RecordDialog"]
