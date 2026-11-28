"""Animation export of any window: a lab, a tool, the 3-D view or the charts, recorded from the screen as MP4 or GIF,
opened by a title card (title, subtitle, logo, date) that cross-fades into the recording.

Frames are grabbed from the screen at the widget's place (so OpenGL views are included) on a timer and streamed to
the encoder, so the memory stays constant whatever the length.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QObject, QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QWidget


def qimage_to_rgb(img: QImage) -> np.ndarray:
    img = img.convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    buf = np.frombuffer(img.constBits(), dtype=np.uint8, count=bpl * h).reshape(h, bpl)
    return buf[:, :w * 3].reshape(h, w, 3).copy()


def grab_widget(w: QWidget) -> QImage:
    """The widget as shown on screen (OpenGL included); off-screen rendering as the fallback."""
    pix = QPixmap()
    scr = w.screen()
    if scr is not None and w.isVisible() and QApplication.platformName() not in ("offscreen", "minimal"):
        top = w.mapToGlobal(QPoint(0, 0))
        sg = scr.geometry()
        pix = scr.grabWindow(0, top.x() - sg.x(), top.y() - sg.y(), w.width(), w.height())
    if pix.isNull():
        pix = w.grab()
    return pix.toImage()


def title_card(width: int, height: int, title: str, subtitle: str = "", accent: str = "#3B82F6") -> np.ndarray:
    img = QImage(width, height, QImage.Format.Format_RGB888)
    img.fill(QColor("#0B0D10"))
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    try:
        from config.theme import make_logo_pixmap

        logo = make_logo_pixmap(max(48, height // 7))
        p.drawPixmap(int(width / 2 - logo.width() / 2), int(height * 0.18), logo)
    except Exception:  # noqa: BLE001 - the card works without a logo
        pass
    f = QFont()
    f.setPixelSize(max(18, height // 14))
    f.setWeight(QFont.Weight.DemiBold)
    p.setFont(f)
    p.setPen(QColor("#F3F4F6"))
    p.drawText(QRect(0, int(height * 0.42), width, int(height * 0.16)),
               int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap), title)
    p.setPen(QColor(accent))
    p.drawRect(int(width * 0.42), int(height * 0.59), int(width * 0.16), 1)
    f.setPixelSize(max(12, height // 28))
    f.setWeight(QFont.Weight.Normal)
    p.setFont(f)
    p.setPen(QColor("#9CA3AF"))
    sub = subtitle + ("\n" if subtitle else "") + time.strftime("%d %B %Y")
    p.drawText(QRect(0, int(height * 0.62), width, int(height * 0.2)),
               int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap), sub)
    p.end()
    return qimage_to_rgb(img)


class WindowRecorder(QObject):
    """Record ``widget`` for ``seconds`` at ``fps`` into ``path`` (.mp4 or .gif)."""

    progress = Signal(float)                  # 0..1
    finished = Signal(object, str)            # (path or None, error message)

    def __init__(self, widget: QWidget, path: str | Path, seconds: float = 8.0, fps: int = 24, scale: float = 1.0,
                 title: str = "", subtitle: str = "", card_seconds: float = 2.0, parent: Optional[QObject] = None
                 ) -> None:
        super().__init__(parent)
        self.widget, self.path = widget, Path(path)
        self.gif = self.path.suffix.lower() == ".gif"
        self.fps = min(int(fps), 20) if self.gif else int(fps)
        self.seconds, self.scale = float(seconds), float(scale)
        self.title, self.subtitle, self.card_seconds = title, subtitle, float(card_seconds)
        self.frames = 0
        self._total = max(1, int(round(self.seconds * self.fps)))
        self._writer = None
        self._size: Optional[tuple[int, int]] = None
        self._first: Optional[np.ndarray] = None
        self._card: Optional[np.ndarray] = None
        self._timer = QTimer(self)
        self._timer.setInterval(int(1000 / self.fps))
        self._timer.timeout.connect(self._tick)
        self._stopped = False

    # -- frames ---------------------------------------------------------------------------------------
    def _frame(self) -> np.ndarray:
        img = grab_widget(self.widget)
        if self.scale != 1.0 or self.gif:
            limit = 960 if self.gif else 10000
            tw = min(int(img.width() * self.scale), limit)
            img = img.scaledToWidth(max(tw, 64), Qt.TransformationMode.SmoothTransformation)
        a = qimage_to_rgb(img)
        if self._size is None:
            h, w = a.shape[0] - a.shape[0] % 2, a.shape[1] - a.shape[1] % 2
            self._size = (h, w)
        h, w = self._size
        out = np.zeros((h, w, 3), np.uint8)
        hh, ww = min(h, a.shape[0]), min(w, a.shape[1])
        out[:hh, :ww] = a[:hh, :ww]
        return out

    def _write(self, frame: np.ndarray) -> None:
        self._writer.append_data(frame)

    def start(self) -> None:
        import imageio.v2 as iio

        self.path.parent.mkdir(parents=True, exist_ok=True)
        first = self._frame()
        h, w = self._size
        try:
            if self.gif:
                self._writer = iio.get_writer(str(self.path), mode="I", duration=1.0 / self.fps, loop=0)
            else:
                self._writer = iio.get_writer(str(self.path), fps=self.fps, codec="libx264", quality=8,
                                              pixelformat="yuv420p", macro_block_size=1)
        except Exception as exc:  # noqa: BLE001
            self.finished.emit(None, f"Could not open the video writer: {exc}")
            return
        if self.title.strip() and self.card_seconds > 0:
            card = title_card(w, h, self.title.strip(), self.subtitle.strip())
            for _ in range(int(self.card_seconds * self.fps)):
                self._write(card)
            self._card = card
        self._pending_fade = int(0.5 * self.fps) if self._card is not None else 0
        self._fade_i = 0
        self._emit_frame(first)
        self._timer.start()

    def _emit_frame(self, frame: np.ndarray) -> None:
        if self._pending_fade and self._fade_i < self._pending_fade:
            t = (self._fade_i + 1) / (self._pending_fade + 1)
            frame = (self._card.astype(np.float32) * (1 - t) + frame.astype(np.float32) * t).astype(np.uint8)
            self._fade_i += 1
        self._write(frame)
        self.frames += 1
        self.progress.emit(min(self.frames / self._total, 1.0))

    def _tick(self) -> None:
        if self._stopped:
            return
        try:
            self._emit_frame(self._frame())
        except RuntimeError:                 # the window was closed
            self.stop()
            return
        if self.frames >= self._total:
            self.stop()

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._timer.stop()
        err = ""
        try:
            if self._writer is not None:
                self._writer.close()
        except Exception as exc:  # noqa: BLE001
            err = str(exc)
        self.finished.emit(None if err else self.path, err)


__all__ = ["WindowRecorder", "grab_widget", "qimage_to_rgb", "title_card"]
