"""Visual design language for AeroFlow Studio.

Defines the colour palette, the complete QSS dark-mode stylesheet, generated
raster assets for toggles / checkboxes / arrows, vector-drawn icons, the app
logo, and small widget helpers (section labels, dynamic-property repolish).

Qt Style Sheets have no ``letter-spacing`` property, so uppercase section
headers must be created through :func:`make_section_label`.

Dynamic-property conventions used by the stylesheet
---------------------------------------------------
``role``   : "primary", "danger", "ghost", "segment" (QPushButton);
             "title", "subtitle", "muted", "section", "mono", "metric",
             "metric-caption", "unit", "badge" (QLabel);
             "camera" (QToolButton); "divider" (QFrame)
``level``  : "success", "warning", "danger", "info" (QLabel)
``state``  : "instant", "openfoam", "unavailable" (QPushButton#EnginePill)
``toggle`` : "true" turns a QCheckBox into a pill switch
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from string import Template
from typing import Callable, Final, Optional

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor, QFont, QFontDatabase, QIcon, QImage, QLinearGradient, QPainter,
    QPainterPath, QPalette, QPen, QPixmap, QPolygonF,
)
from PySide6.QtWidgets import QApplication, QLabel, QWidget

from config.settings import get_paths


# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Palette:
    """All colours used by the application (single source of truth).

    ``cyan`` is the *accent* (the name is historical: every view refers to it); ``sky`` is its partner in
    gradients and ``indigo`` the secondary accent used for second data series."""

    bg: str = "#101216"             # window background (graphite)
    bg_deep: str = "#0B0D10"        # inputs, rail, status bar
    surface: str = "#16191E"        # cards and panels
    surface_alt: str = "#13161A"
    surface_hover: str = "#1E2229"
    border: str = "#252A31"
    border_strong: str = "#343A44"
    text: str = "#E8EAED"
    text_muted: str = "#A3AAB5"
    text_dim: str = "#6F7682"
    on_accent: str = "#FFFFFF"      # text on accent-coloured buttons
    cyan: str = "#4D8EFF"           # accent
    cyan_hi: str = "#6FA4FF"
    sky: str = "#3A7BF0"
    indigo: str = "#A08BFA"         # secondary accent / second data series
    success: str = "#3DBE84"
    warning: str = "#E8A33D"
    danger: str = "#EF5D5D"
    viewport_bottom: str = "#0E1115"
    viewport_top: str = "#222833"


#: The light theme (Appearance setting; the flow views keep their dark scientific backgrounds).
LIGHT_PALETTE: Final[Palette] = Palette(
    bg="#F4F5F7", bg_deep="#FFFFFF", surface="#FFFFFF", surface_alt="#F7F8FA", surface_hover="#ECEEF2",
    border="#E1E4EA", border_strong="#C9CED7", text="#1B1F24", text_muted="#555E6B", text_dim="#7D8592",
    on_accent="#FFFFFF", cyan="#2F6FEB", cyan_hi="#4A84F2", sky="#2560D6", indigo="#6E59E0", success="#1E9E63",
    warning="#C47A12", danger="#D93F3F", viewport_bottom="#C9D1DC", viewport_top="#F3F5F8")

#: Accent colours the user can choose (Preferences): (dark-theme shade, light-theme shade).
ACCENTS: Final[dict[str, tuple[str, str]]] = {
    "Blue": ("#4D8EFF", "#2F6FEB"),
    "Teal": ("#2EC4B0", "#0E9584"),
    "Violet": ("#9A86FA", "#6A53DE"),
    "Amber": ("#F2A541", "#C27612"),
    "Cyan": ("#22C7E8", "#0A8FB0"),
}


def _settings_value(key: str, default):
    try:
        from PySide6.QtCore import QSettings

        from config.settings import APP_NAME, ORG_NAME

        return QSettings(ORG_NAME, APP_NAME).value(key, default)
    except Exception:  # noqa: BLE001 - settings unreadable: defaults
        return default


def system_theme() -> str:
    """The operating system's light / dark preference ("dark" when it cannot be read)."""
    try:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QGuiApplication

        if QGuiApplication.instance() is not None:
            scheme = QGuiApplication.styleHints().colorScheme()
            if scheme == Qt.ColorScheme.Light:
                return "light"
            if scheme == Qt.ColorScheme.Dark:
                return "dark"
    except Exception:  # noqa: BLE001 - older Qt or no application yet
        pass
    import sys

    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                                r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as k:
                return "light" if int(winreg.QueryValueEx(k, "AppsUseLightTheme")[0]) else "dark"
        except OSError:
            pass
    return "dark"


def appearance() -> tuple[str, float]:
    """The theme to use ("dark" / "light"; a saved "system" follows the operating system) and the interface
    scale (1.0 = 100 %); read before the UI is built."""
    try:
        theme = str(_settings_value("ui/theme", "dark") or "dark").lower()
        scale = float(_settings_value("ui/scale", 1.0) or 1.0)
        if theme == "system":
            theme = system_theme()
        return ("light" if theme == "light" else "dark"), min(max(scale, 0.75), 2.0)
    except Exception:  # noqa: BLE001
        return "dark", 1.0


def accent_name() -> str:
    """The saved accent colour (a key of :data:`ACCENTS`)."""
    name = str(_settings_value("ui/accent", "Blue") or "Blue")
    return name if name in ACCENTS else "Blue"


def _with_accent(base: Palette, light: bool, name: str) -> Palette:
    from dataclasses import replace as _replace

    a = ACCENTS.get(name, ACCENTS["Blue"])[1 if light else 0]

    def mix(c1: str, c2: str, t: float) -> str:
        x, y = c1.lstrip("#"), c2.lstrip("#")
        v = [int(x[i:i + 2], 16) + (int(y[i:i + 2], 16) - int(x[i:i + 2], 16)) * t for i in (0, 2, 4)]
        return "#{:02X}{:02X}{:02X}".format(*(int(round(k)) for k in v))

    return _replace(base, cyan=a, cyan_hi=mix(a, "#FFFFFF", 0.22), sky=mix(a, "#000000", 0.12))


# --- Accessibility (Preferences ▸ Accessibility; read before the UI is built) -------------------------------
COLOUR_VISION_MODES = ("Standard colours", "Colour-blind safe (Okabe-Ito)", "High contrast")
TEXT_SIZES = ((1.0, "Normal"), (1.15, "Large"), (1.3, "Larger"), (1.5, "Largest"))


def accessibility() -> dict:
    """Saved accessibility settings: colour vision mode, text scale and the strong focus outline."""
    try:
        mode = str(_settings_value("ui/colour_vision", COLOUR_VISION_MODES[0]))
        text = float(_settings_value("ui/text_scale", 1.0) or 1.0)
        ring = _settings_value("ui/focus_ring", True)
        ring = ring if isinstance(ring, bool) else str(ring).lower() not in ("false", "0")
        return {"colour_vision": mode if mode in COLOUR_VISION_MODES else COLOUR_VISION_MODES[0],
                "text_scale": min(max(text, 0.9), 2.0), "focus_ring": ring}
    except Exception:  # noqa: BLE001
        return {"colour_vision": COLOUR_VISION_MODES[0], "text_scale": 1.0, "focus_ring": True}


def _with_access(base: Palette, light: bool, mode: str) -> Palette:
    """Colour-blind-safe series and status colours (Okabe & Ito), or a high-contrast palette."""
    from dataclasses import replace as _replace

    if mode == COLOUR_VISION_MODES[1]:
        if light:
            return _replace(base, cyan="#0072B2", cyan_hi="#2A8BC6", sky="#00639C", indigo="#CC79A7",
                            success="#009E73", warning="#B8860B", danger="#D55E00")
        return _replace(base, cyan="#56B4E9", cyan_hi="#7CC6EF", sky="#3FA2DB", indigo="#CC79A7",
                        success="#2EC49A", warning="#F0E442", danger="#E69F00", on_accent="#0B0D10")
    if mode == COLOUR_VISION_MODES[2]:
        if light:
            return _replace(base, text="#000000", text_muted="#2B2F36", text_dim="#41464F", border="#8A919C",
                            border_strong="#5C636E", bg_deep="#FFFFFF")
        return _replace(base, text="#FFFFFF", text_muted="#D6DAE0", text_dim="#B3B9C2", border="#4A515C",
                        border_strong="#7A828E", bg="#000000", bg_deep="#000000", surface="#0C0E11",
                        surface_alt="#0A0B0E")
    return base


IS_LIGHT: Final[bool] = appearance()[0] == "light"
ACCENT: Final[str] = accent_name()
ACCESS: Final[dict] = accessibility()
PALETTE: Final[Palette] = _with_access(_with_accent(LIGHT_PALETTE if IS_LIGHT else Palette(), IS_LIGHT, ACCENT),
                                       IS_LIGHT, ACCESS["colour_vision"])
#: Colour-blind-safe mode: perceptually uniform maps that stay readable with any colour vision.
CVD_SAFE: Final[bool] = ACCESS["colour_vision"] == COLOUR_VISION_MODES[1]
SEQUENTIAL_CMAP: Final[str] = "cividis" if CVD_SAFE else "turbo"

# --- Viewport / scene colours ---------------------------------------------
CFD_BACKGROUND_BOTTOM: Final[str] = PALETTE.viewport_bottom
CFD_BACKGROUND_TOP: Final[str] = PALETTE.viewport_top

#: Colours for console log levels (keyed by level name).
LOG_LEVEL_COLORS: Final[dict[str, str]] = {
    "DEBUG": PALETTE.text_dim, "INFO": PALETTE.text, "SUCCESS": PALETTE.success,
    "WARNING": PALETTE.warning, "ERROR": PALETTE.danger, "CRITICAL": PALETTE.danger,
}

_LEVEL_COLORS: Final[dict[str, str]] = {
    "success": PALETTE.success, "warning": PALETTE.warning, "danger": PALETTE.danger,
    "info": PALETTE.cyan, "muted": PALETTE.text_muted,
}


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------
def hex_to_rgb(color: str) -> tuple[int, int, int]:
    """Convert ``#RGB`` / ``#RRGGBB`` to an ``(r, g, b)`` tuple of 0-255 ints."""
    c = color.strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    if len(c) != 6:
        raise ValueError(f"Invalid hex colour: {color!r}")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def hex_to_rgb01(color: str) -> tuple[float, float, float]:
    """Convert a hex colour to an ``(r, g, b)`` tuple of 0-1 floats (for VTK/PyVista)."""
    r, g, b = hex_to_rgb(color)
    return r / 255.0, g / 255.0, b / 255.0


def rgba(color: str, alpha: float) -> str:
    """Return a QSS ``rgba(r, g, b, a)`` string (alpha in 0-1, emitted as 0-255)."""
    r, g, b = hex_to_rgb(color)
    a = int(round(min(max(alpha, 0.0), 1.0) * 255))
    return f"rgba({r}, {g}, {b}, {a})"


def qcolor(color: str, alpha: float = 1.0) -> QColor:
    """Build a :class:`QColor` from a hex string and 0-1 alpha."""
    r, g, b = hex_to_rgb(color)
    return QColor(r, g, b, int(round(min(max(alpha, 0.0), 1.0) * 255)))


def lerp_color(c1: str, c2: str, t: float) -> str:
    """Linearly interpolate between two hex colours (``t`` clamped to 0-1)."""
    t = min(max(t, 0.0), 1.0)
    a, b = hex_to_rgb(c1), hex_to_rgb(c2)
    return "#{:02X}{:02X}{:02X}".format(*(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3)))


def status_color(level: str) -> str:
    """Map a semantic level ("success", "warning", "danger", "info", "muted") to a hex colour."""
    return _LEVEL_COLORS.get(level, PALETTE.text_muted)


# ---------------------------------------------------------------------------
# Fonts
# ---------------------------------------------------------------------------
UI_FONT_CANDIDATES: Final[tuple[str, ...]] = (
    "Inter", "Segoe UI Variable Text", "Segoe UI", "SF Pro Text", "SF Pro Display", ".AppleSystemUIFont", "Helvetica Neue",
    "Roboto", "Ubuntu", "Arial",
)
MONO_FONT_CANDIDATES: Final[tuple[str, ...]] = (
    "JetBrains Mono", "Consolas", "SF Mono", "Menlo", "DejaVu Sans Mono", "Courier New",
)


def _resolve_family(candidates: tuple[str, ...]) -> str:
    """Return the first installed family from ``candidates`` (else the last one)."""
    installed = set(QFontDatabase.families())
    for name in candidates:
        if name in installed:
            return name
    return candidates[-1]


def _font_stack(candidates: tuple[str, ...], generic: str) -> str:
    """Build a CSS font-family list with a generic fallback."""
    return ", ".join(f'"{c}"' for c in candidates) + f", {generic}"


def ui_font(pixel_size: int = 13, bold: bool = False) -> QFont:
    """Return the UI font (Inter / Segoe UI / SF Pro with fallbacks)."""
    font = QFont(_resolve_family(UI_FONT_CANDIDATES))
    font.setPixelSize(pixel_size)
    font.setBold(bold)
    return font


def mono_font(pixel_size: int = 12, bold: bool = False) -> QFont:
    """Return the fixed-pitch font for numeric readouts so digits never jitter."""
    font = QFont(_resolve_family(MONO_FONT_CANDIDATES))
    font.setStyleHint(QFont.StyleHint.Monospace)
    font.setFixedPitch(True)
    font.setPixelSize(pixel_size)
    font.setBold(bold)
    return font


# ---------------------------------------------------------------------------
# Widget helpers
# ---------------------------------------------------------------------------
def repolish(widget: QWidget) -> None:
    """Re-evaluate the stylesheet after a dynamic property changed."""
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def set_property(widget: QWidget, name: str, value: object) -> None:
    """Set a dynamic property and repolish only when the value actually changed."""
    if widget.property(name) != value:
        widget.setProperty(name, value)
        repolish(widget)


def make_section_label(text: str) -> QLabel:
    """Create an uppercase, letter-spaced, muted section header label."""
    label = QLabel(text.upper())
    label.setProperty("role", "section")
    font = label.font()
    font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.4)
    label.setFont(font)
    return label


# ---------------------------------------------------------------------------
# Generated raster assets (toggle switch, checkbox, radio, arrows)
# ---------------------------------------------------------------------------
def _save_asset(directory: Path, name: str, width: int, height: int,
                draw: Callable[[QPainter], None]) -> str:
    """Render ``draw`` at 1x and 2x (``name@2x.png``) and return the 1x posix path."""
    for scale, suffix in ((1, ""), (2, "@2x")):
        image = QImage(width * scale, height * scale, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(scale, scale)
        draw(painter)
        painter.end()
        image.save(str(directory / f"{name}{suffix}.png"))
    return (directory / f"{name}.png").as_posix()


def generate_assets() -> dict[str, str]:
    """Create the PNG assets referenced by the stylesheet and return ``{key: path}``."""
    directory = get_paths().cache / "theme_assets"
    directory.mkdir(parents=True, exist_ok=True)
    p = PALETTE
    assets: dict[str, str] = {}

    def toggle(on: bool) -> Callable[[QPainter], None]:
        def draw(painter: QPainter) -> None:
            w, h = 34.0, 20.0
            track = QRectF(1, 1, w - 2, h - 2)
            if on:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(qcolor(p.cyan))
            else:
                painter.setPen(QPen(qcolor(p.border_strong), 1.2))
                painter.setBrush(qcolor(p.surface_hover))
            painter.drawRoundedRect(track, (h - 2) / 2, (h - 2) / 2)
            d = h - 8.0
            x = w - 4.0 - d if on else 4.0
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(qcolor("#FFFFFF") if on else qcolor(p.text_muted))
            painter.drawEllipse(QRectF(x, 4.0, d, d))
        return draw

    def checkbox(on: bool) -> Callable[[QPainter], None]:
        def draw(painter: QPainter) -> None:
            rect = QRectF(1, 1, 14, 14)
            if on:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(qcolor(p.cyan))
                painter.drawRoundedRect(rect, 4, 4)
                pen = QPen(qcolor(p.on_accent), 2.0)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPolyline(QPolygonF([QPointF(4.2, 8.2), QPointF(6.9, 10.9), QPointF(11.8, 5.2)]))
            else:
                painter.setPen(QPen(qcolor(p.border_strong), 1.2))
                painter.setBrush(qcolor(p.bg_deep))
                painter.drawRoundedRect(rect, 4, 4)
        return draw

    def radio(on: bool) -> Callable[[QPainter], None]:
        def draw(painter: QPainter) -> None:
            painter.setPen(QPen(qcolor(p.cyan if on else p.border_strong), 1.4))
            painter.setBrush(qcolor(p.bg_deep))
            painter.drawEllipse(QRectF(1, 1, 14, 14))
            if on:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(qcolor(p.cyan))
                painter.drawEllipse(QRectF(4.5, 4.5, 7, 7))
        return draw

    def arrow(up: bool) -> Callable[[QPainter], None]:
        def draw(painter: QPainter) -> None:
            pen = QPen(qcolor(p.text_muted), 1.6)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            pts = [(2.0, 6.5), (5.0, 3.5), (8.0, 6.5)] if up else [(2.0, 3.5), (5.0, 6.5), (8.0, 3.5)]
            painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in pts]))
        return draw

    assets["toggle_off"] = _save_asset(directory, "toggle_off", 34, 20, toggle(False))
    assets["toggle_on"] = _save_asset(directory, "toggle_on", 34, 20, toggle(True))
    assets["check_off"] = _save_asset(directory, "check_off", 16, 16, checkbox(False))
    assets["check_on"] = _save_asset(directory, "check_on", 16, 16, checkbox(True))
    assets["radio_off"] = _save_asset(directory, "radio_off", 16, 16, radio(False))
    assets["radio_on"] = _save_asset(directory, "radio_on", 16, 16, radio(True))
    assets["arrow_up"] = _save_asset(directory, "arrow_up", 10, 10, arrow(True))
    assets["arrow_down"] = _save_asset(directory, "arrow_down", 10, 10, arrow(False))
    return assets


# ---------------------------------------------------------------------------
# Stylesheet
# ---------------------------------------------------------------------------
_QSS_TEMPLATE: Final[str] = """
* { outline: none; }
QWidget { color: $text; font-family: $ui_font; font-size: 13px; }
QMainWindow, QDialog, QMessageBox { background: $bg; }
QMainWindow::separator { background: $border; width: 1px; height: 1px; }
QMainWindow::separator:hover { background: $cyan_a60; }
QWidget#Root { background: $bg; }
QScrollArea { background: transparent; border: none; }
QScrollArea > QWidget > QWidget { background: transparent; }

QToolTip { background: $surface_hover; color: $text; border: 1px solid $border_strong;
           padding: 6px 9px; border-radius: 6px; font-size: 12px; }

/* ---------- Labels ---------- */
QLabel { background: transparent; }
QLabel[role="title"] { font-size: 15px; font-weight: 600; color: $text; }
QLabel[role="display"] { font-size: 26px; font-weight: 600; color: $text; }
QLabel[role="headline"] { font-size: 17px; font-weight: 600; color: $text; }
QLabel[role="subtitle"], QLabel[role="muted"] { color: $text_muted; font-size: 12px; }
QLabel[role="dim"] { color: $text_dim; font-size: 11px; }
QLabel[role="section"] { color: $text_dim; font-size: 10px; font-weight: 700; }
QLabel[role="mono"] { font-family: $mono_font; }
QLabel[role="metric"] { font-family: $mono_font; font-size: 16px; font-weight: 600; color: $text; }
QLabel[role="metric-caption"] { color: $text_dim; font-size: 9px; font-weight: 700; }
QLabel[role="unit"] { background: transparent; border: 1px solid $border; border-radius: 4px;
                      padding: 0px 5px; color: $text_dim; font-size: 10px; }
QLabel[role="badge"] { border-radius: 9px; padding: 2px 9px; font-size: 11px; font-weight: 600;
                       background: $cyan_a15; color: $cyan; }
QLabel[role="link"] { color: $cyan; }
QLabel[level="success"] { color: $success; }
QLabel[level="warning"] { color: $warning; }
QLabel[level="danger"] { color: $danger; }
QLabel[level="info"] { color: $cyan; }
QLabel[role="badge"][level="success"] { background: $success_a15; color: $success; }
QLabel[role="badge"][level="warning"] { background: $warning_a15; color: $warning; }
QLabel[role="badge"][level="danger"] { background: $danger_a15; color: $danger; }
QLabel#AppTitle { font-size: 14px; font-weight: 600; color: $text; }

/* ---------- Frames / cards ---------- */
QFrame#TopBar { background: $bg_deep; border: none; border-bottom: 1px solid $border; }
QFrame#Card { background: $surface; border: 1px solid $border; border-radius: 10px; }
QFrame#GlassCard { background: $glass; border: 1px solid $glass_border; border-radius: 10px; }
QFrame#FloatingBar { background: $glass; border: 1px solid $glass_border; border-radius: 12px; }
QFrame#Segmented { background: $bg_deep; border: 1px solid $border; border-radius: 9px; }
QFrame#DropOverlay { border: 2px dashed $cyan; border-radius: 12px; background: $cyan_a10; }
QFrame[role="divider"] { background: $border; border: none; max-height: 1px; min-height: 1px; }
QFrame#HomeCard { background: $surface; border: 1px solid $border; border-radius: 12px; }
QFrame#HomeCard:hover { border-color: $cyan_a60; background: $surface_hover; }
QFrame#Hero { border: 1px solid $border; border-radius: 14px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 $cyan_a18, stop:0.55 $surface, stop:1 $surface); }
QFrame#SearchBox { background: $surface; border: 1px solid $border; border-radius: 8px; }
QFrame#SearchBox:hover { border-color: $border_strong; }
QFrame#Palette { background: $surface; border: 1px solid $border_strong; border-radius: 12px; }

/* ---------- Buttons ---------- */
QPushButton { background: $surface_hover; border: 1px solid $border_strong; border-radius: 7px;
              padding: 6px 13px; color: $text; font-weight: 500; min-height: 18px; }
QPushButton:hover { background: $raised; border-color: $text_dim; }
QPushButton:pressed { background: $surface; }
QPushButton:focus { border-color: $cyan_a60; }
QPushButton:checked { background: $cyan_a15; border-color: $cyan_a60; color: $cyan; }
QPushButton:disabled { color: $text_dim; background: $surface_alt; border-color: $border; }
QPushButton[role="primary"] { color: $on_accent; border: 1px solid $cyan; font-weight: 600; background: $cyan; }
QPushButton[role="primary"]:hover { background: $cyan_hi; border-color: $cyan_hi; }
QPushButton[role="primary"]:pressed { background: $sky; border-color: $sky; }
QPushButton[role="primary"]:disabled { background: $surface_hover; border-color: $border; color: $text_dim; }
QPushButton[role="danger"] { background: $danger_a15; border: 1px solid $danger_a40; color: $danger; }
QPushButton[role="danger"]:hover { background: $danger_a25; border-color: $danger; }
QPushButton[role="ghost"] { background: transparent; border: 1px solid transparent; color: $text_muted; }
QPushButton[role="ghost"]:hover { background: $white_a06; color: $text; }
QPushButton[role="ghost"]:checked { background: $cyan_a15; color: $cyan; }
QPushButton[role="link"] { background: transparent; border: none; color: $cyan; padding: 2px 4px; }
QPushButton[role="link"]:hover { color: $cyan_hi; text-decoration: underline; }
QPushButton[role="segment"] { background: transparent; border: 1px solid transparent; border-radius: 7px;
    padding: 5px 16px; color: $text_muted; font-weight: 600; font-size: 12px; }
QPushButton[role="segment"]:hover { color: $text; }
QPushButton[role="segment"]:checked { color: $text; background: $raised; border-color: $border_strong; }
QPushButton#EnginePill { border-radius: 13px; padding: 4px 12px; font-size: 11px; font-weight: 600;
                         background: transparent; border: 1px solid $border_strong; color: $text_muted; }
QPushButton#EnginePill[state="instant"] { color: $cyan; border-color: $cyan_a40; background: $cyan_a10; }
QPushButton#EnginePill[state="openfoam"] { color: $success; border-color: $success_a40; background: $success_a15; }
QPushButton#EnginePill[state="unavailable"] { color: $warning; border-color: $warning_a40; background: $warning_a15; }
QPushButton#SearchButton { background: $surface; border: 1px solid $border; border-radius: 8px; color: $text_dim;
                           text-align: left; padding: 5px 10px; font-weight: 400; }
QPushButton#SearchButton:hover { border-color: $border_strong; color: $text_muted; background: $surface_hover; }

QToolButton { background: transparent; border: 1px solid transparent; border-radius: 7px;
              padding: 5px; color: $text_muted; }
QToolButton:hover { background: $white_a06; color: $text; }
QToolButton:checked { background: $cyan_a15; border-color: $cyan_a40; color: $cyan; }
QToolButton:pressed { background: $cyan_a25; }
QToolButton::menu-indicator { image: none; }
QToolButton[role="camera"] { padding: 6px 10px; border-radius: 9px; font-size: 11px; font-weight: 600; }
QToolButton#CardToggle { text-align: left; font-size: 11px; font-weight: 700; color: $text_muted;
                         padding: 9px 8px 7px 8px; border-radius: 8px; border: none; background: transparent; }
QToolButton#CardToggle:hover { color: $text; background: $white_a04; }
QToolButton#CardToggle:checked { color: $text; background: transparent; border: none; }
QToolButton#CardToggle:checked:hover { background: $white_a04; }

/* ---------- Navigation rail ---------- */
QToolBar#NavRail { background: $bg_deep; border: none; border-right: 1px solid $border; spacing: 2px;
                   padding: 8px 6px; }
QToolBar#NavRail QToolButton { color: $text_dim; border-radius: 9px; padding: 7px 2px 6px 2px; font-size: 10px;
                               font-weight: 600; min-width: 60px; max-width: 60px; border: 1px solid transparent; }
QToolBar#NavRail QToolButton:hover { color: $text; background: $white_a06; }
QToolBar#NavRail QToolButton:checked { color: $text; background: $cyan_a15; border-color: $cyan_a25; }
QToolBar#NavRail QFrame[role="divider"] { margin: 6px 10px; }

/* ---------- Inputs ---------- */
QLineEdit { background: $input; border: 1px solid $border; border-radius: 7px; padding: 5px 9px;
            selection-background-color: $cyan_a40; }
QLineEdit:hover { border-color: $border_strong; }
QLineEdit:focus { border-color: $cyan; }
QLineEdit:disabled { color: $text_dim; background: $surface_alt; }
QLineEdit#PaletteInput { background: transparent; border: none; border-bottom: 1px solid $border; border-radius: 0;
                         padding: 12px 14px; font-size: 15px; }
QSpinBox, QDoubleSpinBox { background: $input; border: 1px solid $border; border-radius: 7px;
    padding: 4px 22px 4px 8px; font-size: 13px; min-height: 20px; selection-background-color: $cyan_a40; }
QSpinBox:hover, QDoubleSpinBox:hover { border-color: $border_strong; }
QSpinBox:focus, QDoubleSpinBox:focus { border-color: $cyan; }
QSpinBox:disabled, QDoubleSpinBox:disabled { color: $text_dim; background: $surface_alt; }
QSpinBox::up-button, QDoubleSpinBox::up-button { subcontrol-origin: border; subcontrol-position: top right;
    width: 18px; border: none; background: transparent; margin-top: 2px; margin-right: 2px; }
QSpinBox::down-button, QDoubleSpinBox::down-button { subcontrol-origin: border;
    subcontrol-position: bottom right; width: 18px; border: none; background: transparent; margin-bottom: 2px;
    margin-right: 2px; }
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover { background: $white_a06; border-radius: 4px; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image: url("$asset_arrow_up"); width: 8px; height: 8px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image: url("$asset_arrow_down"); width: 8px; height: 8px; }
QComboBox { background: $input; border: 1px solid $border; border-radius: 7px;
            padding: 5px 28px 5px 9px; min-height: 20px; }
QComboBox:hover { border-color: $border_strong; }
QComboBox:focus, QComboBox:on { border-color: $cyan; }
QComboBox:disabled { color: $text_dim; background: $surface_alt; }
QComboBox::drop-down { subcontrol-origin: padding; subcontrol-position: center right; width: 26px; border: none; }
QComboBox::down-arrow { image: url("$asset_arrow_down"); width: 10px; height: 10px; }
QComboBox QAbstractItemView { background: $surface; border: 1px solid $border_strong; border-radius: 8px;
    selection-background-color: $cyan_a18; selection-color: $text; outline: none; padding: 4px; }

/* ---------- Sliders ---------- */
QSlider::groove:horizontal { height: 4px; background: $border; border-radius: 2px; }
QSlider::sub-page:horizontal { border-radius: 2px; background: $cyan; }
QSlider::add-page:horizontal { background: $border; border-radius: 2px; }
QSlider::handle:horizontal { background: $handle; border: 2px solid $cyan; width: 10px; height: 10px;
    margin: -6px 0; border-radius: 7px; }
QSlider::handle:horizontal:hover { border-color: $cyan_hi; background: $handle_hover; }
QSlider::sub-page:horizontal:disabled { background: $border_strong; }
QSlider::handle:horizontal:disabled { background: $surface_hover; border-color: $border_strong; }

/* ---------- Check / radio / toggle ---------- */
QCheckBox, QRadioButton { spacing: 8px; color: $text; }
QCheckBox:disabled, QRadioButton:disabled { color: $text_dim; }
QCheckBox::indicator { width: 16px; height: 16px; image: url("$asset_check_off"); }
QCheckBox::indicator:checked { image: url("$asset_check_on"); }
QCheckBox[toggle="true"]::indicator { width: 34px; height: 20px; image: url("$asset_toggle_off"); }
QCheckBox[toggle="true"]::indicator:checked { image: url("$asset_toggle_on"); }
QRadioButton::indicator { width: 16px; height: 16px; image: url("$asset_radio_off"); }
QRadioButton::indicator:checked { image: url("$asset_radio_on"); }

/* ---------- Progress ---------- */
QProgressBar { background: $border; border: none; border-radius: 3px; text-align: center;
               color: $text; font-size: 10px; min-height: 6px; max-height: 14px; }
QProgressBar::chunk { border-radius: 3px; background: $cyan; }

/* ---------- Scrollbars ---------- */
QScrollBar:vertical { background: transparent; width: 9px; margin: 2px 1px; }
QScrollBar::handle:vertical { background: $scroll; border-radius: 3px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: $text_dim; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; background: none; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }
QScrollBar:horizontal { background: transparent; height: 9px; margin: 1px 2px; }
QScrollBar::handle:horizontal { background: $scroll; border-radius: 3px; min-width: 30px; }
QScrollBar::handle:horizontal:hover { background: $text_dim; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; background: none; }
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: none; }

/* ---------- Tabs ---------- */
QTabWidget::pane { border: none; border-top: 1px solid $border; background: transparent; top: -1px; }
QTabBar { background: transparent; qproperty-drawBase: 0; }
QTabBar::tab { background: transparent; color: $text_muted; padding: 8px 12px 7px 12px; border: none;
               border-bottom: 2px solid transparent; font-weight: 500; margin-right: 1px; }
QTabBar::tab:selected { color: $text; border-bottom: 2px solid $cyan; font-weight: 600; }
QTabBar::tab:hover:!selected { color: $text; border-bottom: 2px solid $border_strong; }
QTabBar::tab:disabled { color: $text_dim; }
QTabBar QToolButton { background: $bg; border: 1px solid $border; border-radius: 5px; margin: 3px 1px; }
QTabBar QToolButton:hover { background: $surface_hover; }

/* ---------- Docks / splitters / status bar ---------- */
QDockWidget { color: $text; }
QDockWidget::title { background: $bg; padding: 8px 12px; border-bottom: 1px solid $border;
                     text-align: left; font-weight: 600; }
QSplitter::handle { background: $border; }
QSplitter::handle:hover { background: $cyan_a60; }
QStatusBar { background: $bg_deep; border-top: 1px solid $border; color: $text_muted;
             font-size: 11px; min-height: 26px; }
QStatusBar QLabel { color: $text_muted; font-size: 11px; padding: 0 4px; }
QStatusBar::item { border: none; }

/* ---------- Console / text ---------- */
QTextEdit#Console, QPlainTextEdit#Console, QTextEdit, QPlainTextEdit, QTextBrowser {
    background: $input; border: 1px solid $border; border-radius: 8px; padding: 6px;
    selection-background-color: $cyan_a40; }
QTextEdit#Console, QPlainTextEdit#Console { font-family: $mono_font; font-size: 11px; }

/* ---------- Menus ---------- */
QMenuBar { background: transparent; border: none; spacing: 1px; }
QMenuBar::item { background: transparent; color: $text_muted; padding: 5px 9px; border-radius: 6px; }
QMenuBar::item:selected { background: $white_a06; color: $text; }
QMenuBar::item:pressed { background: $cyan_a15; color: $text; }
QMenu { background: $surface; border: 1px solid $border_strong; border-radius: 9px; padding: 5px; }
QMenu::item { padding: 6px 26px 6px 12px; border-radius: 6px; }
QMenu::item:selected { background: $cyan_a18; color: $text; }
QMenu::item:disabled { color: $text_dim; }
QMenu::separator { height: 1px; background: $border; margin: 5px 8px; }
QMenu::indicator { width: 14px; height: 14px; left: 6px; }

/* ---------- Tables / lists ---------- */
QTableWidget, QTableView, QListWidget, QListView, QTreeView, QTreeWidget { background: $surface;
    alternate-background-color: $surface_alt; border: 1px solid $border; border-radius: 9px;
    gridline-color: $border; selection-background-color: $cyan_a18; selection-color: $text; }
QTableWidget::item, QListWidget::item { padding: 4px 6px; }
QListWidget#PaletteList { background: transparent; border: none; border-radius: 0; padding: 6px; }
QListWidget#PaletteList::item { padding: 8px 10px; border-radius: 7px; }
QListWidget#PaletteList::item:selected { background: $cyan_a18; }
QListWidget#NavList { background: transparent; border: none; padding: 4px; }
QListWidget#NavList::item { padding: 8px 10px; border-radius: 7px; color: $text_muted; }
QListWidget#NavList::item:selected { background: $cyan_a15; color: $text; }
QListWidget#NavList::item:hover:!selected { background: $white_a04; color: $text; }
QHeaderView::section { background: $surface_alt; color: $text_dim; border: none;
    border-bottom: 1px solid $border; padding: 6px 8px; font-size: 10px; font-weight: 700; }
QTableCornerButton::section { background: $surface_alt; border: none; }
QGroupBox { border: 1px solid $border; border-radius: 10px; margin-top: 14px; padding: 12px 8px 8px 8px; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; color: $text_dim;
                   font-size: 10px; font-weight: 700; }
QMessageBox QPushButton { min-width: 80px; }
QDialogButtonBox QPushButton { min-width: 84px; }
"""


def _accessible_qss(qss: str) -> str:
    """Scale every font size by the text-size setting and add a strong keyboard-focus outline."""
    import re as _re

    f = ACCESS["text_scale"]
    if abs(f - 1.0) > 1e-3:
        qss = _re.sub(r"font-size:\s*(\d+)px", lambda m: f"font-size: {round(int(m.group(1)) * f)}px", qss)
    if ACCESS["focus_ring"]:
        c = PALETTE.cyan
        qss += ("\nQPushButton:focus, QToolButton:focus, QComboBox:focus, QAbstractSpinBox:focus, QLineEdit:focus, "
                "QPlainTextEdit:focus, QTextEdit:focus, QCheckBox:focus, QRadioButton:focus, QSlider:focus, "
                "QListWidget:focus, QTableWidget:focus, QTreeView:focus, QTabBar:focus "
                f"{{ outline: none; border: 2px solid {c}; }}\n"
                "QCheckBox:focus, QRadioButton:focus { border-radius: 4px; }\n")
    return qss


def build_stylesheet(assets: Optional[dict[str, str]] = None) -> str:
    """Render the complete QSS stylesheet.

    Args:
        assets: Mapping from asset key to PNG path. Generated on demand if omitted.
    """
    if assets is None:
        assets = generate_assets()
    tokens: dict[str, str] = dict(asdict(PALETTE))
    tokens["white"] = "#0F172A" if IS_LIGHT else "#FFFFFF"      # hover tints: dark on light, light on dark
    tokens["ui_font"] = _font_stack(UI_FONT_CANDIDATES, "sans-serif")
    tokens["mono_font"] = _font_stack(MONO_FONT_CANDIDATES, "monospace")
    for name in ("cyan", "indigo", "success", "warning", "danger", "white"):
        for pct in (4, 6, 10, 15, 18, 25, 40, 60):
            tokens[f"{name}_a{pct:02d}"] = rgba(tokens[name], pct / 100.0)
    # derived surfaces
    tokens["raised"] = lerp_color(PALETTE.surface_hover, "#000000" if IS_LIGHT else "#FFFFFF", 0.05)
    tokens["input"] = PALETTE.bg_deep if IS_LIGHT else lerp_color(PALETTE.bg_deep, PALETTE.surface, 0.35)
    tokens["handle"] = "#FFFFFF" if IS_LIGHT else "#F3F5F8"
    tokens["handle_hover"] = "#FFFFFF"
    tokens["scroll"] = PALETTE.border_strong
    tokens["glass"] = rgba(PALETTE.surface, 0.72)
    tokens["glass_border"] = rgba("#0F172A" if IS_LIGHT else "#FFFFFF", 0.10)
    for key, path in assets.items():
        tokens[f"asset_{key}"] = path
    qss = Template(_QSS_TEMPLATE).substitute(tokens)
    return _accessible_qss(qss)


def build_palette() -> QPalette:
    """Return a dark :class:`QPalette` matching the stylesheet (for native dialogs)."""
    p = PALETTE
    pal = QPalette()
    roles = {
        QPalette.ColorRole.Window: p.bg, QPalette.ColorRole.WindowText: p.text,
        QPalette.ColorRole.Base: p.bg_deep, QPalette.ColorRole.AlternateBase: p.surface,
        QPalette.ColorRole.Text: p.text, QPalette.ColorRole.Button: p.surface,
        QPalette.ColorRole.ButtonText: p.text, QPalette.ColorRole.ToolTipBase: p.surface,
        QPalette.ColorRole.ToolTipText: p.text, QPalette.ColorRole.Highlight: p.cyan,
        QPalette.ColorRole.HighlightedText: p.on_accent, QPalette.ColorRole.PlaceholderText: p.text_dim,
        QPalette.ColorRole.Link: p.cyan,
    }
    for role, color in roles.items():
        pal.setColor(role, qcolor(color))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.WindowText, QPalette.ColorRole.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, qcolor(p.text_dim))
    return pal


def apply_theme(app: QApplication) -> None:
    """Apply Fusion style, dark palette, application font and the QSS stylesheet.

    Must be called after the :class:`QApplication` exists.
    """
    app.setStyle("Fusion")
    app.setPalette(build_palette())
    app.setFont(ui_font(round(13 * ACCESS["text_scale"])))
    app.setStyleSheet(build_stylesheet())


# ---------------------------------------------------------------------------
# Vector-drawn icons (24 x 24 design grid)
# ---------------------------------------------------------------------------
Drawer = Callable[[QPainter, QColor], None]


def _stroke(p: QPainter, c: QColor, width: float = 1.8) -> None:
    """Configure ``p`` for round-capped outline drawing."""
    pen = QPen(c, width)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)


def _fill(p: QPainter, c: QColor) -> None:
    """Configure ``p`` for filled, outline-free drawing."""
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(c)


def _poly(points: list[tuple[float, float]]) -> QPolygonF:
    return QPolygonF([QPointF(x, y) for x, y in points])


def _d_play(p: QPainter, c: QColor) -> None:
    _fill(p, c)
    p.drawPolygon(_poly([(7, 5), (19, 12), (7, 19)]))


def _d_pause(p: QPainter, c: QColor) -> None:
    _fill(p, c)
    p.drawRoundedRect(QRectF(6, 5, 4, 14), 1, 1)
    p.drawRoundedRect(QRectF(14, 5, 4, 14), 1, 1)


def _d_stop(p: QPainter, c: QColor) -> None:
    _fill(p, c)
    p.drawRoundedRect(QRectF(6, 6, 12, 12), 2, 2)


def _d_folder(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    path = QPainterPath()
    path.moveTo(3, 6)
    for x, y in ((9.5, 6), (11.5, 8.5), (21, 8.5), (21, 19), (3, 19)):
        path.lineTo(x, y)
    path.closeSubpath()
    p.drawPath(path)


def _d_camera(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawRoundedRect(QRectF(3, 7.5, 18, 12), 2.5, 2.5)
    p.drawEllipse(QPointF(12, 13.5), 3.4, 3.4)
    p.drawPolyline(_poly([(8.5, 7.5), (9.8, 5), (14.2, 5), (15.5, 7.5)]))


def _d_settings(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawEllipse(QPointF(12, 12), 3.0, 3.0)
    p.drawEllipse(QPointF(12, 12), 7.0, 7.0)
    for i in range(8):
        ang = i * math.pi / 4
        p.drawLine(QPointF(12 + 7.0 * math.cos(ang), 12 + 7.0 * math.sin(ang)),
                   QPointF(12 + 9.8 * math.cos(ang), 12 + 9.8 * math.sin(ang)))


def _d_help(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawEllipse(QPointF(12, 12), 9.2, 9.2)
    font = QFont()
    font.setPixelSize(13)
    font.setBold(True)
    p.setFont(font)
    p.drawText(QRectF(0, 0, 24, 24.5), Qt.AlignmentFlag.AlignCenter, "?")


def _d_export(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawLine(QPointF(12, 15), QPointF(12, 4))
    p.drawPolyline(_poly([(8, 8), (12, 4), (16, 8)]))
    p.drawPolyline(_poly([(5, 13), (5, 19), (19, 19), (19, 13)]))


def _d_reset(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawArc(QRectF(5, 5, 14, 14), 40 * 16, 280 * 16)
    p.drawPolyline(_poly([(18.5, 5.2), (18.6, 9.0), (14.8, 8.2)]))


def _d_iso(p: QPainter, c: QColor) -> None:
    _stroke(p, c, 1.6)
    p.drawPolygon(_poly([(12, 3), (20, 7.5), (20, 16.5), (12, 21), (4, 16.5), (4, 7.5)]))
    p.drawLine(QPointF(12, 12), QPointF(12, 21))
    p.drawLine(QPointF(12, 12), QPointF(4, 7.5))
    p.drawLine(QPointF(12, 12), QPointF(20, 7.5))


def _cube_face(p: QPainter, c: QColor, face: str) -> None:
    _stroke(p, c, 1.6)
    p.drawRoundedRect(QRectF(5, 5, 14, 14), 2, 2)
    hl = QColor(c)
    hl.setAlpha(110)
    _fill(p, hl)
    if face == "front":
        p.drawRect(QRectF(5, 5, 14, 14))
    elif face == "top":
        p.drawRect(QRectF(5, 5, 14, 5))
    else:
        p.drawRect(QRectF(14, 5, 5, 14))


def _d_front(p: QPainter, c: QColor) -> None:
    _cube_face(p, c, "front")


def _d_top(p: QPainter, c: QColor) -> None:
    _cube_face(p, c, "top")


def _d_side(p: QPainter, c: QColor) -> None:
    _cube_face(p, c, "side")


def _d_chevron_down(p: QPainter, c: QColor) -> None:
    _stroke(p, c, 2.0)
    p.drawPolyline(_poly([(6, 9), (12, 15), (18, 9)]))


def _d_chevron_right(p: QPainter, c: QColor) -> None:
    _stroke(p, c, 2.0)
    p.drawPolyline(_poly([(9, 6), (15, 12), (9, 18)]))


def _d_wind(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    for y, x_end, curl in ((9.0, 14.0, -4.5), (13.5, 19.0, 0.0), (17.5, 11.0, 4.0)):
        path = QPainterPath()
        path.moveTo(3, y)
        path.lineTo(x_end, y)
        if curl:
            path.cubicTo(x_end + 3.5, y, x_end + 3.5, y + curl, x_end + 0.5, y + curl)
        p.drawPath(path)


def _d_plane(p: QPainter, c: QColor) -> None:
    _fill(p, c)
    p.drawPolygon(_poly([
        (12, 2), (13.8, 9), (22, 14), (22, 16.2), (13.5, 14), (13, 19.5), (16, 21.5), (16, 22.8),
        (12, 21.7), (8, 22.8), (8, 21.5), (11, 19.5), (10.5, 14), (2, 16.2), (2, 14), (10.2, 9),
    ]))


def _d_chart(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawPolyline(_poly([(4, 4), (4, 20), (20, 20)]))
    p.drawPolyline(_poly([(7, 15), (11, 11), (14, 13), (19, 6)]))


def _d_check(p: QPainter, c: QColor) -> None:
    _stroke(p, c, 2.2)
    p.drawPolyline(_poly([(5, 12.5), (10, 17.5), (19, 7)]))


def _d_warning(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawPolygon(_poly([(12, 3), (22, 20), (2, 20)]))
    p.drawLine(QPointF(12, 9.5), QPointF(12, 14))
    _fill(p, c)
    p.drawEllipse(QPointF(12, 17.2), 0.9, 0.9)


def _d_close(p: QPainter, c: QColor) -> None:
    _stroke(p, c, 2.0)
    p.drawLine(QPointF(6, 6), QPointF(18, 18))
    p.drawLine(QPointF(18, 6), QPointF(6, 18))


def _d_info(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawEllipse(QPointF(12, 12), 9.2, 9.2)
    p.drawLine(QPointF(12, 11), QPointF(12, 16.5))
    _fill(p, c)
    p.drawEllipse(QPointF(12, 7.6), 0.9, 0.9)


def _d_grid(p: QPainter, c: QColor) -> None:
    _stroke(p, c, 1.5)
    p.drawRoundedRect(QRectF(4, 4, 16, 16), 2, 2)
    for v in (9.33, 14.67):
        p.drawLine(QPointF(v, 4), QPointF(v, 20))
        p.drawLine(QPointF(4, v), QPointF(20, v))


def _d_wireframe(p: QPainter, c: QColor) -> None:
    """Display style: a cube with its hidden edges dashed."""
    _stroke(p, c, 1.5)
    p.drawPolygon(_poly([(12, 3), (20, 7.5), (20, 16.5), (12, 21), (4, 16.5), (4, 7.5)]))
    p.drawLine(QPointF(12, 12), QPointF(20, 7.5))
    p.drawLine(QPointF(12, 12), QPointF(4, 7.5))
    pen = p.pen()
    pen.setStyle(Qt.PenStyle.DashLine)
    p.setPen(pen)
    p.drawLine(QPointF(12, 12), QPointF(12, 21))


def _d_ortho(p: QPainter, c: QColor) -> None:
    """Orthographic projection: two parallel rays into a square."""
    _stroke(p, c, 1.6)
    p.drawRoundedRect(QRectF(12, 6, 9, 12), 1.5, 1.5)
    p.drawLine(QPointF(3, 8), QPointF(12, 8))
    p.drawLine(QPointF(3, 16), QPointF(12, 16))


def _d_ruler(p: QPainter, c: QColor) -> None:
    """Dimensions: a ruler with ticks."""
    _stroke(p, c, 1.6)
    p.drawRoundedRect(QRectF(3, 8, 18, 8), 1.5, 1.5)
    for k, x in enumerate((6.5, 9.5, 12.5, 15.5, 18.5)):
        p.drawLine(QPointF(x, 8), QPointF(x, 11 if k % 2 else 12.5))


def _d_home(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawPolyline(_poly([(3.5, 11.5), (12, 4), (20.5, 11.5)]))
    p.drawPolyline(_poly([(6, 9.5), (6, 20), (18, 20), (18, 9.5)]))
    p.drawPolyline(_poly([(10, 20), (10, 14.5), (14, 14.5), (14, 20)]))


def _d_search(p: QPainter, c: QColor) -> None:
    _stroke(p, c, 2.0)
    p.drawEllipse(QPointF(10.5, 10.5), 6.0, 6.0)
    p.drawLine(QPointF(15, 15), QPointF(20, 20))


def _d_rocket(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    body = QPainterPath()
    body.moveTo(12, 2.5)
    body.cubicTo(15.5, 5.5, 16, 10, 15.2, 15.5)
    body.lineTo(8.8, 15.5)
    body.cubicTo(8, 10, 8.5, 5.5, 12, 2.5)
    p.drawPath(body)
    p.drawEllipse(QPointF(12, 9), 1.6, 1.6)
    p.drawPolyline(_poly([(8.9, 12), (5.5, 15), (5.5, 18), (8.8, 15.5)]))
    p.drawPolyline(_poly([(15.1, 12), (18.5, 15), (18.5, 18), (15.2, 15.5)]))
    p.drawLine(QPointF(10.5, 18), QPointF(10, 21))
    p.drawLine(QPointF(13.5, 18), QPointF(14, 21))


def _d_flame(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    path = QPainterPath()
    path.moveTo(12, 21)
    path.cubicTo(6.5, 21, 5, 16.5, 7, 12.5)
    path.cubicTo(8, 14.5, 9.5, 15, 10, 14)
    path.cubicTo(9, 10, 11, 5.5, 14, 3)
    path.cubicTo(14, 7, 19, 10, 18.5, 15)
    path.cubicTo(18.3, 18.8, 15.5, 21, 12, 21)
    p.drawPath(path)


def _d_shock(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawPolygon(_poly([(8, 12), (19, 9), (19, 15)]))
    p.drawLine(QPointF(8, 12), QPointF(19, 3.5))
    p.drawLine(QPointF(8, 12), QPointF(19, 20.5))
    p.drawLine(QPointF(2.5, 12), QPointF(6, 12))


def _d_waves(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    for y in (7.0, 12.0, 17.0):
        path = QPainterPath()
        path.moveTo(3, y)
        path.cubicTo(6, y - 3, 9, y + 3, 12, y)
        path.cubicTo(15, y - 3, 18, y + 3, 21, y)
        p.drawPath(path)


def _d_airfoil(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    path = QPainterPath()
    path.moveTo(3, 13)
    path.cubicTo(5, 7.5, 13, 7, 21, 12.5)
    path.cubicTo(14, 14.5, 7, 15.5, 3, 13)
    p.drawPath(path)
    pen = QPen(c, 1.2)
    pen.setStyle(Qt.PenStyle.DashLine)
    p.setPen(pen)
    p.drawLine(QPointF(3, 18.5), QPointF(21, 18.5))


def _d_wing(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawPolygon(_poly([(12, 5), (21, 15), (21, 17.5), (12, 13), (3, 17.5), (3, 15)]))
    p.drawLine(QPointF(12, 5), QPointF(12, 20))


def _d_calculator(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawRoundedRect(QRectF(5, 3, 14, 18), 2.5, 2.5)
    p.drawRoundedRect(QRectF(8, 6, 8, 3.5), 1, 1)
    _fill(p, c)
    for x in (9, 12, 15):
        for y in (13, 16.5):
            p.drawEllipse(QPointF(x, y), 0.95, 0.95)


def _d_book(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawPolyline(_poly([(12, 6.5), (12, 20)]))
    p.drawPolyline(_poly([(12, 6.5), (8.5, 5), (3, 5), (3, 18.5), (8.5, 18.5), (12, 20), (15.5, 18.5), (21, 18.5),
                          (21, 5), (15.5, 5), (12, 6.5)]))


def _d_history(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawArc(QRectF(4, 4, 16, 16), 120 * 16, 300 * 16)
    p.drawPolyline(_poly([(4.2, 6.5), (5.3, 10.2), (9, 9.3)]))
    p.drawPolyline(_poly([(12, 8), (12, 12.5), (15, 14.5)]))


def _d_sun(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawEllipse(QPointF(12, 12), 4.0, 4.0)
    for i in range(8):
        ang = i * math.pi / 4
        p.drawLine(QPointF(12 + 6.6 * math.cos(ang), 12 + 6.6 * math.sin(ang)),
                   QPointF(12 + 9.0 * math.cos(ang), 12 + 9.0 * math.sin(ang)))


def _d_moon(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    path = QPainterPath()
    path.moveTo(15, 4)
    path.cubicTo(8, 4.5, 5, 10.5, 7, 15.5)
    path.cubicTo(9, 20.5, 16, 21.5, 20, 17)
    path.cubicTo(13.5, 17.5, 10.5, 9.5, 15, 4)
    p.drawPath(path)


def _d_sparkle(p: QPainter, c: QColor) -> None:
    _fill(p, c)
    path = QPainterPath()
    path.moveTo(11, 3)
    path.cubicTo(11.6, 8.4, 12.6, 9.4, 18, 10)
    path.cubicTo(12.6, 10.6, 11.6, 11.6, 11, 17)
    path.cubicTo(10.4, 11.6, 9.4, 10.6, 4, 10)
    path.cubicTo(9.4, 9.4, 10.4, 8.4, 11, 3)
    p.drawPath(path)
    p.drawEllipse(QPointF(18, 18), 1.7, 1.7)


def _d_propeller(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawEllipse(QPointF(12, 12), 2.0, 2.0)
    for ang in (90.0, 210.0, 330.0):
        a = math.radians(ang)
        path = QPainterPath()
        tip = QPointF(12 + 9 * math.cos(a), 12 - 9 * math.sin(a))
        s1 = QPointF(12 + 2.2 * math.cos(a + 1.1), 12 - 2.2 * math.sin(a + 1.1))
        s2 = QPointF(12 + 2.2 * math.cos(a - 0.6), 12 - 2.2 * math.sin(a - 0.6))
        path.moveTo(s1)
        path.quadTo(QPointF(12 + 8 * math.cos(a + 0.35), 12 - 8 * math.sin(a + 0.35)), tip)
        path.quadTo(QPointF(12 + 5 * math.cos(a - 0.25), 12 - 5 * math.sin(a - 0.25)), s2)
        p.drawPath(path)


def _d_bolt(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawPolygon(_poly([(13, 2.5), (5, 13.5), (11.5, 13.5), (10.5, 21.5), (19, 10), (12.5, 10)]))


def _d_external(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawPolyline(_poly([(10, 5), (5, 5), (5, 19), (19, 19), (19, 14)]))
    p.drawPolyline(_poly([(14, 5), (19, 5), (19, 10)]))
    p.drawLine(QPointF(19, 5), QPointF(11, 13))


def _d_layers(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawPolygon(_poly([(12, 4), (21, 9), (12, 14), (3, 9)]))
    p.drawPolyline(_poly([(3, 13), (12, 18), (21, 13)]))


def _d_keyboard(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawRoundedRect(QRectF(2.5, 6, 19, 12), 2, 2)
    _fill(p, c)
    for x in (6, 9, 12, 15, 18):
        p.drawEllipse(QPointF(x, 10), 0.8, 0.8)
    p.drawRoundedRect(QRectF(7, 13.5, 10, 1.6), 0.8, 0.8)


def _d_command(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawRoundedRect(QRectF(3.5, 4.5, 17, 15), 3, 3)
    p.drawPolyline(_poly([(7.5, 9.5), (10.5, 12), (7.5, 14.5)]))
    p.drawLine(QPointF(12, 15), QPointF(16.5, 15))


def _d_fallback(p: QPainter, c: QColor) -> None:
    _stroke(p, c)
    p.drawEllipse(QPointF(12, 12), 8, 8)


_ICON_DRAWERS: Final[dict[str, Drawer]] = {
    "play": _d_play, "pause": _d_pause, "stop": _d_stop, "folder": _d_folder, "camera": _d_camera,
    "settings": _d_settings, "help": _d_help, "export": _d_export, "reset": _d_reset, "iso": _d_iso,
    "front": _d_front, "top": _d_top, "side": _d_side, "chevron_down": _d_chevron_down,
    "chevron_right": _d_chevron_right, "wind": _d_wind, "plane": _d_plane, "chart": _d_chart,
    "check": _d_check, "warning": _d_warning, "close": _d_close, "info": _d_info, "grid": _d_grid,
    "home": _d_home, "search": _d_search, "rocket": _d_rocket, "flame": _d_flame, "shock": _d_shock,
    "waves": _d_waves, "airfoil": _d_airfoil, "wing": _d_wing, "calculator": _d_calculator, "book": _d_book,
    "history": _d_history, "sun": _d_sun, "moon": _d_moon, "sparkle": _d_sparkle, "propeller": _d_propeller,
    "bolt": _d_bolt, "external": _d_external, "layers": _d_layers, "keyboard": _d_keyboard,
    "command": _d_command, "wireframe": _d_wireframe, "ortho": _d_ortho, "ruler": _d_ruler,
}


def available_icons() -> tuple[str, ...]:
    """Names accepted by :func:`make_icon`."""
    return tuple(_ICON_DRAWERS)


def _render_icon_pixmap(name: str, size: int, color: str) -> QPixmap:
    """Render one icon at 2x device resolution."""
    scale = 2.0
    pix = QPixmap(int(size * scale), int(size * scale))
    pix.setDevicePixelRatio(scale)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size / 24.0, size / 24.0)
    _ICON_DRAWERS.get(name, _d_fallback)(painter, qcolor(color))
    painter.end()
    return pix


def make_icon(name: str, size: int = 20, color: Optional[str] = None,
              active_color: Optional[str] = None) -> QIcon:
    """Create a crisp vector :class:`QIcon`.

    Args:
        name: One of :func:`available_icons` (unknown names render a circle).
        size: Logical pixel size.
        color: Normal colour (default: muted text).
        active_color: Colour for hover and checked states (default: cyan).
    """
    normal = color or PALETTE.text_muted
    active = active_color or PALETTE.cyan
    icon = QIcon()
    icon.addPixmap(_render_icon_pixmap(name, size, normal), QIcon.Mode.Normal, QIcon.State.Off)
    hot = _render_icon_pixmap(name, size, active)
    icon.addPixmap(hot, QIcon.Mode.Active, QIcon.State.Off)
    icon.addPixmap(hot, QIcon.Mode.Normal, QIcon.State.On)
    icon.addPixmap(hot, QIcon.Mode.Active, QIcon.State.On)
    return icon


# ---------------------------------------------------------------------------
# Logo
# ---------------------------------------------------------------------------
def _logo_airfoil(chord: float, x0: float, y0: float, angle_deg: float, n: int = 40) -> QPainterPath:
    """A NACA 2415-like section (chord ``chord``, leading edge at (x0, y0)), rotated nose-up by ``angle_deg``."""
    m, pp, t = 0.03, 0.4, 0.19
    xs = [0.5 * (1 - math.cos(math.pi * k / n)) for k in range(n + 1)]
    upper, lower = [], []
    for x in xs:
        yt = 5 * t * (0.2969 * math.sqrt(x) - 0.126 * x - 0.3516 * x * x + 0.2843 * x ** 3 - 0.1036 * x ** 4)
        yc = m / pp ** 2 * (2 * pp * x - x * x) if x < pp else m / (1 - pp) ** 2 * (1 - 2 * pp + 2 * pp * x - x * x)
        upper.append((x, yc + yt))
        lower.append((x, yc - yt))
    pts = upper[::-1] + lower[1:]
    a = math.radians(angle_deg)
    path = QPainterPath()
    for k, (x, y) in enumerate(pts):
        X, Y = x * chord, -y * chord                 # screen y points down
        xr = x0 + X * math.cos(a) + Y * math.sin(a)
        yr = y0 - X * math.sin(a) + Y * math.cos(a)
        if k == 0:
            path.moveTo(xr, yr)
        else:
            path.lineTo(xr, yr)
    path.closeSubpath()
    return path


def make_logo_pixmap(size: int = 32) -> QPixmap:
    """Draw the AeroFlow mark: an accent tile with a white airfoil at incidence and the streamlines it turns."""
    scale = 2.0
    pix = QPixmap(int(size * scale), int(size * scale))
    pix.setDevicePixelRatio(scale)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size / 32.0, size / 32.0)

    grad = QLinearGradient(0, 0, 32, 32)
    grad.setColorAt(0.0, qcolor(lerp_color(PALETTE.cyan, "#FFFFFF", 0.18)))
    grad.setColorAt(1.0, qcolor(lerp_color(PALETTE.cyan, "#050A24", 0.58)))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(grad)
    painter.drawRoundedRect(QRectF(1, 1, 30, 30), 8.0, 8.0)

    pen = QPen(QColor(255, 255, 255, 120), 1.35)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    for start, c1, c2, end in (                      # lifted over the suction side, turned down behind
        ((4.0, 9.0), (10.0, 9.0), (13.0, 5.6), (28.0, 9.6)),
        ((4.0, 20.6), (11.0, 20.6), (18.0, 20.6), (28.0, 23.4)),
        ((4.0, 24.8), (12.0, 24.8), (19.0, 24.8), (28.0, 26.6)),
    ):
        path = QPainterPath()
        path.moveTo(*start)
        path.cubicTo(QPointF(*c1), QPointF(*c2), QPointF(*end))
        painter.drawPath(path)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(255, 255, 255, 250))
    painter.drawPath(_logo_airfoil(21.0, 5.4, 14.6, -9.0))
    painter.end()
    return pix


def make_logo_icon(size: int = 32) -> QIcon:
    """Return the logo as a :class:`QIcon` (window / taskbar icon), drawn at every size Windows asks for so the
    taskbar, Alt+Tab and the title bar all get a sharp image."""
    icon = QIcon()
    for s in sorted({16, 20, 24, 32, 40, 48, 64, 96, 128, 256, int(size)}):
        icon.addPixmap(make_logo_pixmap(s))
    return icon
