"""AeroFlow Studio entry point.

Usage::

    python main.py                 # start with the default NACA 2412 wing
    python main.py path/to/model.stl   # start and import a mesh
"""

from __future__ import annotations

import os

# Must be set before anything imports pyvistaqt / qtpy, so the PySide6 binding is used even when
# PyQt5 / PyQt6 are also installed.
os.environ["QT_API"] = "pyside6"

import importlib  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

REQUIRED_MODULES: tuple[tuple[str, str], ...] = (
    ("PySide6", "PySide6"), ("numpy", "numpy"), ("scipy", "scipy"), ("vtk", "vtk"), ("pyvista", "pyvista"),
    ("pyvistaqt", "pyvistaqt"), ("pyqtgraph", "pyqtgraph"), ("PIL", "Pillow"), ("matplotlib", "matplotlib"),
)
OPTIONAL_MODULES: tuple[tuple[str, str], ...] = (
    ("trimesh", "trimesh"), ("stl", "numpy-stl"), ("imageio", "imageio"), ("numba", "numba"),
)


def _prepare_environment() -> None:
    """Platform tweaks that must happen before the QApplication exists."""
    # VTK's Qt widget needs an X11/GLX (or EGL-on-X) surface; under Wayland fall back to XWayland.
    if sys.platform.startswith("linux") and os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland":
        os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
    # Make sure the package directory is importable when launched from elsewhere.
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)


def _missing_modules() -> tuple[list[str], list[str]]:
    """Return ``(missing required, missing optional)`` pip package names."""
    missing, optional = [], []
    for module, package in REQUIRED_MODULES:
        try:
            importlib.import_module(module)
        except Exception:  # ImportError, or a broken binary wheel
            missing.append(package)
    for module, package in OPTIONAL_MODULES:
        try:
            importlib.import_module(module)
        except Exception:
            optional.append(package)
    return missing, optional


def _report_missing(missing: list[str]) -> None:
    req = Path(__file__).resolve().parent / "requirements.txt"
    if sys.platform == "win32":
        fix = ("Easiest fix: double-click setup_windows.bat, then start the app with run_windows.bat.\n\n"
               "Or install into this exact Python:\n\n"
               f'    "{sys.executable}" -m pip install -r "{req}"')
    else:
        fix = f'Install them into this exact Python with:\n\n    "{sys.executable}" -m pip install -r "{req}"'
    msg = ("AeroFlow Studio cannot start because these packages are missing:\n\n    "
           + ", ".join(missing)
           + f"\n\nThis is the Python that is running the app:\n\n    {sys.executable}  (Python "
           + sys.version.split()[0] + ")\n\nIf you already installed the libraries, they went into a different "
           "Python.\n\n" + fix)
    sys.stderr.write(msg + "\n")
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox
        app = QApplication.instance() or QApplication(sys.argv)
        QMessageBox.critical(None, "AeroFlow Studio — missing packages", msg)
        del app
    except Exception:
        pass


def _show_splash(app, name: str, version: str):  # noqa: ANN001, ANN202
    """A branded splash screen shown while the heavy libraries load (``None`` if it cannot be drawn)."""
    try:
        import math

        from PySide6.QtCore import QPointF, QRectF, Qt
        from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
        from PySide6.QtWidgets import QSplashScreen

        from config.theme import PALETTE, make_logo_pixmap, ui_font

        w, h = 620, 340
        dpr = 2.0
        pix = QPixmap(int(w * dpr), int(h * dpr))
        pix.setDevicePixelRatio(dpr)
        pix.fill(QColor(PALETTE.bg_deep))
        p = QPainter(pix)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        grad = QLinearGradient(0, 0, w, h)
        grad.setColorAt(0.0, QColor(PALETTE.surface))
        grad.setColorAt(1.0, QColor(PALETTE.bg_deep))
        p.fillRect(QRectF(0, 0, w, h), grad)
        # streamlines bending around an (invisible) airfoil on the right
        for k in range(14):
            y0 = 40 + k * 20.0
            bump = 26.0 * math.exp(-((y0 - 170.0) / 60.0) ** 2) * (-1 if y0 < 170 else 1)
            path = QPainterPath()
            path.moveTo(0, y0)
            path.cubicTo(QPointF(w * 0.45, y0), QPointF(w * 0.62, y0 + bump), QPointF(w, y0 + 0.4 * bump))
            c = QColor(PALETTE.cyan)
            c.setAlpha(int(26 + 30 * math.exp(-((y0 - 170.0) / 70.0) ** 2)))
            p.setPen(QPen(c, 1.2))
            p.drawPath(path)
        p.drawPixmap(QPointF(44, 92), make_logo_pixmap(76))
        f = ui_font(34)
        f.setWeight(QFont.Weight.DemiBold)
        p.setFont(f)
        p.setPen(QColor(PALETTE.text))
        p.drawText(QRectF(140, 90, w - 160, 46), Qt.AlignmentFlag.AlignVCenter, name)
        f = ui_font(14)
        p.setFont(f)
        p.setPen(QColor(PALETTE.text_muted))
        p.drawText(QRectF(142, 136, w - 160, 24), Qt.AlignmentFlag.AlignVCenter,
                   "Aerodynamics and propulsion workbench")
        # version badge
        f = ui_font(12)
        f.setWeight(QFont.Weight.DemiBold)
        p.setFont(f)
        badge = QRectF(142, 172, 108, 24)
        c = QColor(PALETTE.cyan)
        c.setAlpha(40)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c)
        p.drawRoundedRect(badge, 12, 12)
        p.setPen(QColor(PALETTE.cyan))
        p.drawText(badge, Qt.AlignmentFlag.AlignCenter, f"Version {version}")
        p.setPen(QPen(QColor(PALETTE.border_strong), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), 10, 10)
        p.end()
        splash = QSplashScreen(pix)
        splash.show()
        app.processEvents()
        return splash
    except Exception:  # noqa: BLE001 - a splash must never stop the app from starting
        return None


def _splash_messenger(app, splash):  # noqa: ANN001, ANN202
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor

    def say(text: str) -> None:
        if splash is not None:
            splash.showMessage("   " + text + "\n", Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft,
                               QColor("#8A93A0"))
            app.processEvents()
    return say


#: Windows taskbar identity. Without it the window is grouped under pythonw.exe and shows Python's icon; with it
#: the taskbar shows the AeroFlow logo (and pinned shortcuts from the installer, which carry the same ID, group with
#: the running window).
WINDOWS_APP_ID = "AeroFlow.Studio"


def _set_windows_app_id() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(WINDOWS_APP_ID)
    except Exception:  # noqa: BLE001 - cosmetic only
        pass


BATCH_HELP = """Usage: main.py --batch SCRIPT.py [ARGS...]

Runs a Python script with the scripting console's namespace (af, np, math and the physics modules) without
showing a window, for overnight sweeps and automation. Inside the script, `args` holds ARGS. The exit code is 0
when the script finishes and 1 when it raises. Example:

    python main.py --batch sweep.py 0 2 4 6
"""


def run_batch(argv: list[str]) -> int:
    """``--batch SCRIPT [ARGS…]``: run a script against an invisible main window and exit."""
    if not argv or argv[0] in ("-h", "--help"):
        print(BATCH_HELP)
        return 0 if argv else 2
    script = Path(argv[0])
    if not script.is_file():
        print(f"Script not found: {script}", file=sys.stderr)
        return 2
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("AEROFLOW_NO_UPDATE_CHECK", "1")
    from PySide6.QtWidgets import QApplication

    from config.portable import configure_settings

    configure_settings()
    app = QApplication.instance() or QApplication([sys.argv[0]])
    app.setProperty("aeroflow_batch", True)
    from utils.logger import setup_logging

    setup_logging()
    from core.scripting import namespace
    from ui.main_window import MainWindow

    window = MainWindow()
    ns = namespace(window)
    ns["args"] = list(argv[1:])
    ns["__file__"] = str(script.resolve())
    import traceback

    try:
        exec(compile(script.read_text(encoding="utf-8"), str(script), "exec"), ns)   # noqa: S102 - the user's script
        return 0
    except SystemExit as exc:
        return int(exc.code or 0) if not isinstance(exc.code, str) else 1
    except BaseException:  # noqa: BLE001 - report every failure of the user's script
        traceback.print_exc()
        return 1
    finally:
        window.close()


def main() -> int:
    """Start the application and return its exit code."""
    _prepare_environment()
    if len(sys.argv) > 1 and sys.argv[1] == "--batch":
        missing, _optional = _missing_modules()
        if missing:
            print("Missing libraries: " + ", ".join(missing), file=sys.stderr)
            return 1
        return run_batch(sys.argv[2:])
    missing, optional = _missing_modules()
    if missing:
        _report_missing(missing)
        return 1

    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    from config.portable import configure_settings

    configure_settings()                       # portable copy: settings in data/settings, not the registry
    # Qt 6 enables high-DPI scaling automatically; pass fractional factors (125 %, 150 %) straight through.
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    try:                                       # the user's interface scale (Appearance), on top of Windows scaling
        from config.theme import appearance

        scale = appearance()[1]
        if abs(scale - 1.0) > 1e-3 and "QT_SCALE_FACTOR" not in os.environ:
            os.environ["QT_SCALE_FACTOR"] = f"{scale:g}"
    except Exception:  # noqa: BLE001 - never block start-up over a preference
        pass
    _set_windows_app_id()
    app = QApplication(sys.argv)

    from config.settings import APP_ID, APP_NAME, APP_VERSION
    from config.theme import apply_theme, make_logo_icon
    from utils.logger import get_logger, install_exception_hooks, setup_logging

    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setOrganizationName("AeroFlow")
    app.setDesktopFileName(APP_ID)
    apply_theme(app)
    app.setWindowIcon(make_logo_icon(64))
    splash = _show_splash(app, APP_NAME, APP_VERSION)
    splash_msg = _splash_messenger(app, splash)
    splash_msg("Starting…")
    setup_logging()
    install_exception_hooks()
    log = get_logger("main")
    for pkg in optional:
        log.info("Optional package '%s' not installed — built-in fallbacks will be used.", pkg)

    splash_msg("Loading the 3-D engine (VTK / PyVista)…")
    import pyvista as pv
    try:
        pv.global_theme.allow_empty_mesh = True      # an empty streamline set must never raise
    except AttributeError:
        pass
    try:
        pv.global_theme.smooth_shading = True
    except AttributeError:
        pass

    splash_msg("Loading solvers and the user interface…")
    from ui.main_window import MainWindow

    splash_msg("Building the workspace…")
    window = MainWindow()
    window.show()
    if splash is not None:
        splash.finish(window)
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_file():
        path = sys.argv[1]
        if path.lower().endswith(".aeroflow"):
            QTimer.singleShot(800, lambda: window.open_project(path))
        else:
            QTimer.singleShot(800, lambda: window.load_file(path))
    log.info("%s %s started (Python %s, Qt binding PySide6, PyVista %s)", APP_NAME, APP_VERSION,
             sys.version.split()[0], pv.__version__)
    return int(app.exec())


if __name__ == "__main__":
    sys.exit(main())
