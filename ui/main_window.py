"""The AeroFlow Studio main window: layout, mode switching and all orchestration.

Layout: a 56 px top command bar (logo, menu bar, mode switcher, engine pill, export, help), a left
control dock, a central stacked view (CFD viewport / polar charts), a right tabbed dock (charts,
geometry info, activity log) and a 28 px status bar. Window geometry and dock layout persist
between sessions (``QSettings``); every dock can be re-opened from the View menu.

Threading: geometry loading, repair, all solves, sweeps and OpenFOAM detection run in
:mod:`ui.workers`. This class only reacts to their queued results on the GUI thread, where it
updates widgets and VTK.
"""

from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import QByteArray, QSettings, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QActionGroup, QCloseEvent, QDesktopServices, QDragEnterEvent, QDropEvent, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDockWidget, QFileDialog, QFrame, QHBoxLayout, QHeaderView, QLabel,
    QMainWindow,
    QMenu, QMenuBar, QMessageBox, QProgressBar, QPushButton, QSizePolicy, QStackedWidget, QTableWidget,
    QTableWidgetItem, QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

from config.settings import (
    APP_NAME, APP_VERSION, DEFAULT_WINDOW_SIZE, LEFT_DOCK_WIDTH, MAX_TRIANGLES_WARN, MESH_FILE_FILTER,
    MIN_WINDOW_SIZE, ORG_NAME, RIGHT_DOCK_WIDTH, STATUS_BAR_HEIGHT, SUPPORTED_MESH_EXTENSIONS, TOP_BAR_HEIGHT,
    AppMode, FlowConditions, GeometryPreset, GridQuality, ReferenceAreaMode, SolverEngine, get_paths,
)
from config.theme import PALETTE, make_icon, make_logo_pixmap, make_section_label, mono_font, set_property
from core import compute
from core.compute import Device
from core.geometry_manager import (
    GeometryError, GeometryManager, GeometryModel, LoadResult, align_nose, auto_orient, build_preset,
    center_model, convert_mm_to_m, deflect_flap, rotate_90, scale_to_length, scale_to_span, suggest_scale,
)
from core.instant_solver import InstantSolver
from core.openfoam_bridge import CaseSettings, OpenFOAMEnvironment
from core.polar_generator import default_export_name, export_html_report, export_polar_csv
from core.results import PolarData, SolverResult
from ui.cfd_panel import CFDPanel, SegmentedControl, scroll_wrap
from core.updates import ReleaseInfo, is_newer
from ui.device_selector import compute_relay
from ui.dialogs import ExportReportDialog, HelpDialog, OpenFOAMSetupDialog, open_issue_page
from ui.flowlab_panel import FlowLabPanel
from ui.run_history import RunHistoryWidget
from ui.toast import ToastManager
from ui.updates_ui import UpdateChecker, UpdateDialog
from ui.workers import (
    DetectOpenFOAMWorker, GridCheckWorker, InstantSolveWorker, LoadGeometryWorker, OpenFOAMPolarWorker, OpenFOAMWorker,
    OpenCaseWorker, PolarSweepWorker, RepairWorker, SweepRequest, TaskManager,
)
from utils.logger import ConsoleLogWidget, get_logger
from utils.sysinfo import system_report
from utils.validators import sanitize_filename, validate_sweep
from visualization.cfd_viewport import CFDViewport
from visualization.flowlab_view import FlowLabView
from visualization.telemetry_charts import (
    ChordCpChart, LiveForceChart, PolarCharts, ResidualChart, SpanLoadChart, export_plot_png,
)

log = get_logger("ui.main")

MODES: tuple[AppMode, ...] = (AppMode.CFD, AppMode.POLAR, AppMode.LIVE)

#: Worker types that "Abort" (Esc) may cancel. OpenFOAM *detection* is deliberately excluded, so an
#: abort never leaves the engine pill stuck on "detecting…".
_ABORTABLE = (InstantSolveWorker, PolarSweepWorker, OpenFOAMWorker, OpenFOAMPolarWorker, GridCheckWorker,
              LoadGeometryWorker, OpenCaseWorker, RepairWorker)

_SETTINGS_VERSION = 5         # bump when the dock layout changes so stale layouts are ignored


class MainWindow(QMainWindow):
    """Application main window."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setMinimumSize(*MIN_WINDOW_SIZE)
        self.resize(*DEFAULT_WINDOW_SIZE)
        self.setAcceptDrops(True)

        self.geometry_mgr = GeometryManager()
        # no background kernel warm-up yet: compiling (LLVM) while the 3-D view creates its OpenGL context
        # crashed start-up on some systems; _startup starts it once the window is up and drawn
        self.solver = InstantSolver(warmup=False)
        self.tasks = TaskManager(self)
        self.of_env = OpenFOAMEnvironment(detail="Detecting OpenFOAM…")
        self.engine = SolverEngine.INSTANT
        self.mode = AppMode.CFD
        self.result: Optional[SolverResult] = None
        self.polar: Optional[PolarData] = None
        self._polar_model: Optional[GeometryModel] = None
        self._solve_worker: Optional[Any] = None
        self._sweep_worker: Optional[Any] = None
        self._resolve_pending = False
        self._setup_dialog: Optional[OpenFOAMSetupDialog] = None
        self._error_box_open = False
        self._recording = False
        self._closing = False
        self._lab_user_paused = False      # remembers a manual pause of the Flow Lab across mode switches
        self._pinned: list[tuple[str, PolarData]] = []     # reference polars shown dashed
        self._experimental: list = []                       # imported measured polars (core.expdata)
        self._elevator_power: Optional[float] = None        # Cm_δe from the control-surface tool
        self._flight_dlg: Optional[Any] = None
        self._share: Optional[Any] = None                   # local-network share server (core.share_server)
        self._supersonic: Optional[Any] = None              # the Supersonic Lab window (created on demand)
        self._nozzle: Optional[Any] = None                  # the Rocket Nozzle Lab window (created on demand)
        self._tools: dict[str, Any] = {}                    # open tool windows by key
        self._lab_page: Optional[str] = None                # "supersonic" / "nozzle" while a lab page is shown
        self._docks_before_lab: tuple[bool, bool] = (True, True)
        self._tool_states: dict[str, dict] = {}             # their last inputs (saved in projects)
        self._pending_labs: dict[str, dict] = {}            # lab states from a project, applied when opened
        self.toasts = ToastManager(self, bottom_margin=STATUS_BAR_HEIGHT + 14)
        self._restore_compute_device()
        self._update_checker = UpdateChecker(self)
        self._update_checker.finished.connect(self._on_update_result)
        self._update_manual = False
        self._latest_release: Optional[ReleaseInfo] = None

        self._build_top_bar()
        self._build_central()
        self._build_left_dock()
        self._build_right_dock()
        self._build_status_bar()
        self._build_menus()
        self._connect()
        self._restore_layout()
        self._set_mode(AppMode.CFD)
        QTimer.singleShot(120, self._startup)

    # =====================================================================
    # Layout
    # =====================================================================
    def _build_top_bar(self) -> None:
        bar = QFrame()
        bar.setObjectName("TopBar")
        bar.setFixedHeight(TOP_BAR_HEIGHT)
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(16, 0, 12, 0)
        lay.setSpacing(10)
        logo = QLabel()
        logo.setPixmap(make_logo_pixmap(26))
        title = QLabel(APP_NAME)
        title.setObjectName("AppTitle")
        ver = QLabel(f"v{APP_VERSION}")
        ver.setProperty("role", "muted")
        lay.addWidget(logo)
        lay.addWidget(title)
        lay.addWidget(ver)
        self.menu_bar = QMenuBar()
        self.menu_bar.setNativeMenuBar(False)
        lay.addSpacing(8)
        lay.addWidget(self.menu_bar, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addStretch(1)
        # The workspace switch lives in the navigation rail now; the segmented control stays (hidden) as the
        # single source of the mode index used across the window.
        self.mode_switch = SegmentedControl([m.value for m in MODES])
        self.mode_switch.hide()
        self.btn_search = QPushButton("Search commands, workspaces and tools…")
        self.btn_search.setObjectName("SearchButton")
        self.btn_search.setIcon(make_icon("search", 15, PALETTE.text_dim))
        self.btn_search.setMinimumWidth(300)
        self.btn_search.setMaximumWidth(440)
        self.btn_search.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.btn_search.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_search.setToolTip("Command palette (Ctrl+K)")
        self.btn_search.clicked.connect(self.open_command_palette)
        kbd = QLabel("Ctrl K")
        kbd.setProperty("role", "unit")
        sb_lay = QHBoxLayout(self.btn_search)
        sb_lay.setContentsMargins(0, 0, 8, 0)
        sb_lay.addStretch(1)
        sb_lay.addWidget(kbd)
        lay.addWidget(self.btn_search, 2)
        lay.addStretch(1)
        self.btn_super = QPushButton("Supersonic Lab")
        self.btn_super.setIcon(make_icon("wind", 16))
        self.btn_super.setToolTip("Open the Supersonic Lab in its own window (Ctrl+4): shock waves above Mach 1")
        self.btn_super.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_super.clicked.connect(lambda: self.open_supersonic())
        self.btn_super.hide()                 # in the navigation rail
        self.btn_nozzle = QPushButton("Nozzle Lab")
        self.btn_nozzle.setIcon(make_icon("play", 16))
        self.btn_nozzle.setToolTip("Open the Rocket Nozzle Lab (Ctrl+5): rocket engine nozzles, exhaust plumes, "
                                   "shock diamonds and thrust, live from ignition")
        self.btn_nozzle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_nozzle.clicked.connect(lambda: self.open_nozzle())
        self.btn_nozzle.hide()
        self.engine_pill = QPushButton("Instant Aero Engine")
        self.engine_pill.setObjectName("EnginePill")
        self.engine_pill.setCursor(Qt.CursorShape.PointingHandCursor)
        self.engine_pill.setToolTip("Active solver engine — click to switch or to set up OpenFOAM")
        set_property(self.engine_pill, "state", "instant")
        lay.addWidget(self.engine_pill)
        self.btn_export = QToolButton()
        self.btn_export.setIcon(make_icon("export", 20))
        self.btn_export.setIconSize(QSize(20, 20))
        self.btn_export.setToolTip("Quick export: engineering report (Ctrl+E)")
        self.btn_help = QToolButton()
        self.btn_help.setIcon(make_icon("help", 20))
        self.btn_help.setIconSize(QSize(20, 20))
        self.btn_help.setToolTip("Help, shortcuts and about (F1)")
        self.btn_prefs = QToolButton()
        self.btn_prefs.setIcon(make_icon("settings", 20))
        self.btn_prefs.setIconSize(QSize(20, 20))
        self.btn_prefs.setToolTip("Preferences (Ctrl+,)")
        self.btn_prefs.clicked.connect(self.open_preferences)
        lay.addWidget(self.btn_export)
        lay.addWidget(self.btn_help)
        lay.addWidget(self.btn_prefs)
        self.setMenuWidget(bar)

    def _build_central(self) -> None:
        self.stack = QStackedWidget()
        self.cfd_view = CFDViewport()
        self.stack.addWidget(self.cfd_view)
        # Polar page
        polar_page = QWidget()
        polar_page.setObjectName("Root")
        pl = QVBoxLayout(polar_page)
        pl.setContentsMargins(16, 16, 16, 16)
        pl.setSpacing(12)
        head = QHBoxLayout()
        head.addWidget(make_section_label("Aerodynamic polar"))
        head.addStretch(1)
        self.polar_headline = QLabel("Run a polar sweep from the left panel (Polar sweep card).")
        self.polar_headline.setProperty("role", "muted")
        self.polar_headline.setFont(mono_font(12))
        self.btn_pin = QPushButton("Pin for comparison")
        self.btn_pin.setToolTip("Keep the current polar as a dashed reference curve (up to 4) to compare "
                                "other shapes or conditions against it")
        self.btn_unpin = QPushButton("Clear pinned")
        self.btn_unpin.setProperty("role", "ghost")
        self.btn_pin.clicked.connect(self._pin_polar)
        self.btn_unpin.clicked.connect(self._clear_pins)
        self.chk_theory = QCheckBox("Theory")
        self.chk_theory.setChecked(True)
        self.chk_theory.setToolTip("Dotted reference curves from classical theory for this wing's aspect ratio: "
                                   "Helmbold lifting-line lift slope and the ideal drag polar CD0 + CL²/(π·0.9·AR)")
        self.btn_data = QPushButton("Import data…")
        self.btn_data.setToolTip("Overlay measured polars (CSV, TSV or XFOIL polar files), with error bars")
        self.btn_data.clicked.connect(self.import_experimental)
        self.btn_nodata = QPushButton("Clear data")
        self.btn_nodata.setProperty("role", "ghost")
        self.btn_nodata.clicked.connect(self.clear_experimental)
        head.addWidget(self.chk_theory)
        head.addWidget(self.btn_data)
        head.addWidget(self.btn_nodata)
        head.addWidget(self.btn_pin)
        head.addWidget(self.btn_unpin)
        pl.addLayout(head)
        self.polar_headline.setWordWrap(True)
        pl.addWidget(self.polar_headline)              # own line: the summary never collides with buttons
        self.polar_big = PolarCharts(horizontal=True)
        self.chk_theory.toggled.connect(self.polar_big.set_show_theory)
        pl.addWidget(self.polar_big, 1)
        self.stack.addWidget(polar_page)
        # Live Flow Lab page
        self.lab_view = FlowLabView()
        self.stack.addWidget(self.lab_view)
        # Home screen
        from ui.shell import HomePage, NavItem, NavRail

        self.home = HomePage()
        self.home.activated.connect(self._on_nav)
        self.home.open_recent.connect(self._open_recent_path)
        self.stack.addWidget(self.home)
        self._home_visible = False
        self._docks_before_home: tuple[bool, bool] = (True, True)
        self.setCentralWidget(self.stack)
        self.rail = NavRail(
            [[NavItem("home", "Home", "home", "Home: workspaces, recent projects, what's new (Alt+Home)")],
             [NavItem("cfd", "Tunnel", "wind", "Wind tunnel: 3-D streamlines, pressure and forces (Ctrl+1)"),
              NavItem("polar", "Polar", "chart", "Polar analysis: CL, CD and L/D across angles of attack (Ctrl+2)"),
              NavItem("live", "Live", "waves", "Live Flow Lab: a real-time 2-D wind tunnel (Ctrl+3)")],
             [NavItem("supersonic", "Mach", "shock", "Supersonic Lab: shock waves above Mach 1 (Ctrl+4)",
                      self._labs_embedded()),
              NavItem("nozzle", "Nozzle", "rocket", "Rocket Nozzle Lab: engines, plumes, thrust (Ctrl+5)",
                      self._labs_embedded())],
             [NavItem("airfoil", "Airfoil", "airfoil", "Airfoil analysis: panel method (Ctrl+Shift+A)", False),
              NavItem("wing", "Wing", "wing", "Wing analysis: lifting line (Ctrl+Shift+W)", False),
              NavItem("calc", "Calc", "calculator", "Aero calculator (Ctrl+Shift+U)", False)]],
            bottom=[NavItem("guide", "Guide", "book", "Guide: what everything means (Shift+F1)", False),
                    NavItem("settings", "Settings", "settings", "Preferences (Ctrl+,)", False)])
        self.rail.activated.connect(self._on_nav)
        self.addToolBar(Qt.ToolBarArea.LeftToolBarArea, self.rail)

    def _build_left_dock(self) -> None:
        self.left_dock = QDockWidget("Controls", self)
        self.left_dock.setObjectName("LeftDock")
        self.left_dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)
        self.left_dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetClosable |
                                   QDockWidget.DockWidgetFeature.DockWidgetMovable)
        self.left_dock.setTitleBarWidget(QWidget())
        self.cfd_panel = CFDPanel()
        self.lab_panel = FlowLabPanel(self.lab_view)
        self.left_scroll = scroll_wrap(self.cfd_panel)
        self.left_stack = QStackedWidget()
        self.left_stack.addWidget(self.left_scroll)
        self.left_stack.addWidget(scroll_wrap(self.lab_panel))
        self.left_stack.setMinimumWidth(LEFT_DOCK_WIDTH - 20)
        self.left_dock.setWidget(self.left_stack)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.left_dock)
        self.resizeDocks([self.left_dock], [LEFT_DOCK_WIDTH], Qt.Orientation.Horizontal)

    def _build_right_dock(self) -> None:
        self.right_dock = QDockWidget("Analysis", self)
        self.right_dock.setObjectName("RightDock")
        self.right_dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetClosable |
                                    QDockWidget.DockWidgetFeature.DockWidgetMovable)
        self.right_dock.setTitleBarWidget(QWidget())
        self.tabs = QTabWidget()
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setElideMode(Qt.TextElideMode.ElideNone)
        # Charts tab
        charts = QWidget()
        charts.setObjectName("Root")
        cl = QVBoxLayout(charts)
        cl.setContentsMargins(8, 8, 8, 8)
        cl.setSpacing(10)
        self.residual_chart = ResidualChart()
        self.cp_chart = ChordCpChart()
        self.polar_mini = PolarCharts(horizontal=False)
        self.live_chart = LiveForceChart()
        self.live_chart.setMinimumHeight(320)
        self.span_chart = SpanLoadChart()
        for w in (self.live_chart, self.residual_chart, self.cp_chart, self.span_chart, self.polar_mini):
            cl.addWidget(w)
        cl.addStretch(1)
        self.tabs.addTab(scroll_wrap(charts), make_icon("chart", 16), "Charts")
        # Geometry tab
        geo = QWidget()
        geo.setObjectName("Root")
        gl = QVBoxLayout(geo)
        gl.setContentsMargins(8, 8, 8, 8)
        self.geo_badge = QLabel("No geometry")
        self.geo_badge.setProperty("role", "badge")
        gl.addWidget(self.geo_badge, alignment=Qt.AlignmentFlag.AlignLeft)
        self.geo_table = QTableWidget(0, 2)
        self.geo_table.setHorizontalHeaderLabels(["Property", "Value"])
        self.geo_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.geo_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.geo_table.verticalHeader().setVisible(False)
        self.geo_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.geo_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.geo_table.setFont(mono_font(12))
        gl.addWidget(self.geo_table, 1)
        self.geo_history = QLabel("")
        self.geo_history.setProperty("role", "muted")
        self.geo_history.setWordWrap(True)
        gl.addWidget(self.geo_history)
        self.tabs.addTab(geo, make_icon("info", 16), "Model")
        # Log tab
        logw = QWidget()
        logw.setObjectName("Root")
        ll = QVBoxLayout(logw)
        ll.setContentsMargins(8, 8, 8, 8)
        row = QHBoxLayout()
        self.log_level = QComboBox()
        for name, lvl in (("All", logging.DEBUG), ("Info", logging.INFO), ("Warnings", logging.WARNING),
                          ("Errors", logging.ERROR)):
            self.log_level.addItem(name, lvl)
        self.log_level.setCurrentIndex(1)
        clear = QPushButton("Clear")
        clear.setProperty("role", "ghost")
        save = QPushButton("Save…")
        save.setProperty("role", "ghost")
        row.addWidget(QLabel("Show"))
        row.addWidget(self.log_level)
        row.addStretch(1)
        row.addWidget(clear)
        row.addWidget(save)
        ll.addLayout(row)
        self.console = ConsoleLogWidget()
        self.console.setObjectName("Console")
        self.console.attach()
        self.console.set_min_level(logging.INFO)
        ll.addWidget(self.console, 1)
        self.log_level.currentIndexChanged.connect(lambda _i: self.console.set_min_level(self.log_level.currentData()))
        clear.clicked.connect(self.console.clear_log)
        save.clicked.connect(lambda: self.console.save_to_file())
        self.tabs.addTab(logw, make_icon("grid", 16), "Log")
        self.runs = RunHistoryWidget()
        self.tabs.insertTab(2, self.runs, make_icon("chart", 16), "Runs")
        self.tabs.setMinimumWidth(RIGHT_DOCK_WIDTH - 20)
        self.right_dock.setWidget(self.tabs)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.right_dock)
        self.resizeDocks([self.right_dock], [RIGHT_DOCK_WIDTH], Qt.Orientation.Horizontal)

    def _build_status_bar(self) -> None:
        sb = self.statusBar()
        sb.setFixedHeight(STATUS_BAR_HEIGHT)
        sb.setSizeGripEnabled(False)
        self.sb_mesh = QLabel("No geometry")
        self.sb_engine = QLabel("Instant Aero Engine")
        self.sb_engine.setProperty("role", "muted")
        self.sb_msg = QLabel("")
        self.sb_msg.setProperty("role", "muted")
        self.sb_progress = QProgressBar()
        self.sb_progress.setRange(0, 1000)
        self.sb_progress.setFixedWidth(220)
        self.sb_progress.setFixedHeight(12)
        self.sb_progress.setTextVisible(False)
        self.sb_progress.hide()
        self.sb_fps = QLabel("— FPS")
        self.sb_fps.setFont(mono_font(11))
        self.sb_fps.setProperty("role", "muted")
        sb.addWidget(self.sb_mesh)
        sb.addWidget(self._divider())
        sb.addWidget(self.sb_engine)
        sb.addWidget(self._divider())
        sb.addWidget(self.sb_msg, 1)
        self.sb_update = QPushButton("")
        self.sb_update.setProperty("role", "ghost")
        self.sb_update.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sb_update.setToolTip("A newer version is available — click for details")
        self.sb_update.clicked.connect(self._show_update_dialog)
        self.sb_update.hide()
        sb.addPermanentWidget(self.sb_update)
        self.sb_device = QLabel("")
        self.sb_device.setFont(mono_font(11))
        self.sb_device.setProperty("role", "muted")
        self.sb_device.setToolTip("Where the Live Flow Lab and the Supersonic Lab run (Simulation ▸ Compute device)")
        sb.addPermanentWidget(self.sb_progress)
        sb.addPermanentWidget(self.sb_device)
        sb.addPermanentWidget(self._divider())
        sb.addPermanentWidget(self.sb_fps)

    @staticmethod
    def _divider() -> QFrame:
        d = QFrame()
        d.setFrameShape(QFrame.Shape.VLine)
        d.setStyleSheet(f"color: {PALETTE.border};")
        return d

    def _action(self, menu: Any, text: str, fn: Callable[[], Any], shortcut: str = "", tip: str = "") -> QAction:
        """Create a menu action that is also registered on the window, so its shortcut works everywhere."""
        act = QAction(text, self)
        if shortcut:
            act.setShortcut(QKeySequence(shortcut))
            act.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        if tip:
            act.setStatusTip(tip)
            act.setToolTip(tip)
        act.triggered.connect(lambda _checked=False: fn())
        menu.addAction(act)
        self.addAction(act)
        return act

    def _build_menus(self) -> None:
        mb = self.menu_bar
        a = self._action
        m_file = mb.addMenu("&File")
        a(m_file, "Open project…", self.open_project_dialog, "Ctrl+Shift+O",
          "Reopen a saved session (.aeroflow): geometry, conditions, settings, camera and polar")
        a(m_file, "Save project", self.save_project, "Ctrl+Alt+S", "Save the whole session as one .aeroflow file")
        a(m_file, "Save project as…", lambda: self.save_project(ask=True))
        a(m_file, "New from template…", self.open_templates, "",
          "Start from a ready-made design: light aircraft, sailplane, model rocket, drone, wind turbine")
        m_file.addSeparator()
        a(m_file, "Import geometry…", self.import_dialog, "Ctrl+O", "Load an STL / OBJ / PLY / OFF / VTK mesh")
        a(m_file, "Open OpenFOAM results…", self.open_case_dialog, "",
          "Show the flow of a finished OpenFOAM case folder (one AeroFlow did not set up, too): streamlines, "
          "slices, surface pressure")
        self.m_recent = m_file.addMenu("Open recent")
        self.m_recent.aboutToShow.connect(self._fill_recent_menu)
        m_file.addSeparator()
        a(m_file, "Export report…", self.export_report, "Ctrl+E", "Self-contained HTML engineering report")
        a(m_file, "Combined report (PDF)…", self.export_combined_report, "Ctrl+Shift+R",
          "One report with a title page, your logo and notes, combining the wind tunnel, polar, labs and open tools")
        a(m_file, "Export polar CSV…", self.export_csv, "", "The last polar sweep as CSV")
        a(m_file, "Share on the local network…", self.open_share, "",
          "Give people on your network a link to chosen reports, PDFs, charts and videos - read-only, nothing "
          "uploaded")
        a(m_file, "Import experimental data…", self.import_experimental, "",
          "Overlay measured polars (CSV, TSV or XFOIL polar files) with error bars on the polar charts")
        a(m_file, "Export run history CSV…", self._export_runs, "", "Every solve of this session as CSV")
        a(m_file, "Save screenshot…", self.screenshot_dialog, "Ctrl+S", "4K screenshot of the active view")
        a(m_file, "Save screenshot (transparent background)…", lambda: self.screenshot_dialog(transparent=True),
          "Ctrl+Shift+S", "4K PNG of the 3-D view without background or floor - for slides and papers")
        a(m_file, "Record animation (MP4 / GIF)…", self.record_gif, "", "Rotating flow animation")
        a(m_file, "Save streamline replay video (MP4 / GIF)…", self.record_replay, "",
          "The streamlines growing from the seeds over and through the shape, the camera orbiting slowly")
        a(m_file, "Record any window with a title card…", self.open_recorder, "Ctrl+Alt+R",
          "Film a lab, a tool window, the 3-D view or the charts as MP4 or GIF, opened by a title card")
        m_file.addSeparator()
        a(m_file, "Export flow field (ParaView / VTK)…", self.export_vtk, "",
          "Flow field, surface Cp and streamlines as a VTK multiblock (.vtm)")
        a(m_file, "Open result in ParaView", self.open_in_paraview, "", "Export and open the result in ParaView")
        m_file.addSeparator()
        a(m_file, "Open data folder", lambda: self._open_folder(get_paths().root), "", "Logs, cases and exports")
        m_file.addSeparator()
        a(m_file, "Quit", self.close, "Ctrl+Q")

        m_edit = mb.addMenu("&Edit")
        a(m_edit, "Undo geometry change", lambda: self._geometry_op("undo", None), "Ctrl+Z")
        a(m_edit, "Repair mesh", lambda: self._geometry_op("repair", None))
        a(m_edit, "Centre model", lambda: self._geometry_op("center", None))
        a(m_edit, "Auto-orient (nose → wind)", lambda: self._geometry_op("auto_orient", None))

        m_view = mb.addMenu("&View")
        a(m_view, "Wind tunnel", lambda: self._set_mode(AppMode.CFD), "Ctrl+1")
        a(m_view, "Polar analysis", lambda: self._set_mode(AppMode.POLAR), "Ctrl+2")
        a(m_view, "Live Flow Lab", lambda: self._set_mode(AppMode.LIVE), "Ctrl+3")
        a(m_view, "Supersonic Lab", self.open_supersonic, "Ctrl+4",
          "Detailed Mach > 1 simulation: shock waves, expansion fans, bow shocks and theory comparison")
        a(m_view, "Rocket Nozzle Lab", self.open_nozzle, "Ctrl+5",
          "Rocket engine nozzle and exhaust plume: ignition, shock diamonds, thrust and Isp vs 1-D theory")
        m_view.addSeparator()
        a(m_view, "Home", self.show_home, "Alt+Home", "The start screen: workspaces, recent projects, what's new")
        a(m_view, "Command palette…", self.open_command_palette, "Ctrl+K", "Search and run any command")
        a(m_view, "Preferences (theme, accent, interface size)…", self.open_preferences, "Ctrl+,",
          "Light or dark theme, accent colour, interface size, start-up and compute device")
        m_view.addSeparator()
        for key, label in (("iso", "Isometric view"), ("front", "Front view"), ("top", "Top view"),
                           ("side", "Side view"), ("reset", "Reset camera")):
            a(m_view, label, lambda k=key: self.cfd_view.view(k))
        m_view.addSeparator()
        a(m_view, "Spanwise Cp sections…", self.open_section_cp, "Ctrl+Shift+C",
          "Chordwise pressure distributions at several stations along the span")
        m_units = m_view.addMenu("Units")
        ugroup = QActionGroup(self)
        self._unit_actions: dict[str, QAction] = {}
        for name, label in (("SI", "SI (m/s, m, kg, N, Pa)"), ("Imperial", "Imperial (kt, ft, lb, lbf, psi)"),
                            ("Mixed", "Mixed (knots and feet, otherwise SI)"), ("Custom", "Custom…")):
            act = QAction(label, self, checkable=True)
            act.triggered.connect(lambda _c=False, n=name: self._set_units(n) if n != "Custom"
                                  else self._custom_units())
            ugroup.addAction(act)
            m_units.addAction(act)
            self._unit_actions[name] = act
        m_bm = m_view.addMenu("Camera bookmarks")
        for i in range(1, 4):
            a(m_bm, f"Go to view {i}", lambda n=i: self._goto_bookmark(n), f"Alt+{i}")
        m_bm.addSeparator()
        for i in range(1, 4):
            a(m_bm, f"Save current view as {i}", lambda n=i: self._save_bookmark(n), f"Ctrl+Alt+{i}")
        m_view.addSeparator()
        left = self.left_dock.toggleViewAction()
        left.setText("Controls panel")
        left.setShortcut(QKeySequence("F9"))
        right = self.right_dock.toggleViewAction()
        right.setText("Analysis panel")
        right.setShortcut(QKeySequence("F10"))
        for act in (left, right):
            m_view.addAction(act)
            self.addAction(act)
        a(m_view, "Reset panel layout", self._reset_layout)
        m_ann = m_view.addMenu("Notes")
        a(m_ann, "Pin a note on the 3-D view (click a spot)…", lambda: (self._set_mode(AppMode.CFD),
                                                                       self.cfd_view.set_probe_mode("note")),
          "Ctrl+Alt+N", "Click a point on the model or the slice, then type the note")
        a(m_ann, "Remove the notes from the 3-D view", lambda: self.cfd_view.clear_notes_3d())
        a(m_ann, "Notes on charts: right-click any chart", lambda: self.notify(
            "Right-click any chart to pin a note or an arrow; right-click again to remove them."))
        m_scr = m_view.addMenu("Windows and screens")
        a(m_scr, "Move the active window to the next screen", self.move_to_next_screen, "Ctrl+Alt+Right",
          "Send the window you are using (a tool, a lab, or the main window) to your next monitor")
        a(m_scr, "Pop the lab out into its own window", self.pop_out_lab, "Ctrl+Alt+Up",
          "Take the Supersonic or Nozzle Lab out of the main window - e.g. to put it on a second screen")
        a(m_scr, "Put the lab back into the main window", self.dock_lab, "Ctrl+Alt+Down")
        a(m_scr, "Next panel (keyboard)", lambda: self._cycle_regions(False), "F6",
          "Move the keyboard focus to the next panel: rail, controls, view, analysis")
        a(m_scr, "Previous panel (keyboard)", lambda: self._cycle_regions(True), "Shift+F6")
        a(m_scr, "Forget window positions", self._forget_windows, "",
          "Tools and labs open at their default places again")
        self.m_layouts = m_view.addMenu("Layouts")
        self.m_layouts.aboutToShow.connect(self._fill_layouts_menu)
        self._fill_layouts_menu()

        m_sim = mb.addMenu("&Simulation")
        a(m_sim, "Run", self.run_simulation, "Ctrl+R", "Solve the current geometry")
        a(m_sim, "Abort", self.abort, "Esc", "Stop the running solve or sweep")
        a(m_sim, "Flight dynamics (trim, modes, response)…", self.open_flight_dynamics, "",
          "Trim the aircraft from its polar, find the short-period and phugoid modes, simulate gusts and inputs")
        a(m_sim, "Propeller analysis (BEM)…", self.open_propeller_tool, "",
          "Fast propeller thrust, torque, power and efficiency curves by blade-element momentum theory")
        a(m_sim, "Parametric study…", self.open_param_study, "Ctrl+Shift+P",
          "Sweep sideslip, speed (Reynolds / Mach), altitude or angle of attack and plot CL, CD, CM, L/D")
        a(m_sim, "Design of experiments (batch runs)…", self.open_doe, "Ctrl+Shift+E",
          "Vary several conditions together (full factorial, Latin hypercube, central composite): main effects, "
          "a response map, a fitted response surface and its optimum")
        a(m_sim, "Polar corrections (ground effect, tunnel walls)…", self.open_corrections, "",
          "The polar near the ground (takeoff, landing), or measured tunnel data corrected to free air")
        m_replay = m_sim.addMenu("Streamline replay (animation)")
        a(m_replay, "Play: coloured by speed", lambda: self.replay_streamlines("speed"), "Ctrl+Shift+Y",
          "Watch the streamlines start upstream and flow over the shape to where they end up")
        a(m_replay, "Play: coloured by deflection", lambda: self.replay_streamlines("deflection"), "",
          "Colour by how far the shape has turned the flow from its original direction")
        a(m_replay, "Stop", lambda: self.cfd_view.stop_replay(), "", "Back to the normal streamlines")
        a(m_sim, "Pin result for comparison", self.pin_result, "",
          "Remember the current result and polar as 'A' to compare later designs against")
        a(m_sim, "Compare with pinned result…", self.compare_results, "Ctrl+Shift+K",
          "Side-by-side 3-D views (linked cameras), coefficient differences, a ΔCp surface, and the polars "
          "overlaid with their differences")
        a(m_sim, "Play transient result…", self.play_transient, "",
          "Step through the frames of a transient OpenFOAM run, with CL / CD against time")
        a(m_sim, "Compare two project files…", self.compare_projects, "",
          "Overlay the polars of two saved .aeroflow projects with their differences and key figures")
        a(m_sim, "Grid convergence check…", self.grid_check, "",
          "Solve on the Coarse, Medium and Fine grids: Richardson extrapolation and the grid convergence index")
        m_sim.addSeparator()
        a(m_sim, "Use Instant Aero Engine", lambda: self._set_engine(SolverEngine.INSTANT))
        a(m_sim, "Use OpenFOAM", lambda: self._set_engine(SolverEngine.OPENFOAM))
        a(m_sim, "OpenFOAM setup guide…", self._show_setup_dialog)
        a(m_sim, "Re-detect OpenFOAM", self.detect_openfoam)
        a(m_sim, "Run on another computer (SSH)…", self.open_remote, "",
          "Send an OpenFOAM case to a workstation or server, run it there and fetch the results")
        m_sim.addSeparator()
        m_dev = m_sim.addMenu("Compute device (Live / Supersonic Labs)")
        group = QActionGroup(self)
        group.setExclusive(True)
        self._device_actions: dict[Device, QAction] = {}
        for dev in Device:
            act = QAction(dev.label, self, checkable=True)
            act.triggered.connect(lambda _c=False, d=dev: compute.set_preference(d))
            group.addAction(act)
            m_dev.addAction(act)
            self._device_actions[dev] = act

        m_tools = mb.addMenu("&Tools")
        a(m_tools, "Airfoil analysis (panel method)…", self.open_airfoil_tool, "Ctrl+Shift+A",
          "Cp distribution, lift curve, stall estimate and drag polar of a NACA or imported airfoil")
        a(m_tools, "Aircraft design (sizing, stability, performance)…", self.open_aircraft_tool, "Ctrl+Shift+D",
          "Wing and tail sizing, static margin, thrust required vs available, climb, range and endurance")
        a(m_tools, "Material and propellant libraries…", self.open_libraries, "",
          "Built-in and your own materials (metals, composites, ablators) and propellants; import and export them")
        a(m_tools, "Weight and balance…", self.open_weight_balance, "",
          "Loading sheet: masses and arms, the CG envelope, the standard loading cases, the fuel line and the static "
          "margin")
        a(m_tools, "Mission planner (stages, Δv, payload to orbit)…", self.open_mission_tool, "Ctrl+Shift+M",
          "Stack stages with engines from the engine library; Δv budget, payload, optimal split, ascent")
        a(m_tools, "Wing analysis (lifting line)…", self.open_wing_tool, "Ctrl+Shift+W",
          "Spanwise lift, induced drag, span efficiency and where the wing stalls first")
        a(m_tools, "Aero calculator (atmosphere, Mach, Reynolds)…", self.open_aero_calc, "Ctrl+Shift+U",
          "Standard atmosphere, flight-condition numbers, lift and stall speed")
        a(m_tools, "Flight dynamics (trim, modes, response)…", self.open_flight_dynamics, "",
          "Longitudinal stability from the last polar")
        a(m_tools, "Propeller analysis (BEM)…", self.open_propeller_tool, "", "Blade-element momentum theory")
        m_tools.addSeparator()
        a(m_tools, "Pipe system and pump (internal flow)…", self.open_pipes, "",
          "Pipes, bends, valves and a pump you can switch on and off: flow rate, pressure drop, NPSH, start-up")
        a(m_tools, "Airfoil database (UIUC)…", self.open_airfoil_db, "",
          "1,600 measured airfoil shapes: search by name, thickness and camber, analyse or save them")
        a(m_tools, "Performance (where the time goes)…", self.open_profiler, "",
          "Time per solver step and the CPU / GPU load, live")
        a(m_tools, "Scripting console (Python)…", self.open_console, "Ctrl+Shift+J",
          "Automate the program in Python: af.solve(), af.polar(), the physics modules and NumPy")
        a(m_tools, "Shape optimisation (airfoil, wing)…", self.open_shape_opt, "",
          "Let the program change an airfoil (NACA family or free CST shape) or a wing's taper and twist for the "
          "best L/D, endurance or CL,max within your constraints")
        a(m_tools, "Inverse airfoil design (shape from pressures)…", self.open_inverse, "",
          "Drag the pressure distribution you want; the program finds the airfoil that produces it")
        a(m_tools, "Control surfaces (hinge moments, roll and rudder power)…", self.open_control_surfaces, "",
          "Flap effectiveness and hinge moments from the panel method, stick forces, aileron roll rate, rudder "
          "authority and the minimum control speed; sends the elevator power to Flight dynamics")
        a(m_tools, "Propeller-wing interaction (slipstream)…", self.open_slipstream, "",
          "How the propellers' slipstream changes the wing's spanwise lift, its lift and its drag")
        a(m_tools, "Atmospheric entry (heating, g-load, heat shield)…", self.open_entry, "",
          "Entry trajectory of a capsule or entry body at Earth, Mars or Titan: peak heating, g-load, the entry "
          "corridor and the heat-shield thickness")
        a(m_tools, "Unsteady aerodynamics (dynamic stall, gusts, flutter)…", self.open_unsteady, "",
          "Pitching and plunging airfoils with dynamic stall, gust response and the flutter speed of a wing section")
        from ui.extra_tools import EXTRA_TOOLS

        m_more = m_tools.addMenu("More analyses")
        for key, (label, _cls, tip) in EXTRA_TOOLS.items():
            a(m_more, label, lambda _c=False, k=key: self.open_extra(k), "", tip)

        m_plug = mb.addMenu("&Plugins")
        a(m_plug, "Open plugins folder", lambda: self._open_folder(__import__("core.plugins", fromlist=["x"]).plugin_dir()),
          "", "Put plugin .py files here; they load at the next start (an example is inside)")
        a(m_plug, "Loaded plugins…", self.show_plugins, "", "Which plugins loaded, their commands and any errors")
        m_plug.addSeparator()
        self._plugin_menu = m_plug

        m_help = mb.addMenu("&Help")
        a(m_help, "Help and shortcuts", self.show_help, "F1")
        a(m_help, "Guide (what everything means)…", lambda: __import__("ui.guide", fromlist=["show_guide"]).show_guide(self),
          "Shift+F1", "Explanations of each lab and of the physics on screen")
        a(m_help, "Take the tour", self.start_tour, "", "A two-minute guided tour of the window")
        from ui.tutorials import TUTORIALS

        m_tut = m_help.addMenu("Tutorials")
        for key, (label, _fn) in TUTORIALS.items():
            a(m_tut, label, lambda _c=False, k=key: self.start_tutorial(k), "", "A hands-on exercise, step by step")
        a(m_help, "Validation report…", self.validation_report, "",
          "Run the benchmark cases against measured data and exact solutions, and open the report")
        a(m_help, "Open log folder", lambda: self._open_folder(get_paths().logs))
        m_help.addSeparator()
        a(m_help, "Check for updates…", lambda: self.check_for_updates(manual=True), "",
          "Look for a newer release on GitHub")
        self._act_auto_update = QAction("Check for updates automatically", self, checkable=True)
        self._act_auto_update.setChecked(self._auto_update_enabled())
        self._act_auto_update.toggled.connect(lambda on: self._settings().setValue("updates/auto", bool(on)))
        m_help.addAction(self._act_auto_update)
        a(m_help, "Report a problem…", lambda: open_issue_page(system_report(self._openfoam_summary())), "",
          "Open a pre-filled GitHub issue in your browser")
        m_help.addSeparator()
        a(m_help, f"About {APP_NAME}", lambda: self.show_help(tab="About"))
        from core import plugins, profiler

        profiler.instrument()
        try:
            self._plugins = plugins.load_all(self, m_plug)
        except Exception as exc:  # noqa: BLE001 - plugins never block the start
            log.warning("Plugins not loaded: %s", exc)
            self._plugins = []
        from ui.i18n import translate_menus

        translate_menus(mb)

    def _connect(self) -> None:
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(30)
        self._preview_timer.timeout.connect(self._run_preview)
        self.mode_switch.changed.connect(lambda i: self._set_mode(MODES[i]))
        self.engine_pill.clicked.connect(self._on_engine_pill)
        self.btn_export.clicked.connect(self.export_report)
        self.btn_help.clicked.connect(self.show_help)
        p = self.cfd_panel
        p.preset_requested.connect(self._on_preset)
        p.import_requested.connect(self.import_dialog)
        p.geometry_op.connect(self._geometry_op)
        p.reference_mode_changed.connect(self._on_reference_mode)
        p.conditions_committed.connect(self._on_conditions_committed)
        p.conditions_changed.connect(self._on_conditions_live)
        p.run_requested.connect(self.run_simulation)
        p.abort_requested.connect(self.abort)
        p.engine_changed.connect(self._set_engine)
        p.visuals_changed.connect(self.cfd_view.update_settings)
        p.slice_sweep_requested.connect(self._on_slice_sweep)
        p.probe_mode_changed.connect(self.cfd_view.set_probe_mode)
        p.clear_seeds_requested.connect(self.cfd_view.clear_user_seeds)
        self.cfd_view.probe_line_ready.connect(self._show_line_probe)
        self.cfd_view.face_picked.connect(self._face_picked)
        p.flow_type_changed.connect(self._on_flow_type)
        p.internal_preset_requested.connect(self._load_internal)
        p.ends_requested.connect(self._ends_request)
        self.cfd_view.slice_position_changed.connect(p.show_slice_position)
        p.sweep_requested.connect(self.run_sweep)
        p.export_requested.connect(self._on_export)
        self.cfd_view.file_dropped.connect(self.load_file)
        self.cfd_view.fps_changed.connect(lambda f: self._show_fps(f, AppMode.CFD))
        self.cfd_view.status_message.connect(self._status)
        self.cfd_view.screenshot_requested.connect(self.screenshot_dialog)
        self.lab_view.fps_changed.connect(lambda f: self._show_fps(f, AppMode.LIVE))
        self.lab_view.stats_changed.connect(self.live_chart.update_stats)
        self.lab_view.status_message.connect(self._status)
        self.lab_panel.status_message.connect(self._status)
        self.runs.apply_requested.connect(self._apply_run_conditions)
        self.tasks.busy_changed.connect(self._on_busy)
        compute_relay().changed.connect(self._on_compute_changed)
        self._on_compute_changed()
        self._set_units(str(self._settings().value("ui/units", "SI")), self._saved_custom_units())

    # =====================================================================
    # Persistence
    # =====================================================================
    @staticmethod
    def _settings() -> QSettings:
        return QSettings(ORG_NAME, APP_NAME)

    def _restore_layout(self) -> None:
        s = self._settings()
        self._default_state = self.saveState(_SETTINGS_VERSION)
        try:
            geo = s.value("window/geometry")
            state = s.value("window/state")
            if isinstance(geo, QByteArray) and not geo.isEmpty():
                self.restoreGeometry(geo)
            if isinstance(state, QByteArray) and not state.isEmpty():
                self.restoreState(state, _SETTINGS_VERSION)
        except Exception as exc:  # noqa: BLE001 - a corrupt settings file must never block start-up
            log.debug("Ignoring saved window layout: %s", exc)
        # Both docks closed last session would leave no hint how to get them back. (isHidden, not isVisible:
        # before the window is shown nothing is "visible", which reset - and discarded - every saved layout,
        # and resizing docks on a not-yet-shown maximised window crashed start-up.)
        if self.left_dock.isHidden() and self.right_dock.isHidden():
            self._reset_layout()

    def _reset_layout(self) -> None:
        self.restoreState(self._default_state, _SETTINGS_VERSION)
        self.left_dock.show()
        self.right_dock.show()

        def size_docks() -> None:
            self.resizeDocks([self.left_dock, self.right_dock], [LEFT_DOCK_WIDTH, RIGHT_DOCK_WIDTH],
                             Qt.Orientation.Horizontal)

        if self.isVisible():
            size_docks()
        else:                                   # resizing docks before the first show is unsafe: do it after
            QTimer.singleShot(0, size_docks)

    # -- named and per-workspace layouts -----------------------------------------------------------
    BUILTIN_LAYOUTS = ("Default", "Focus on the 3-D view", "Wide analysis panel")

    def _remember_layouts(self) -> bool:
        v = self._settings().value("layouts/per_workspace", True)
        return v if isinstance(v, bool) else str(v).lower() not in ("false", "0")

    def _layout_names(self) -> list[str]:
        v = self._settings().value("layouts/names", [])
        if isinstance(v, str):
            v = [v]
        return [str(x) for x in (v or [])]

    def _fill_layouts_menu(self) -> None:
        menu = self.m_layouts
        menu.clear()
        for name in self.BUILTIN_LAYOUTS:
            menu.addAction(name, lambda n=name: self.apply_layout(n))
        names = self._layout_names()
        if names:
            menu.addSeparator()
            for name in names:
                menu.addAction(name, lambda n=name: self.apply_layout(n))
        menu.addSeparator()
        menu.addAction("Save current layout as…", self.save_layout_as)
        act = menu.addAction("Delete a saved layout…", self.delete_layout)
        act.setEnabled(bool(names))
        menu.addSeparator()
        rem = menu.addAction("Remember the layout of each workspace")
        rem.setCheckable(True)
        rem.setChecked(self._remember_layouts())
        rem.toggled.connect(lambda on: self._settings().setValue("layouts/per_workspace", bool(on)))

    def apply_layout(self, name: str) -> None:
        self._leave_home()
        if name == "Default":
            self._reset_layout()
        elif name == "Focus on the 3-D view":
            self.left_dock.hide()
            self.right_dock.hide()
        elif name == "Wide analysis panel":
            self.left_dock.show()
            self.right_dock.show()
            self.resizeDocks([self.left_dock, self.right_dock], [LEFT_DOCK_WIDTH, max(int(self.width() * 0.42), 520)],
                             Qt.Orientation.Horizontal)
        else:
            state = self._settings().value(f"layouts/named/{name}")
            if not isinstance(state, QByteArray) or state.isEmpty():
                self.notify(f"The layout '{name}' could not be read.", "warning")
                return
            self.restoreState(state, _SETTINGS_VERSION)
        self.notify(f"Layout: {name}")

    def save_layout_as(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        if self._home_visible:
            self._leave_home()
        name, ok = QInputDialog.getText(self, "Save layout", "Name of this panel layout:")
        name = name.strip()
        if not ok or not name:
            return
        if name in self.BUILTIN_LAYOUTS:
            self.notify("That name belongs to a built-in layout; choose another.", "warning")
            return
        s = self._settings()
        s.setValue(f"layouts/named/{name}", self.saveState(_SETTINGS_VERSION))
        names = [n for n in self._layout_names() if n != name] + [name]
        s.setValue("layouts/names", names)
        self.notify(f"Layout '{name}' saved: View ▸ Layouts brings it back.", "success")

    def delete_layout(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        names = self._layout_names()
        if not names:
            return
        name, ok = QInputDialog.getItem(self, "Delete layout", "Layout to delete:", names, 0, False)
        if not ok:
            return
        s = self._settings()
        s.remove(f"layouts/named/{name}")
        s.setValue("layouts/names", [n for n in names if n != name])
        self.notify(f"Layout '{name}' deleted.")

    def _save_layout(self) -> None:
        if getattr(self, "_home_visible", False):           # save the workspace layout, not the Home view
            left, right = self._docks_before_home
            self.left_dock.setVisible(left)
            self.right_dock.setVisible(right)
        try:
            s = self._settings()
            s.setValue("window/geometry", self.saveGeometry())
            s.setValue("window/state", self.saveState(_SETTINGS_VERSION))
        except Exception as exc:  # noqa: BLE001
            log.debug("Could not save the window layout: %s", exc)

    def _restore_compute_device(self) -> None:
        try:
            saved = str(self._settings().value("compute/device", Device.AUTO.value))
            compute.set_preference(Device(saved))
        except (ValueError, TypeError):
            compute.set_preference(Device.AUTO)

    def _on_compute_changed(self) -> None:
        """Preference or GPU availability changed: sync the menu, the status bar and the saved setting."""
        pref = compute.preference()
        act = getattr(self, "_device_actions", {}).get(pref)
        if act is not None:
            act.setChecked(True)
        gpu_act = getattr(self, "_device_actions", {}).get(Device.GPU)
        if compute.probed():
            info = compute.gpu_info()
            if gpu_act is not None:
                gpu_act.setEnabled(info.available)
                gpu_act.setToolTip(info.summary())
            uses_gpu = compute.use_gpu()
            self.sb_device.setText(f"Labs: {'GPU' if uses_gpu else 'CPU'}")
            self.sb_device.setToolTip(f"Live Flow Lab / Supersonic Lab compute: {compute.describe()}")
        else:
            self.sb_device.setText("Labs: …")
        try:
            self._settings().setValue("compute/device", pref.value)
        except Exception as exc:  # noqa: BLE001
            log.debug("Could not save the compute device: %s", exc)

    @staticmethod
    def _open_folder(path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    # =====================================================================
    # Startup & modes
    # =====================================================================
    def _startup(self) -> None:
        log.info("%s %s ready. Generating the default NACA 2412 wing…", APP_NAME, APP_VERSION)
        self._on_preset(GeometryPreset.NACA_2412, "2412", 6.0, 1.0, 0.0)
        self.detect_openfoam()
        # Background warm-ups (kernel compilation, CUDA probe) only after the window has painted its first
        # frames: running them while the 3-D view's OpenGL context was being created crashed start-up.
        QTimer.singleShot(2500, self._start_warmups)
        from core import accel

        if not accel.HAVE_NUMBA:
            log.warning("numba is not installed: the CPU solvers run 10-20x slower. Run setup_windows.bat "
                        "(or: pip install numba) to enable the compiled kernels.")
        QTimer.singleShot(4000, self._maybe_auto_check_updates)    # after start-up work has settled
        v = self._settings().value("ui/show_home", True)
        if (v if isinstance(v, bool) else str(v).lower() not in ("false", "0")) and \
                not os.environ.get("AEROFLOW_NO_HOME"):
            self.show_home()
        tour_done = self._settings().value("ui/tour_done", False)
        if not (tour_done if isinstance(tour_done, bool) else str(tour_done).lower() in ("true", "1")) and                 not os.environ.get("AEROFLOW_NO_TOUR") and QApplication.platformName() not in ("offscreen", "minimal"):
            QTimer.singleShot(1200, self.start_tour)

    # -- guided tour ---------------------------------------------------------------------------------
    def start_tour(self) -> None:
        if self._closing or getattr(self, "_tour", None) is not None:
            return
        from ui.tour import Step, TourOverlay

        def rail(key: str):
            return lambda: self.rail.widgetForAction(self.rail.actions_by_key[key])

        steps = [
            Step("Welcome to AeroFlow Studio",
                 "A quick look around: where the workspaces are, how to find any command, and where results "
                 "appear. It takes about two minutes. <b>→</b> or Enter for the next step, Esc to skip."),
            Step("The Home screen",
                 "Every workspace, lab and tool, your recent projects and what's new. It opens at start-up "
                 "(you can turn that off in Preferences).", lambda: self.home, self.show_home),
            Step("The navigation rail",
                 "One click to Home, the <b>wind tunnel</b>, the <b>polar</b>, the <b>Live Flow Lab</b>, the "
                 "<b>Supersonic</b> and <b>Nozzle</b> labs and the engineering tools. Ctrl+1 … Ctrl+5 do the same.",
                 lambda: self.rail),
            Step("Find anything: Ctrl+K",
                 "Type part of any command, workspace or tool and press Enter: “polar”, “report”, “mission”, "
                 "“screenshot”…", lambda: self.btn_search),
            Step("Controls",
                 "In the wind tunnel: pick or import a geometry, set the speed, angle of attack and altitude, then "
                 "press <b>Run</b> (Ctrl+R). Changes re-solve live.", lambda: self.left_dock,
                 lambda: self._set_mode(AppMode.CFD)),
            Step("The 3-D flow",
                 "Streamlines and surface pressure. Drag to rotate, Shift-drag to pan, wheel to zoom. Colours: "
                 "warm is faster air or higher pressure.", lambda: self.cfd_view),
            Step("Results",
                 "Forces, coefficients, charts and the run history. Simulation ▸ <b>Pin result</b>, change the "
                 "design and <b>Compare</b> to see the difference.", lambda: self.right_dock),
            Step("The labs",
                 "Live simulations: shock waves above Mach 1, and rocket engines from ignition. They run on the "
                 "GPU when you have one (NVIDIA, AMD or Intel).", rail("supersonic")),
            Step("Engineering tools",
                 "Airfoil, wing and calculator here; the <b>Tools</b> menu adds the propeller, aircraft design, "
                 "mission planner and flight dynamics. Every tool has undo (Ctrl+Z).", rail("airfoil")),
            Step("Help is always here",
                 "The Guide explains each lab and the physics on screen (Shift+F1); F1 lists the shortcuts. Run "
                 "this tour again from Help ▸ Take the tour. Have fun!", rail("guide")),
        ]
        self._tour = TourOverlay(self, steps)

        def done(_completed: bool) -> None:
            self._tour = None
            self._settings().setValue("ui/tour_done", True)

        self._tour.finished.connect(done)

    def _start_warmups(self) -> None:
        if self._closing:
            return
        from core import accel

        accel.warmup_async()
        compute.warmup_async()                 # probe CUDA + pre-compile the Lab GPU kernels in the background

    def _set_mode(self, mode: AppMode) -> None:
        if self._closing or self._recording:
            return
        self._leave_lab_page()
        self._leave_home()
        previous = self.mode
        if previous != mode and self._remember_layouts():
            self._settings().setValue(f"layouts/workspace/{previous.name}", self.saveState(_SETTINGS_VERSION))
        self.mode = mode
        self.rail.set_current({AppMode.CFD: "cfd", AppMode.POLAR: "polar", AppMode.LIVE: "live"}[mode])
        self.mode_switch.set_index(MODES.index(mode))
        self.stack.setCurrentIndex(MODES.index(mode))
        if previous != mode and self._remember_layouts():
            saved = self._settings().value(f"layouts/workspace/{mode.name}")
            if isinstance(saved, QByteArray) and not saved.isEmpty():
                self.restoreState(saved, _SETTINGS_VERSION)
        live = mode == AppMode.LIVE
        self.left_stack.setCurrentIndex(1 if live else 0)
        self._update_chart_visibility()
        self.cfd_view.set_animation_paused(mode != AppMode.CFD)
        if live:
            if previous != AppMode.LIVE and not self._lab_user_paused:
                self.lab_view.start()
            self.lab_panel.sync_run_button()
            self._status("Live Flow Lab: change the angle, Reynolds number or body while the air flows.")
        else:
            if previous == AppMode.LIVE:
                self._lab_user_paused = not self.lab_view.running
            self.lab_view.stop()
        if mode == AppMode.POLAR:
            self.cfd_panel.focus_polar()
            if self.polar is None and self.geometry_mgr.has_model and not self._sweep_running():
                self._status("Tip: press 'Run polar sweep' to compute the polar.")
        self.sb_fps.setText("— FPS")

    # -- Home, navigation, command palette, preferences ----------------------------------------------
    def show_home(self) -> None:
        """The start screen: the side panels step aside while it is shown."""
        if self._closing or self._recording:
            return
        self._leave_lab_page()
        if not self._home_visible:
            self._docks_before_home = (self.left_dock.isVisible(), self.right_dock.isVisible())
        self._home_visible = True
        self.home.set_recent(self._recent_files())
        self.left_dock.hide()
        self.right_dock.hide()
        self.stack.setCurrentWidget(self.home)
        self.rail.set_current("home")
        if self.mode == AppMode.LIVE:
            self._lab_user_paused = not self.lab_view.running
            self.lab_view.stop()
        self.cfd_view.set_animation_paused(True)
        self._status("Home: pick a workspace, a lab or a tool.")

    def _leave_home(self) -> None:
        if not self._home_visible:
            return
        self._home_visible = False
        left, right = self._docks_before_home
        self.left_dock.setVisible(left)
        self.right_dock.setVisible(right)

    def _on_nav(self, key: str) -> None:
        """A navigation rail, Home-screen or palette target."""
        modes = {"cfd": AppMode.CFD, "polar": AppMode.POLAR, "live": AppMode.LIVE}
        if key == "home":
            self.show_home()
        elif key in modes:
            if self._home_visible and modes[key] == self.mode:
                self._leave_home()
                self.stack.setCurrentIndex(MODES.index(self.mode))
                self.rail.set_current(key)
                self.cfd_view.set_animation_paused(self.mode != AppMode.CFD)
                if self.mode == AppMode.LIVE and not self._lab_user_paused:
                    self.lab_view.start()
            else:
                self._set_mode(modes[key])
        else:
            actions = {"supersonic": self.open_supersonic, "nozzle": self.open_nozzle,
                       "airfoil": self.open_airfoil_tool, "wing": self.open_wing_tool, "calc": self.open_aero_calc,
                       "aircraft": self.open_aircraft_tool, "mission": self.open_mission_tool,
                       "propeller": self.open_propeller_tool, "flight": self.open_flight_dynamics,
                       "settings": self.open_preferences, "palette": self.open_command_palette,
                       "import": self.import_dialog, "open": self.open_project_dialog,
                       "shortcuts": lambda: self.show_help(tab="Shortcuts"),
                       "guide": lambda: __import__("ui.guide", fromlist=["show_guide"]).show_guide(self)}
            fn = actions.get(key)
            if fn is not None:
                fn()

    def _open_recent_path(self, path: str) -> None:
        if path.lower().endswith(".aeroflow"):
            self.open_project(path)
        else:
            self._set_mode(AppMode.CFD)
            self.load_file(path)

    def open_command_palette(self) -> None:
        from ui.shell import Command, CommandPalette, commands_from_actions

        menu_of: dict[int, str] = {}
        for m in self.menu_bar.findChildren(QMenu):
            title = m.title().replace("&", "")
            for act in m.actions():
                menu_of.setdefault(id(act), title)
        cmds = [Command(t, "Go to", (lambda k=k: self._on_nav(k)), sc, kw) for t, k, sc, kw in (
            ("Home", "home", "Alt+Home", "start welcome recent"),
            ("Wind tunnel", "cfd", "Ctrl+1", "cfd 3d streamlines"),
            ("Polar analysis", "polar", "Ctrl+2", "sweep lift drag"),
            ("Live Flow Lab", "live", "Ctrl+3", "lbm vortex"),
            ("Supersonic Lab", "supersonic", "Ctrl+4", "shock mach"),
            ("Rocket Nozzle Lab", "nozzle", "Ctrl+5", "engine thrust aerospike motor"),
            ("Preferences", "settings", "Ctrl+,", "settings theme accent dark light size"))]
        cmds += commands_from_actions([a for a in self.actions() if a.text()],
                                      lambda a: menu_of.get(id(a), "Command"))
        self._palette = CommandPalette(cmds, self)
        self._palette.popup()

    def open_preferences(self) -> None:
        from ui.appearance import restart_application
        from ui.preferences import PreferencesDialog

        dlg = PreferencesDialog(self)
        if dlg.exec() and dlg.restart_requested:
            restart_application(self)

    def _update_chart_visibility(self) -> None:
        """Right-dock charts that make sense for the current mode (live forces only in the Flow Lab)."""
        live = self.mode == AppMode.LIVE
        self.live_chart.setVisible(live)
        self.cp_chart.setVisible(not live)
        self.span_chart.setVisible(not live)
        self.polar_mini.setVisible(not live and self.mode != AppMode.POLAR)
        self.residual_chart.setVisible(not live and (self.engine == SolverEngine.OPENFOAM or bool(
            self.result is not None and self.result.residuals)))

    # =====================================================================
    # Geometry
    # =====================================================================
    def _on_preset(self, preset: GeometryPreset, code: str, span: float, chord: float, tail: float) -> None:
        try:
            preset = GeometryPreset(preset)
            if preset is GeometryPreset.CUSTOM_NACA:
                model = build_preset(preset, code, span, chord)
            elif preset is GeometryPreset.SPHERE:
                model = build_preset(preset, tail_ratio=tail)
            else:
                model = build_preset(preset)
        except (GeometryError, ValueError) as exc:
            self._error("Could not build the geometry", str(exc))
            return
        log.info("Generated preset: %s (%d triangles)", model.name, model.triangle_count)
        self.geometry_mgr.set_model(model, keep_undo=True)
        self._model_changed(reset_camera=True)

    def import_dialog(self) -> None:
        """Open a file dialog and load a mesh."""
        path, _ = QFileDialog.getOpenFileName(self, "Import geometry", str(Path.home()), MESH_FILE_FILTER)
        if path:
            self.load_file(path)

    def load_file(self, path: str) -> None:
        """Load a mesh file in the background."""
        if Path(path).suffix.lower() not in SUPPORTED_MESH_EXTENSIONS:
            self._error("Unsupported file", f"{Path(path).name} is not one of: {', '.join(SUPPORTED_MESH_EXTENSIONS)}")
            return
        log.info("Importing %s …", path)
        if self.mode != AppMode.CFD:
            self._set_mode(AppMode.CFD)
        self.tasks.start(LoadGeometryWorker(path), on_result=self._on_loaded,
                         on_error=lambda m, tb: self._error("Import failed", m), on_progress=self._progress,
                         on_finished=self._progress_done)

    def open_case_dialog(self) -> None:
        """Pick an OpenFOAM case folder and show its results."""
        path = QFileDialog.getExistingDirectory(self, "Open OpenFOAM results (the case folder)", str(Path.home()))
        if not path:
            return
        if self.mode != AppMode.CFD:
            self._set_mode(AppMode.CFD)
        log.info("Opening the OpenFOAM results in %s …", path)
        self.tasks.start(OpenCaseWorker(path), on_result=self._on_case_opened,
                         on_error=lambda m, tb: self._error("Could not open the results", m),
                         on_progress=self._progress, on_finished=self._progress_done)

    def _on_case_opened(self, out: tuple) -> None:
        model, result = out
        self.geometry_mgr.set_model(model, keep_undo=True)
        self._model_changed(reset_camera=True, auto_solve=False)
        self._on_result(result, model)
        log.success("Opened %s: %d cells, %.1f m/s", model.name, result.extra.get("cells", 0),
                    result.kpis.velocity_ms)

    def _on_loaded(self, res: LoadResult) -> None:
        model = res.model
        if model.source is not None:
            self._add_recent(model.source)
        log.success("Loaded %s with %s: %d triangles", model.name, res.loader, model.triangle_count)
        for s in res.suggestions:
            log.warning(s)
        if model.triangle_count > MAX_TRIANGLES_WARN:
            log.warning("Large mesh (%d triangles): the Instant engine samples it, but the viewport may be slower.",
                        model.triangle_count)
        self.geometry_mgr.set_model(model, keep_undo=True)
        sugg = suggest_scale(model)
        if sugg is not None:
            ans = QMessageBox.question(self, "Convert units?", f"{sugg.reason}\n\nConvert millimetres to metres now?",
                                       QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if ans == QMessageBox.StandardButton.Yes:
                self.geometry_mgr.apply(convert_mm_to_m)
                log.info("Converted mm → m.")
        model = self.geometry_mgr.require()
        degenerate = model.info.span_m < 1e-9 or model.info.chord_m < 1e-9
        self._model_changed(reset_camera=True, auto_solve=not degenerate)
        if degenerate:
            self._error("Degenerate geometry", "The model is flat in at least one direction and cannot be analysed.")
        elif not model.is_watertight:
            self._status("Mesh is not watertight — 'Repair mesh' is recommended before OpenFOAM.")

    def _geometry_op(self, op: str, arg: Any) -> None:
        if not self.geometry_mgr.has_model:
            self._status("Load or generate a geometry first.")
            return
        try:
            if op == "undo":
                if not self.geometry_mgr.can_undo:
                    self._status("Nothing to undo.")
                    return
                self.geometry_mgr.undo()
            elif op == "repair":
                if self.tasks.is_running(RepairWorker):
                    self._status("A repair is already running.")
                    return
                self.tasks.start(RepairWorker(self.geometry_mgr.require()), on_result=self._on_repaired,
                                 on_error=lambda m, tb: self._error("Repair failed", m), on_progress=self._progress,
                                 on_finished=self._progress_done)
                return
            elif op == "align_nose":
                self.geometry_mgr.apply(align_nose, str(arg))
            elif op == "rotate":
                axis, turns = arg
                self.geometry_mgr.apply(rotate_90, axis, turns)
            elif op == "flap":
                kind, delta, hinge, s_from, s_to = arg
                if s_to <= s_from:
                    self._status("The outboard end of the control surface must be beyond the inboard end.")
                    return
                if kind == "ailerons":
                    model = deflect_flap(self.geometry_mgr.require(), delta, hinge, s_from, s_to, "right")
                    self.geometry_mgr.apply(lambda _m: deflect_flap(model, -delta, hinge, s_from, s_to, "left"))
                else:
                    self.geometry_mgr.apply(deflect_flap, delta, hinge, s_from, s_to, "both")
            elif op == "center":
                self.geometry_mgr.apply(center_model)
            elif op == "auto_orient":
                self.geometry_mgr.apply(auto_orient)
            elif op == "mm_to_m":
                self.geometry_mgr.apply(convert_mm_to_m)
            elif op == "scale_span":
                self.geometry_mgr.apply(scale_to_span, float(arg))
            elif op == "scale_length":
                self.geometry_mgr.apply(scale_to_length, float(arg))
            else:
                log.warning("Unknown geometry operation: %s", op)
                return
        except (GeometryError, ValueError) as exc:
            self._error("Geometry operation failed", str(exc))
            return
        log.info("Geometry: %s", op.replace("_", " "))
        self._model_changed(reset_camera=op not in ("undo",))

    def _on_repaired(self, out: tuple[GeometryModel, Any]) -> None:
        model, report = out
        self.geometry_mgr.set_model(model, keep_undo=True)
        for m in getattr(report, "messages", []):
            log.info("Repair: %s", m)
        (log.success if report.watertight_after else log.warning)(
            "Repair finished — watertight: %s", "yes" if report.watertight_after else "no")
        self._model_changed(reset_camera=False)

    def _on_reference_mode(self, mode: ReferenceAreaMode) -> None:
        if self.geometry_mgr.has_model:
            self.geometry_mgr.set_reference_mode(mode)
            self._model_changed(reset_camera=False)

    def _model_changed(self, reset_camera: bool, auto_solve: bool = True) -> None:
        model = self.geometry_mgr.model
        self.result = None
        self.cfd_view.set_geometry(model, reset_camera=reset_camera)
        self.cp_chart.set_data(None)
        self.span_chart.set_data(None)
        self.residual_chart.reset("Run a solve to see the convergence history.")
        self._update_chart_visibility()
        self.lab_view.set_model(model)
        if self._supersonic is not None:
            self._supersonic.set_model(model)
        if self.polar is not None and self._polar_model is not model:
            self.polar = None
            self.polar_big.set_polar(None)
            self.polar_mini.set_polar(None)
            self.polar_headline.setText("Geometry changed — run the polar sweep again.")
            self.cfd_panel.set_polar_summary("No polar yet.")
        self._update_geometry_info(model)
        if model is not None:
            self.cfd_panel.set_reference_mode(model.reference_mode)
            self.setWindowTitle(f"{model.name} — {APP_NAME}")
            if auto_solve and self.engine == SolverEngine.INSTANT and not self.cfd_panel.internal_mode:
                self.run_simulation()
        if not getattr(self, "_keep_ends", False):          # a new part: its inlet and outlet are not known yet
            self._ends = {"inlet": None, "outlet": None}
            self.cfd_view.clear_internal()
            self._show_ends()
            self.cfd_panel.set_rotor(None)                  # no impeller zone unless the part brings one
            self.cfd_panel.internal_note.setText("Your own part: pick its inlet and outlet faces (or Auto), and add "
                                                 "an impeller zone if it has a rotor.")
            self.cfd_panel.internal_result.setText("")

    def _update_geometry_info(self, model: Optional[GeometryModel]) -> None:
        self.geo_table.setRowCount(0)
        if model is None:
            self.geo_badge.setText("No geometry")
            self.sb_mesh.setText("No geometry")
            return
        info = model.info
        rows = info.rows()
        self.geo_table.setRowCount(len(rows))
        for r, (k, v) in enumerate(rows):
            self.geo_table.setItem(r, 0, QTableWidgetItem(k))
            self.geo_table.setItem(r, 1, QTableWidgetItem(v))
        ok = model.is_watertight
        self.geo_badge.setText("Watertight" if ok else "Not watertight")
        set_property(self.geo_badge, "level", "success" if ok else "warning")
        self.geo_history.setText("History: " + " → ".join(model.history[-6:]) if model.history else "")
        self.sb_mesh.setText(f"{model.name} · {model.triangle_count:,} tris")

    # =====================================================================
    # Solving
    # =====================================================================
    def _solve_running(self) -> bool:
        return self._solve_worker is not None

    def _sweep_running(self) -> bool:
        return self._sweep_worker is not None

    def _on_conditions_live(self, cond: FlowConditions) -> None:
        if self.polar is not None:
            self.polar_mini.set_current(cond.alpha_deg, self.polar.cl_at(cond.alpha_deg), self.polar.cd_at(cond.alpha_deg))
        self._preview_timer.start()           # coalesce slider ticks into one preview per ~30 ms

    def _run_preview(self) -> None:
        """Live feedback while a flow slider is dragged: KPIs and surface Cp from the cached geometry
        preparation (~5-20 ms on the GUI thread). The volume field updates when the slider is released."""
        model = self.geometry_mgr.model
        if (model is None or self.result is None or self.mode != AppMode.CFD
                or self.engine != SolverEngine.INSTANT or self._closing):
            return
        prep = self.solver.cached_preparation(model, self.cfd_panel.quality_value())
        if prep is None:
            return
        try:
            kpis, cp = self.solver.surface_preview(prep, self.cfd_panel.conditions())
        except Exception as exc:  # noqa: BLE001 - a preview must never interrupt dragging
            log.debug("Preview skipped: %s", exc)
            return
        self.cfd_view.preview(kpis, cp)

    def _on_conditions_committed(self, _cond: FlowConditions) -> None:
        if self.cfd_panel.live_update() and self.geometry_mgr.has_model and self.engine == SolverEngine.INSTANT:
            self.run_simulation(live=True)

    def run_simulation(self, live: bool = False) -> None:
        """Solve the current geometry with the selected engine.

        ``live`` marks a re-solve triggered by a slider: errors from it are reported in the status bar
        and the log instead of a modal dialog, and it never starts OpenFOAM.
        """
        model = self.geometry_mgr.model
        if model is None:
            self._status("Load or generate a geometry first.")
            return
        if self._solve_running():
            if self.engine == SolverEngine.INSTANT:
                self._resolve_pending = True           # re-solve with the newest inputs when this one ends
            else:
                self._status("OpenFOAM is running — abort it (Esc) before starting another run.")
            return
        if self._sweep_running():
            self._status("A polar sweep is running — please wait or abort it.")
            return
        cond = self.cfd_panel.conditions()
        quality = self.cfd_panel.quality_value()
        if self.cfd_panel.internal_mode:                    # flow through the part: OpenFOAM, started explicitly
            if not live:
                self._run_internal(model, cond, quality)
            return
        if self.engine == SolverEngine.OPENFOAM:
            if live:
                return
            self._run_openfoam(model, cond, quality)
            return
        self._resolve_pending = False
        worker = InstantSolveWorker(self.solver, model, cond, quality)
        self._solve_worker = worker
        self.cfd_panel.set_busy(True)
        self.tasks.start(worker, on_result=lambda r, m=model: self._on_result(r, m),
                         on_error=lambda m, tb: self._error("Solve failed", m, modal=not live),
                         on_progress=self._progress, on_cancelled=lambda: log.warning("Solve cancelled."),
                         on_finished=self._on_solve_finished)

    def _run_openfoam(self, model: GeometryModel, cond: FlowConditions, quality: GridQuality) -> None:
        if not self.of_env.available:
            self._show_setup_dialog()
            return
        if not model.is_watertight:
            ans = QMessageBox.question(
                self, "Geometry not watertight",
                "snappyHexMesh needs a closed surface. Repair the mesh first?\n\n"
                "Yes = repair now · No = try anyway",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel)
            if ans == QMessageBox.StandardButton.Yes:
                self._geometry_op("repair", None)
                return
            if ans == QMessageBox.StandardButton.Cancel:
                return
        settings = CaseSettings(cond, quality, iterations=self.cfd_panel.openfoam_iterations(),
                                n_procs=self.cfd_panel.openfoam_procs(),
                                boundary_layers=self.cfd_panel.openfoam_layers(),
                                compressible=self.cfd_panel.openfoam_compressible(),
                                mrf_rpm=self.cfd_panel.openfoam_rpm(), esi=self.of_env.is_esi,
                                turbulence=self.cfd_panel.openfoam_turbulence(),
                                surface_refinement=self.cfd_panel.openfoam_refinement()[0],
                                wake_refinement=self.cfd_panel.openfoam_refinement()[1])
        transient, ctimes, frames = self.cfd_panel.openfoam_transient()
        if transient:
            if settings.compressible:
                self._status("Transient runs are incompressible only - running a steady compressible solve.")
            else:
                settings = replace(settings, transient=True, convective_times=ctimes, frames=frames)
        worker = OpenFOAMWorker(self.of_env, model, settings)
        worker.signals.residuals.connect(self._on_residuals)
        worker.signals.coefficients.connect(self._on_live_coefficients)
        worker.signals.message.connect(self._on_worker_message)
        self._solve_worker = worker
        self.residual_chart.reset()
        self._update_chart_visibility()
        self.tabs.setCurrentIndex(0)
        self.cfd_panel.set_busy(True)
        log.info("Starting OpenFOAM (%s, %s, %d iterations)…", self.of_env.mode.value, quality.value,
                 settings.iterations)
        self.tasks.start(worker, on_result=lambda r, m=model: self._on_result(r, m),
                         on_error=lambda m, tb: self._error("OpenFOAM failed", m),
                         on_progress=self._progress, on_cancelled=lambda: log.warning("OpenFOAM run aborted."),
                         on_finished=self._on_solve_finished)

    def _on_worker_message(self, text: str) -> None:
        log.info(text)

    def _on_residuals(self, iteration: int, values: dict[str, float]) -> None:
        self.residual_chart.add_residuals(iteration, values)

    def _on_live_coefficients(self, iteration: int, coeffs: dict[str, float]) -> None:
        self.residual_chart.add_coefficients(iteration, coeffs)
        self._status(f"Iteration {iteration}: CL {coeffs.get('Cl', math.nan):+.4f} · CD {coeffs.get('Cd', math.nan):.5f}")

    def _on_solve_finished(self) -> None:
        self._solve_worker = None
        self.cfd_panel.set_busy(self._sweep_running())
        self._progress_done()
        # Only the Instant engine queues re-solves; never let a queued live update start OpenFOAM.
        if self._resolve_pending and not self._closing and self.engine == SolverEngine.INSTANT:
            self._resolve_pending = False
            QTimer.singleShot(0, lambda: self.run_simulation(live=True))
        else:
            self._resolve_pending = False

    def _on_result(self, result: SolverResult, model: GeometryModel) -> None:
        if model is not self.geometry_mgr.model:
            log.debug("Discarding a result for a previous geometry.")
            return
        self.result = result
        k = result.kpis
        self.cfd_view.set_result(result)
        prop = result.extra.get("propeller") if result.extra else None
        if prop:
            QTimer.singleShot(300, lambda p=prop: self._show_propeller(p))
        if result.extra and result.extra.get("transient"):
            QTimer.singleShot(300, self.play_transient)       # step through the saved frames
        self.cp_chart.set_data(result.chord_cp)
        self.span_chart.set_data(result.extra)
        self.runs.add_result(result, model.name)
        self.residual_chart.set_history(result.residuals)
        # The convergence chart only means something for an iterative (OpenFOAM) result.
        self._update_chart_visibility()
        if self.polar is not None:
            self.polar_mini.set_current(k.alpha_deg, k.cl, k.cd)
        for w in result.warnings:
            log.warning(w)
        c = result.conditions
        from core import calibration

        if result.engine == "OpenFOAM" and not (result.extra and (result.extra.get("transient")
                                                                   or result.extra.get("external"))):
            calibration.record_async(model, c, k.cl, k.cd)       # Instant vs OpenFOAM pairs, for the band
        cal_note = ""
        if result.engine == "Instant Aero Engine":
            b = calibration.band(geometry=model.name)
            if b is not None:
                cal_note = f" (±{b.cl_error:.3f} CL, ±{b.cd_error_rel * 100:.0f} % CD vs OpenFOAM on {b.n} of your runs)"
        yp = result.surface.extra.get("yPlus") if result.surface is not None else None
        if yp is not None and len(yp):
            import numpy as np

            from core.openfoam_internal import first_cell_height

            mean_yp = float(np.mean(yp))
            if not 30.0 <= mean_yp <= 300.0:
                atm = c.atmosphere
                h = first_cell_height(c.velocity_ms, max(model.info.chord_m, 1e-6), atm.dynamic_viscosity / atm.density)
                self.notify(f"Wall mesh: mean y+ {mean_yp:.0f}, the wall functions want 30-300 — a first cell about "
                            f"{h * 1e3:.3g} mm high gives y+ ≈ 50 (change the mesh level or the layers).", "warning")
        if c.fluid != "Air" and result.surface is not None and len(result.surface.cp):
            import numpy as np

            from core.fluids import cavitation_number

            sigma = cavitation_number(c.fluid, c.velocity_ms, c.altitude_m, c.temperature_offset_k)
            cp_min = float(np.min(result.surface.cp))
            if cp_min < -sigma:
                share = float(np.mean(result.surface.cp < -sigma)) * 100.0
                self.notify(f"Cavitation: Cp falls to {cp_min:.2f}, below −σ = {-sigma:.2f} on {share:.1f} % of the "
                            f"surface — {c.fluid} boils there at this speed.", "warning")
        log.success("%s: CL %+.4f · CD %.5f · CM %+.4f · L/D %.1f · Re %.2e (%.2f s)", result.engine, k.cl, k.cd,
                    k.cm, k.l_over_d, k.reynolds, result.elapsed_s)
        self._status(f"Solved at α {k.alpha_deg:+.1f}° in {result.elapsed_s:.2f} s — CL {k.cl:+.3f} · "
                     f"CD {k.cd:.4f} · L/D {k.l_over_d:.1f}{cal_note}")
        if k.stalled:
            log.warning("The wing is stalled at α = %.1f° (stall ≈ %.1f°).", k.alpha_deg, k.stall_alpha_deg)

    def run_sweep(self, start: float, stop: float, step: float) -> None:
        """Run a polar sweep with the Instant engine."""
        model = self.geometry_mgr.model
        if model is None:
            self._status("Load or generate a geometry first.")
            return
        if self._sweep_running() or (self._solve_running() and self.engine == SolverEngine.OPENFOAM):
            self._status("Another simulation is running.")
            return
        angles, check = validate_sweep(start, stop, step)
        if not angles or not check.ok:
            self._error("Invalid polar sweep", check.summary() or "The sweep contains no angles of attack.")
            return
        if self.engine == SolverEngine.OPENFOAM:
            if not self.of_env.available:
                self._show_setup_dialog()
                return
            ans = QMessageBox.question(
                self, "OpenFOAM polar sweep",
                f"Run {len(angles)} OpenFOAM cases ({start:g}° to {stop:g}°)?\n\nThe mesh is built once and reused, "
                "so each angle costs one solver run (typically 1-5 minutes each on a Coarse / Medium grid). "
                "Progress and the coefficients of each angle appear in the status bar and the Log tab.")
            if ans != QMessageBox.StandardButton.Yes:
                return
            settings = CaseSettings(self.cfd_panel.conditions(), self.cfd_panel.quality_value(),
                                    iterations=self.cfd_panel.openfoam_iterations(),
                                    n_procs=self.cfd_panel.openfoam_procs(),
                                    boundary_layers=self.cfd_panel.openfoam_layers(),
                                    compressible=self.cfd_panel.openfoam_compressible(),
                                    mrf_rpm=self.cfd_panel.openfoam_rpm(), esi=self.of_env.is_esi,
                                    turbulence=self.cfd_panel.openfoam_turbulence(),
                                    surface_refinement=self.cfd_panel.openfoam_refinement()[0],
                                    wake_refinement=self.cfd_panel.openfoam_refinement()[1])
            worker = OpenFOAMPolarWorker(self.of_env, model, settings, angles)
            worker.signals.message.connect(self._on_worker_message)
        else:
            req = SweepRequest(self.cfd_panel.conditions(), start, stop, step, self.cfd_panel.quality_value())
            worker = PolarSweepWorker(self.solver, model, req)
        self._sweep_worker = worker
        self.cfd_panel.set_busy(True, sweeping=True)
        log.info("Polar sweep %.1f° → %.1f° (step %.2f°, %d points)…", start, stop, step, len(angles))

        def done() -> None:
            self._sweep_worker = None
            self.cfd_panel.set_busy(self._solve_running())
            self._progress_done()

        self.tasks.start(worker, on_result=lambda p: self._on_polar(p, model),
                         on_error=lambda m, tb: self._error("Polar sweep failed", m), on_progress=self._progress,
                         on_cancelled=lambda: self._status("Polar sweep cancelled."), on_finished=done)

    def _apply_run_conditions(self, cond: FlowConditions) -> None:
        """Restore a logged run's flow conditions (and re-solve)."""
        if self.mode != AppMode.CFD:
            self._set_mode(AppMode.CFD)
        self.cfd_panel.set_conditions(cond, commit=False)
        self.run_simulation()
        self.notify(f"Restored α {cond.alpha_deg:+.1f}°, V {cond.velocity_ms:.1f} m/s — solving…")

    def open_supersonic(self) -> None:
        """Show the Supersonic Lab window (created on first use, then kept with its state)."""
        if self._supersonic is None:
            from ui.supersonic_window import SupersonicWindow

            self._supersonic = SupersonicWindow(self)
            self._supersonic.set_model(self.geometry_mgr.model)
            if "supersonic" in self._pending_labs:
                self._apply_lab_state("supersonic", self._supersonic, self._pending_labs.pop("supersonic"))
        win = self._supersonic
        self._present_lab("supersonic", win)
        if not win.view.running:
            win.toggle_run()

    def open_appearance(self) -> None:
        self.open_preferences()

    def open_nozzle(self) -> None:
        """Show the Rocket Nozzle Lab window (created on first use, then kept with its state)."""
        if self._nozzle is None:
            from ui.nozzle_window import NozzleWindow

            self._nozzle = NozzleWindow(self)
            if "nozzle" in self._pending_labs:
                self._apply_lab_state("nozzle", self._nozzle, self._pending_labs.pop("nozzle"))
        win = self._nozzle
        self._present_lab("nozzle", win)

    # -- labs: their own windows, or pages of the main window -----------------------------------------
    # -- windows and screens ----------------------------------------------------------------------------
    def _lab_window(self, key: str) -> Any:
        return self._supersonic if key == "supersonic" else self._nozzle

    def pop_out_lab(self) -> Any:
        """Move the lab shown as a page into its own window (remembered on which screen)."""
        key = self._lab_page
        if key is None:
            self.notify("Open the Supersonic or Nozzle Lab first (Ctrl+4 / Ctrl+5).", "warning")
            return None
        win = self._lab_window(key)
        self._leave_lab_page()
        self.stack.removeWidget(win)
        win.setParent(self, Qt.WindowType.Window)
        win._aeroflow_windowed = True
        from ui.window_memory import remember, restore_geometry

        if not restore_geometry(win, f"lab/{key}"):
            win.resize(1400, 880)
        remember(win, f"lab/{key}", restore=False)
        self._set_mode(self.mode)
        win.show()
        win.raise_()
        win.activateWindow()
        return win

    def dock_lab(self) -> None:
        """Put a lab that has its own window back into the main window."""
        from PySide6.QtWidgets import QApplication

        windowed = [k for k in ("supersonic", "nozzle")
                    if self._lab_window(k) is not None and getattr(self._lab_window(k), "_aeroflow_windowed", False)]
        if not windowed:
            self.notify("No lab has its own window at the moment.", "info")
            return
        active = QApplication.activeWindow()
        key = next((k for k in windowed if self._lab_window(k) is active), windowed[0])
        win = self._lab_window(key)
        win.hide()
        win._aeroflow_windowed = False
        win.setWindowFlags(Qt.WindowType.Widget)
        self.stack.addWidget(win)
        self._present_lab(key, win)
        self.raise_()
        self.activateWindow()

    def move_to_next_screen(self) -> None:
        from PySide6.QtWidgets import QApplication

        from ui.window_memory import next_screen

        target = QApplication.activeWindow() or self
        if target is self and self._lab_page is not None and len(QApplication.screens()) > 1:
            target = self.pop_out_lab() or self
        name = next_screen(target)
        if name is None:
            self.notify("Only one screen is connected.", "info")
        else:
            self.notify(f"Moved to {name}. It opens there again next time.")

    def _cycle_regions(self, backwards: bool) -> None:
        from ui.accessibility import cycle_regions

        cycle_regions([getattr(self, "rail", None), self.left_dock, self.stack.currentWidget(), self.right_dock],
                      backwards)

    def _forget_windows(self) -> None:
        from ui.window_memory import forget_all

        forget_all()
        self.notify("Window positions forgotten.")

    def _labs_embedded(self) -> bool:
        v = self._settings().value("ui/labs_embedded", True)
        return v if isinstance(v, bool) else str(v).lower() not in ("false", "0")

    def _present_lab(self, key: str, win: Any) -> None:
        if self.stack.indexOf(win) < 0 and not win.isWindow():
            win.setWindowFlags(Qt.WindowType.Window)       # an embedded lab that was taken out of the stack
        if self.stack.indexOf(win) < 0 and not getattr(win, "_aeroflow_windowed", False) and self._labs_embedded():
            win.setWindowFlags(Qt.WindowType.Widget)
            self.stack.addWidget(win)
        if self.stack.indexOf(win) < 0:
            from ui.window_memory import remember

            win._aeroflow_windowed = True
            remember(win, f"lab/{key}")
            win.show()
            win.raise_()
            win.activateWindow()
            return
        if self._lab_page != key:
            self._leave_lab_page()
            self._leave_home()
            self._docks_before_lab = (self.left_dock.isVisible(), self.right_dock.isVisible())
            self.left_dock.hide()
            self.right_dock.hide()
            if self.mode == AppMode.LIVE:
                self._lab_user_paused = not self.lab_view.running
                self.lab_view.stop()
            self.cfd_view.set_animation_paused(True)
            self._lab_page = key
        self.stack.setCurrentWidget(win)
        win.show()
        self.rail.set_current(key)
        self._status({"supersonic": "Supersonic Lab", "nozzle": "Rocket Nozzle Lab"}[key]
                     + " - the wind tunnel and the other workspaces are one click away on the rail.")

    def _leave_lab_page(self) -> None:
        """Pause the lab page being left and bring the side panels back."""
        key = self._lab_page
        if key is None:
            return
        self._lab_page = None
        win = self._supersonic if key == "supersonic" else self._nozzle
        if win is not None:
            try:
                win.pause()
            except Exception:  # noqa: BLE001
                log.debug("Lab pause failed", exc_info=True)
        left, right = self._docks_before_lab
        self.left_dock.setVisible(left)
        self.right_dock.setVisible(right)

    def _export_runs(self) -> None:
        if not self.runs.records:
            self.notify("No runs yet — solve something first.", "warning")
            return
        try:
            out = self.runs.export_dialog()
        except OSError as exc:
            self._error("Export failed", str(exc))
            return
        if out is not None:
            self.notify(f"Run history saved: {out.name}", "success")

    def _pin_polar(self) -> None:
        if self.polar is None:
            self.notify("Run a polar sweep first, then pin it.", "warning")
            return
        label = f"{self.polar.geometry_name} · Re {self.polar.reynolds:.1e}"
        if len(self._pinned) >= len(PolarCharts.REF_COLORS):
            self._pinned.pop(0)
        self._pinned.append((label, self.polar))
        self.polar_big.set_references(self._pinned)
        self.notify(f"Pinned: {label}. Change the shape or conditions and sweep again to compare.", "success")

    def _clear_pins(self) -> None:
        self._pinned.clear()
        self.polar_big.set_references([])

    def pin_reference(self, label: str, polar: PolarData) -> None:
        """Show any polar as a dashed reference on the Polar page (used by the corrections tool)."""
        if len(self._pinned) >= len(PolarCharts.REF_COLORS):
            self._pinned.pop(0)
        self._pinned.append((label, polar))
        self.polar_big.set_references(self._pinned)
        self.notify(f"On the Polar page: {label}", "success")

    # -- experimental data ---------------------------------------------------------------------------
    def import_experimental(self, path: str = "") -> None:
        from core import expdata

        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Import experimental data", str(get_paths().root),
                                                  "Polar data (*.csv *.tsv *.txt *.dat *.pol);;All files (*)")
        if not path:
            return
        try:
            ds = expdata.load(path)
        except (OSError, expdata.DataError, ValueError) as exc:
            self._error("Experimental data", f"Could not read {Path(path).name}: {exc}")
            return
        self._experimental = [d for d in self._experimental if d.name != ds.name][-3:] + [ds]
        self._show_experimental()
        self.notify(f"Imported {ds.summary()}", "success")
        if self.mode != AppMode.POLAR:
            self._set_mode(AppMode.POLAR)

    def clear_experimental(self) -> None:
        self._experimental = []
        self._show_experimental()

    def _show_experimental(self) -> None:
        self.polar_big.set_experimental(self._experimental)
        self._update_data_comparison()

    def _update_data_comparison(self) -> None:
        from core import expdata

        base = self.polar_headline.text().split("\nMeasured")[0]
        if not self._experimental or self.polar is None:
            self.polar_headline.setText(base)
            return
        parts = []
        for ds in self._experimental:
            rms = expdata.compare(ds, self.polar.alpha_deg, {"cl": self.polar.cl, "cd": self.polar.cd,
                                                              "cm": self.polar.cm})
            if rms:
                parts.append(f"{ds.name}: " + ", ".join(f"RMS Δ{k.upper()} {v:.4f}" for k, v in rms.items()))
        self.polar_headline.setText(base + ("\nMeasured vs computed - " + " · ".join(parts) if parts else ""))

    def open_corrections(self) -> None:
        from ui.corrections_dialog import CorrectionsDialog

        dlg = self._show_tool("corrections", CorrectionsDialog, lambda: self.polar, lambda: self._experimental,
                              self.pin_reference)
        dlg._fill_sources()

    def _on_polar(self, polar: PolarData, model: GeometryModel) -> None:
        if model is not self.geometry_mgr.model:
            return
        self.polar = polar
        self._polar_model = model
        self.polar_big.set_polar(polar)
        self.polar_mini.set_polar(polar)
        za = polar.alpha_zero_lift_deg
        summary = (f"CL,max {polar.cl_max:.3f} @ {polar.alpha_stall_deg:.1f}° · L/D max {polar.ld_max:.1f} @ "
                   f"{polar.alpha_best_ld_deg:.1f}° · α0 {'n/a' if math.isnan(za) else f'{za:.2f}°'} · "
                   f"Re {polar.reynolds:.2e}")
        stab = polar.stability()
        self.polar_headline.setText(summary + ("" if stab is None else "\n" + stab.summary()))
        self._update_data_comparison()
        self.cfd_panel.set_polar_summary(summary.replace(" · ", "\n")
                                         + ("" if stab is None else "\n" + stab.summary().replace(" · ", "\n")))
        if stab is not None:
            log.info("Stability: %s", stab.summary())
        if polar.engine == "OpenFOAM":       # the CP from the computed forces, more accurate than the shape estimate
            from core.centre_of_pressure import cfd_centre_of_pressure
            info = model.info
            cp = cfd_centre_of_pressure(polar.alpha_deg, polar.cl, polar.cd, polar.cm, polar.ref_length_m,
                                        polar.moment_ref[0], info.bounds_min[0], info.chord_m)
            if cp is not None:
                self.cfd_view.show_cfd_cp(cp)
                log.info("Centre of pressure from the OpenFOAM polar: %.1f cm behind the nose (%s)",
                         100 * cp.from_nose_m, cp.method)
        log.success("Polar complete: %s", summary)
        self.notify(f"Polar complete — CL,max {polar.cl_max:.2f}, best L/D {polar.ld_max:.1f}", "success")
        self._status(f"Polar complete ({len(polar.alpha_deg)} points).")
        cond = self.cfd_panel.conditions()
        self.polar_mini.set_current(cond.alpha_deg, polar.cl_at(cond.alpha_deg), polar.cd_at(cond.alpha_deg))

    def abort(self) -> None:
        """Abort the running solve / sweep / import (and kill OpenFOAM if running)."""
        n = self.tasks.cancel(_ABORTABLE)
        self._resolve_pending = False
        runner = getattr(self, "_internal_runner", None)
        if runner is not None:
            runner.abort()
            n += 1
        if n:
            log.warning("Abort requested (%d task%s).", n, "" if n == 1 else "s")
            self._status("Aborting…")

    # =====================================================================
    # Engines / OpenFOAM
    # =====================================================================
    def detect_openfoam(self) -> None:
        """Probe for OpenFOAM in the background."""
        if self.tasks.is_running(DetectOpenFOAMWorker):
            return
        self._update_engine_pill(detecting=True)
        self.tasks.start(DetectOpenFOAMWorker(), on_result=self._on_detected,
                         on_error=lambda m, tb: self._on_detect_failed(m),
                         on_cancelled=lambda: self._update_engine_pill())

    def _on_detect_failed(self, message: str) -> None:
        log.warning("OpenFOAM detection failed: %s", message)
        self._update_engine_pill()

    def _on_detected(self, env: OpenFOAMEnvironment) -> None:
        self.of_env = env
        self.cfd_panel.set_openfoam_available(env.available, env.detail)
        if self._setup_dialog is not None:
            self._setup_dialog.set_environment(env)
        if env.available:
            log.success("%s", env.badge_text)
        else:
            log.info(env.badge_text)
        if not env.available and self.engine == SolverEngine.OPENFOAM:
            self._set_engine(SolverEngine.INSTANT)
        self._update_engine_pill()

    def _set_engine(self, engine: SolverEngine) -> None:
        if engine == SolverEngine.OPENFOAM and not self.of_env.available:
            self.cfd_panel.set_engine(SolverEngine.INSTANT)
            self._show_setup_dialog()
            return
        if engine != self.engine:
            self._resolve_pending = False
        self.engine = engine
        self._update_chart_visibility()
        self.cfd_panel.set_engine(engine)
        self._update_engine_pill()
        log.info("Solver engine: %s", engine.value)

    def _update_engine_pill(self, detecting: bool = False) -> None:
        if self.engine == SolverEngine.OPENFOAM:
            text, state = self.of_env.badge_text, "openfoam"
        elif detecting:
            text, state = "Instant Aero Engine · detecting OpenFOAM…", "instant"
        elif self.of_env.available:
            text, state = f"Instant Aero Engine · {self.of_env.badge_text} available", "instant"
        else:
            # Not having OpenFOAM is a normal state, so it is shown neutrally rather than as an alarm.
            text, state = "Instant Aero Engine · OpenFOAM not installed", "instant"
        self.engine_pill.setText(text)
        set_property(self.engine_pill, "state", state)
        self.sb_engine.setText(self.engine.value)

    def _on_engine_pill(self) -> None:
        if not self.of_env.available:
            self._show_setup_dialog()
            return
        self._set_engine(SolverEngine.INSTANT if self.engine == SolverEngine.OPENFOAM else SolverEngine.OPENFOAM)

    def _show_setup_dialog(self) -> None:
        if self._setup_dialog is not None:
            self._setup_dialog.raise_()
            return
        dlg = OpenFOAMSetupDialog(self.of_env, redetect=self.detect_openfoam, parent=self)
        self._setup_dialog = dlg
        try:
            dlg.exec()
        finally:
            self._setup_dialog = None

    # =====================================================================
    # Export
    # =====================================================================
    def _on_export(self, kind: str) -> None:
        {"screenshot": self.screenshot_dialog, "gif": self.record_gif, "csv": self.export_csv,
         "report": self.export_report}.get(kind, lambda: None)()

    def _default_name(self, suffix: str) -> str:
        model = self.geometry_mgr.model
        base = sanitize_filename(model.name if model else "aeroflow")
        return f"{base}_{time.strftime('%Y%m%d_%H%M%S')}{suffix}"

    def screenshot_dialog(self, transparent: bool = False) -> None:
        """Save a screenshot of the active view (4K for the 3-D view, all three charts for the polar).
        ``transparent``: 3-D view without background or floor, for slides and papers."""
        if self._recording:
            return
        if transparent and self.mode != AppMode.CFD:
            self._set_mode(AppMode.CFD)
        path, _ = QFileDialog.getSaveFileName(self, "Save screenshot", str(get_paths().exports / self._default_name(".png")),
                                              "PNG image (*.png)")
        if not path:
            return
        try:
            if self.mode == AppMode.POLAR:
                self.polar_big.save_png(path)
            elif self.mode == AppMode.LIVE:
                self.lab_view.save_png(path)
            else:
                self.cfd_view.save_screenshot(path, transparent=transparent)
            log.success("Screenshot saved: %s", path)
            self.notify(f"Screenshot saved: {Path(path).name}", "success")
        except Exception as exc:  # noqa: BLE001
            self._error("Screenshot failed", str(exc))

    def replay_streamlines(self, color_by: str = "speed") -> None:
        if self.mode != AppMode.CFD:
            self._set_mode(AppMode.CFD)
        if not self.cfd_view.start_replay(8.0, color_by):
            self._status("Solve first: the replay animates the streamlines of the computed flow.")
            return
        self.notify("Streamline replay: Simulation ▸ Streamline replay ▸ Stop to return.", "info")

    def record_replay(self) -> None:
        if self._recording:
            return
        if self.mode != AppMode.CFD:
            self._set_mode(AppMode.CFD)
        path, chosen = QFileDialog.getSaveFileName(
            self, "Save streamline replay", str(get_paths().exports / self._default_name("_replay.mp4")),
            "MP4 video (*.mp4);;Animated GIF (*.gif)")
        if not path:
            return
        if Path(path).suffix.lower() not in (".mp4", ".gif"):
            path += ".gif" if "gif" in chosen.lower() else ".mp4"
        self._recording = True
        self.menu_bar.setEnabled(False)
        self.sb_progress.show()
        try:
            self.cfd_view.record_replay(path, 8.0, 30, progress=lambda pct: self.sb_progress.setValue(int(pct * 10)))
            self.notify(f"Replay saved: {Path(path).name}", "success")
        except Exception as exc:  # noqa: BLE001
            self._error("Recording failed", str(exc))
        finally:
            self._recording = False
            self.menu_bar.setEnabled(True)
            self.sb_progress.hide()

    def record_gif(self) -> None:
        """Record a rotating flow animation."""
        if self._recording:
            return
        if self.mode != AppMode.CFD:
            self._set_mode(AppMode.CFD)
        path, chosen = QFileDialog.getSaveFileName(
            self, "Save animation", str(get_paths().exports / self._default_name(".mp4")),
            "MP4 video (*.mp4);;Animated GIF (*.gif)")
        if not path:
            return
        if Path(path).suffix.lower() not in (".mp4", ".gif"):
            path += ".gif" if "gif" in chosen.lower() else ".mp4"
        video = Path(path).suffix.lower() == ".mp4"
        # The recorder pumps the event loop between frames, so block re-entrant user actions meanwhile.
        self._recording = True
        self.left_dock.setEnabled(False)
        self.menu_bar.setEnabled(False)
        self.mode_switch.setEnabled(False)
        self.sb_progress.show()
        try:
            # MP4 is cheap per frame: twice the frames at 30 FPS for a smooth 5-second turn.
            self.cfd_view.record_gif(path, frames=150 if video else 72, fps=30 if video else 24,
                                     progress=lambda pct: self.sb_progress.setValue(int(pct * 10)))
            log.success("Animation saved: %s", path)
            self.notify(f"Animation saved: {Path(path).name}", "success")
        except Exception as exc:  # noqa: BLE001
            self._error("Recording failed", str(exc))
        finally:
            self._recording = False
            self.left_dock.setEnabled(True)
            self.menu_bar.setEnabled(True)
            self.mode_switch.setEnabled(True)
            self._progress_done()

    # =====================================================================
    # Projects
    # =====================================================================
    _project_path: Optional[Path] = None

    def save_project(self, ask: bool = False) -> None:
        from core.project import SUFFIX, ProjectState, save_project

        model = self.geometry_mgr.model
        if model is None:
            self._status("Nothing to save yet - load or generate a geometry first.")
            return
        path = self._project_path
        if ask or path is None:
            default = path or (get_paths().root / "projects" / f"{sanitize_filename(model.name)}{SUFFIX}")
            chosen, _ = QFileDialog.getSaveFileName(self, "Save project", str(default),
                                                    f"AeroFlow project (*{SUFFIX})")
            if not chosen:
                return
            path = Path(chosen)
        case = str(self.result.extra.get("case_dir", "")) if self.result is not None and self.result.extra else ""
        state = ProjectState(conditions=self.cfd_panel.conditions(), quality=self.cfd_panel.quality_value().value,
                             engine="openfoam" if self.engine == SolverEngine.OPENFOAM else "instant",
                             reference_mode=model.reference_mode.value, camera=self.cfd_view.camera_state(),
                             polar=self.polar if self._polar_model is model else None, openfoam_case=case,
                             workspaces=self._collect_workspaces())
        try:
            out = save_project(path, model, state)
        except OSError as exc:
            self._error("Saving the project failed", str(exc))
            return
        self._project_path = out
        self._add_recent(out)
        self.setWindowTitle(f"{out.stem} — {APP_NAME}")
        log.success("Project saved: %s", out)
        self.notify(f"Project saved: {out.name}", "success")

    def open_project_dialog(self) -> None:
        from core.project import SUFFIX

        start = str(self._project_path.parent if self._project_path else get_paths().root / "projects")
        path, _ = QFileDialog.getOpenFileName(self, "Open project", start, f"AeroFlow project (*{SUFFIX})")
        if path:
            self.open_project(path)

    def open_project(self, path: str | Path) -> None:
        from core.project import ProjectError, load_project

        try:
            model, state = load_project(path, get_paths().cache)
        except (ProjectError, GeometryError) as exc:
            self._error("Could not open the project", str(exc))
            return
        try:
            model = model.with_reference_mode(ReferenceAreaMode(state.reference_mode))
        except ValueError:
            pass
        if self.mode != AppMode.CFD:
            self._set_mode(AppMode.CFD)
        self.cfd_panel.set_conditions(state.conditions, commit=False)
        idx = self.cfd_panel.quality.findText(state.quality)
        if idx >= 0:
            self.cfd_panel.quality.setCurrentIndex(idx)
        engine = SolverEngine.OPENFOAM if state.engine == "openfoam" else SolverEngine.INSTANT
        self.cfd_panel.set_engine(engine if engine != SolverEngine.OPENFOAM or self.of_env.available
                                  else SolverEngine.INSTANT)
        self._set_engine(self.cfd_panel.selected_engine())
        self.geometry_mgr.set_model(model, keep_undo=False)
        self._model_changed(reset_camera=state.camera is None)
        if state.polar is not None:
            self._on_polar(state.polar, model)
        if state.camera:
            QTimer.singleShot(250, lambda c=state.camera: self.cfd_view.set_camera_state(c))
        self._restore_workspaces(state.workspaces)
        self._project_path = Path(path)
        self._add_recent(path)
        self.setWindowTitle(f"{Path(path).stem} — {APP_NAME}")
        if engine == SolverEngine.OPENFOAM and state.openfoam_case:
            self._status(f"Project opened. Its OpenFOAM result is in {state.openfoam_case} - run again to view it.")
        else:
            self._status("Project opened.")
        log.success("Project opened: %s", path)

    def _show_line_probe(self, data: dict) -> None:
        from ui.probe_dialog import LineProbeDialog

        dlg = getattr(self, "_line_probe_dialog", None)
        if dlg is None:
            dlg = LineProbeDialog(self)
            self._line_probe_dialog = dlg
        dlg.set_data(data)
        dlg.show()
        dlg.raise_()

    def _saved_custom_units(self) -> dict:
        import json

        try:
            return json.loads(str(self._settings().value("ui/units_custom", "{}")))
        except ValueError:
            return {}

    def _custom_units(self) -> None:
        """Choose SI or imperial for each kind of quantity."""
        from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFormLayout

        from config import units

        dlg = QDialog(self)
        dlg.setWindowTitle("Custom units")
        form = QFormLayout(dlg)
        boxes = {}
        cur = units.custom_choices() if units.system() == "Custom" else {
            k: units.side(k) for k in units.CATEGORIES}
        for key, text in units.CATEGORIES.items():
            cb = QComboBox()
            cb.addItems(["SI", "Imperial"])
            cb.setCurrentText(cur.get(key, "SI"))
            boxes[key] = cb
            form.addRow(text, cb)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._set_units("Custom", {k: cb.currentText() for k, cb in boxes.items()})
        else:
            self._set_units(units.system())

    def _set_units(self, name: str, custom: Optional[dict] = None) -> None:
        import json

        from config import units

        units.set_system(name, custom)
        self._settings().setValue("ui/units", name)
        if custom is not None:
            self._settings().setValue("ui/units_custom", json.dumps(units.custom_choices()))
        for n, act in getattr(self, "_unit_actions", {}).items():
            act.setChecked(n == name)
        self.cfd_panel.apply_units()
        if self.result is not None:
            self.cfd_view.hud.update_kpis(self.result.kpis, self.result.engine)

    def _show_propeller(self, p: dict) -> None:
        from config import units

        lines = [
            f"Thrust {units.fmt(p['thrust_n'], 'force', 1)}  ·  torque {p['torque_nm']:.2f} N·m  ·  "
            f"power {p['power_w'] / 1000.0:.2f} kW",
            "",
            f"Advance ratio J = V/(nD) = {p['J']:.3f}",
            f"Thrust coefficient CT = {p['CT']:.4f}",
            f"Torque coefficient CQ = {p['CQ']:.5f}",
            f"Power coefficient CP = {p['CP']:.4f}",
            f"Efficiency η = J·CT/CP = {p['eta']:.3f}",
            "",
            f"{p['rpm']:.0f} rpm, diameter {p['diameter_m']:.3f} m (MRF steady rotating frame).",
        ]
        text = "\n".join(lines)
        log.success("Propeller: %s", " · ".join(ln for ln in lines if ln))
        QMessageBox.information(self, "Propeller performance", text)

    def play_transient(self) -> None:
        r = self.result
        if r is None or not r.extra or not r.extra.get("transient") or "of_layout" not in r.extra:
            self._status("Run a transient OpenFOAM simulation first (OpenFOAM ▸ Run type: Transient).")
            return
        from ui.transient_player import TransientPlayer

        if self.mode != AppMode.CFD:
            self._set_mode(AppMode.CFD)
        dlg = TransientPlayer(r, self.cfd_view.set_result, self)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dlg.show()

    _pinned_result: Optional[tuple[GeometryModel, SolverResult]] = None
    _pinned_polar: Optional[Any] = None

    def pin_result(self) -> None:
        model = self.geometry_mgr.model
        if (self.result is None or model is None) and self.polar is None:
            self._status("Run a simulation or a polar first - there is nothing to pin.")
            return
        self._pinned_result = (model, self.result) if self.result is not None and model is not None else None
        self._pinned_polar = self.polar
        what = " and ".join(x for x, ok in (("the result", self._pinned_result), ("the polar", self.polar)) if ok)
        self.notify(f"Pinned {what} as A - change the design, solve again, then Simulation ▸ Compare.", "info")

    def compare_results(self) -> None:
        model = self.geometry_mgr.model
        if self._pinned_result is None and self._pinned_polar is None:
            self._status("Pin a result first (Simulation ▸ Pin result for comparison).")
            return
        flow = self._pinned_result is not None and self.result is not None and model is not None
        polars = (self._pinned_polar, self.polar) if self._pinned_polar is not None and self.polar is not None else None
        if polars is not None and polars[0] is polars[1]:
            polars = None
        if not flow and polars is None:
            self._status("Run a simulation (or a polar) on the changed design to compare it with the pinned one.")
            return
        from ui.compare import CompareWindow

        a = self._pinned_result if flow else (None, None)
        win = CompareWindow(a[0], a[1], model if flow else None, self.result if flow else None, self, polars=polars)
        win.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        win.show()

    def open_section_cp(self) -> None:
        if not self.cfd_view.has_result:
            self._status("Run a simulation first - the sections cut the surface pressure of the result.")
            return
        if self.mode != AppMode.CFD:
            self._set_mode(AppMode.CFD)
        from ui.section_cp import SectionCpDialog

        dlg = SectionCpDialog(self.cfd_view, self)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dlg.show()

    def grid_check(self) -> None:
        model = self.geometry_mgr.model
        if model is None:
            self._status("Load or generate a geometry first.")
            return
        self._status("Grid convergence check: solving on three grids…")
        self.tasks.start(GridCheckWorker(self.solver, model, self.cfd_panel.conditions()),
                         on_result=self._on_grid_check, on_error=lambda m, tb: self._error("Grid check failed", m),
                         on_progress=self._progress, on_finished=self._progress_done)

    def _on_grid_check(self, text: str) -> None:
        log.info("Grid convergence check:\n%s", text)
        box = QMessageBox(self)
        box.setWindowTitle("Grid convergence check")
        box.setText("Instant Aero Engine, current flow conditions.")
        box.setInformativeText(text + "\n\nGCI: estimated relative uncertainty of the fine-grid value "
                               "(Roache / Celik et al. 2008). The Instant engine's resolution is the number of surface "
                               "elements.")
        box.exec()

    def open_flight_dynamics(self) -> None:
        polar = getattr(self, "polar", None)
        if polar is None or getattr(self, "_polar_model", None) is not self.geometry_mgr.model:
            self._error("Flight dynamics", "Run a polar sweep of the current aircraft first (Polar analysis, Ctrl+2): "
                        "the flight model uses its lift, drag and pitching-moment curves.")
            return
        from ui.flight_dialog import FlightDialog

        dlg = FlightDialog(polar, self)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self._install_undo(dlg)
        if self._elevator_power is not None:
            dlg.set_elevator_power(self._elevator_power)
        self._flight_dlg = dlg
        dlg.destroyed.connect(lambda _o=None: setattr(self, "_flight_dlg", None))
        from ui.window_memory import remember

        remember(dlg, "flight")
        dlg.show()

    def open_control_surfaces(self) -> None:
        from ui.control_dialog import ControlSurfaceDialog

        self._show_tool("controls", ControlSurfaceDialog, self.use_elevator_power)

    def use_elevator_power(self, cm_de: float) -> None:
        """Elevator power from the control-surface tool, used by the flight-dynamics tool."""
        self._elevator_power = float(cm_de)
        dlg = self._flight_dlg
        if dlg is not None:
            try:
                dlg.set_elevator_power(self._elevator_power)
                dlg.raise_()
            except RuntimeError:
                self._flight_dlg = None
        self.notify(f"Flight dynamics now uses Cm_δe = {cm_de:+.4f}/°" + ("" if dlg is not None else
                    " (open Simulation ▸ Flight dynamics)"), "success")

    def open_airfoil_tool(self) -> None:
        from ui.airfoil_dialog import AirfoilDialog

        self._show_tool("airfoil", AirfoilDialog)

    def open_aircraft_tool(self) -> None:
        from ui.aircraft_dialog import AircraftDialog

        self._show_tool("aircraft", AircraftDialog)

    def open_mission_tool(self) -> None:
        from ui.mission_dialog import MissionDialog

        self._show_tool("mission", MissionDialog)

    def open_wing_tool(self) -> None:
        from ui.wing_dialog import WingDialog

        self._show_tool("wing", WingDialog)

    def open_shape_opt(self) -> None:
        from ui.shape_opt_dialog import ShapeOptDialog

        def airfoil(name: str, outline: Any) -> None:
            from ui.airfoil_dialog import AirfoilDialog

            self._show_tool("airfoil", AirfoilDialog).set_outline(name, outline)

        def wing(p: dict) -> None:
            from ui.wing_dialog import WingDialog

            dlg = self._show_tool("wing", WingDialog)
            for sp, v in ((dlg.span, p["span"]), (dlg.root, p["root"]), (dlg.taper, p["taper"]),
                          (dlg.washout, p["washout"]), (dlg.re, p["re"])):
                sp.setValue(v)
            dlg.code.setText(p["code"])
            dlg.recompute()

        self._show_tool("shapeopt", ShapeOptDialog, airfoil, wing)

    def open_inverse(self) -> None:
        from ui.inverse_dialog import InverseDialog

        def airfoil(name: str, outline: Any) -> None:
            from ui.airfoil_dialog import AirfoilDialog

            self._show_tool("airfoil", AirfoilDialog).set_outline(name, outline)

        self._show_tool("inverse", InverseDialog, airfoil)

    def open_weight_balance(self) -> None:
        from ui.weight_balance_dialog import WeightBalanceDialog

        def from_design() -> Optional[dict]:
            dlg = self._tools.get("aircraft")
            d = getattr(dlg, "design", None) if dlg is not None else None
            if d is None:
                return None
            return {"mac": d.mac, "mtow": d.spec.mass, "neutral_point": d.neutral_point, "fuel": d.spec.fuel_mass}

        self._show_tool("wb", WeightBalanceDialog, from_design)

    def open_share(self) -> None:
        from core.share_server import ShareServer
        from ui.share_dialog import ShareDialog

        if self._share is None:
            self._share = ShareServer(f"{APP_NAME} - shared results")
        self._show_tool("share", ShareDialog, self._share, self.export_combined_report)

    def open_console(self) -> None:
        from ui.script_console import ScriptConsole

        dlg = getattr(self, "_console", None)          # kept apart from the tools: not saved in projects
        if dlg is None:
            dlg = ScriptConsole(self, self)
            self._console = dlg                          # hidden, not deleted, on close: keeps its variables
            from ui.window_memory import remember

            remember(dlg, "console")
        dlg.show()
        dlg.raise_()
        return dlg

    def open_libraries(self) -> None:
        from ui.library_dialog import LibraryDialog

        dlg = getattr(self, "_libraries", None)
        if dlg is None:
            dlg = LibraryDialog(self)
            self._libraries = dlg
            from ui.window_memory import remember

            remember(dlg, "libraries")
        dlg.show()
        dlg.raise_()

    def _record_sources(self) -> list:
        out = [("Main window: current page", self.stack.currentWidget()), ("Main window: whole window", self),
               ("3-D view", self.cfd_view), ("Polar charts", self.polar_big)]
        for key, title in (("supersonic", "Supersonic Lab"), ("nozzle", "Rocket Nozzle Lab")):
            win = self._lab_window(key)
            if win is not None:
                out.append((title, win))
        for _key, dlg in list(self._tools.items()):
            try:
                if dlg.isVisible() and type(dlg).__name__ != "RecordDialog":
                    out.append((dlg.windowTitle().split(" — ")[0], dlg))
            except RuntimeError:
                continue
        return out

    def open_recorder(self) -> None:
        from ui.record_dialog import RecordDialog

        dlg = getattr(self, "_recorder_dlg", None)
        if dlg is None:
            dlg = RecordDialog(self._record_sources, self.notify, self)
            self._recorder_dlg = dlg
        dlg._fill()
        dlg.show()
        dlg.raise_()

    def open_slipstream(self) -> None:
        from ui.slipstream_dialog import SlipstreamDialog

        self._show_tool("slipstream", SlipstreamDialog)

    def open_entry(self) -> Any:
        from ui.entry_dialog import EntryDialog

        return self._show_tool("entry", EntryDialog)

    def open_unsteady(self) -> None:
        from ui.unsteady_dialog import UnsteadyDialog

        self._show_tool("unsteady", UnsteadyDialog)

    def open_extra(self, key: str) -> Any:
        """One of the tools in Tools ▸ More analyses (see ui.extra_tools.EXTRA_TOOLS)."""
        from ui.extra_tools import open_extra

        return open_extra(self, key)

    # -- internal flow (left bar: Flow type ▸ Internal) -------------------------------------------------
    def _on_flow_type(self, kind: str) -> None:
        if kind == "internal":
            self._status("Internal flow: load a part (or import yours), set the inlet and outlet, then Run "
                         "(OpenFOAM).")
        else:
            self.cfd_view.clear_internal()

    def _show_ends(self) -> None:
        import numpy as np

        model = self.geometry_mgr.model
        ends = getattr(self, "_ends", {"inlet": None, "outlet": None})
        self.cfd_view.show_ends(model, ends["inlet"], ends["outlet"])
        if model is None or ends["inlet"] is None and ends["outlet"] is None:
            self.cfd_panel.ends_label.setText("Inlet and outlet: not set")
            return
        tri = np.asarray(model.vertices)[np.asarray(model.faces)]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)

        def a(mask):
            return f"{float(area[mask].sum()) * 1e4:.2f} cm²" if mask is not None and mask.any() else "not set"

        self.cfd_panel.ends_label.setText(f"Inlet (blue)  {a(ends['inlet'])}\nOutlet (red)  {a(ends['outlet'])}")

    def _load_internal(self, name: str) -> None:
        from dataclasses import replace as dc_replace

        from core import internal_geometries as ig

        self._status(f"Building {name}…")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            g = ig.build(name)
        finally:
            QApplication.restoreOverrideCursor()
        if self.mode != AppMode.CFD:
            self._set_mode(AppMode.CFD)
        self._keep_ends = True
        try:
            self.geometry_mgr.set_model(g.model)
            self._model_changed(reset_camera=True)
        finally:
            self._keep_ends = False
        self._ends = {"inlet": g.inlet, "outlet": g.outlet}
        self.cfd_view.clear_internal()
        self._show_ends()
        c = self.cfd_panel.conditions()
        self.cfd_panel.set_conditions(dc_replace(c, fluid=g.fluid, velocity_ms=g.speed), commit=False)
        self.cfd_panel.set_rotor(g.rotor)
        self.cfd_panel.internal_note.setText(g.note)
        self.notify(f"{g.model.name}: inlet blue, outlet red. Press Run to solve the flow through it (OpenFOAM).")

    def _ends_request(self, what: str) -> None:
        model = self.geometry_mgr.model
        if model is None:
            self._status("Load or import a part first.")
            return
        if what == "clear":
            self._ends = {"inlet": None, "outlet": None}
            self._show_ends()
            return
        if what in ("x", "y", "z"):
            from core.openfoam_internal import find_ends

            try:
                e = find_ends(model, what)
            except ValueError as exc:
                self._status(str(exc))
                return
            self._ends = {"inlet": e.inlet, "outlet": e.outlet}
            self._show_ends()
            return
        self._picking = what
        if self.mode != AppMode.CFD:
            self._set_mode(AppMode.CFD)
        self.cfd_view.set_probe_mode("face")
        self._status(f"Click the {what} face of the part in the 3-D view.")

    def _face_picked(self, point) -> None:
        from core import internal_geometries as ig

        model = self.geometry_mgr.model
        what = getattr(self, "_picking", None)
        if model is None or what not in ("inlet", "outlet"):
            return
        mask = ig.flat_region(model, ig.nearest_face(model, point))
        ends = getattr(self, "_ends", {"inlet": None, "outlet": None})
        other = "outlet" if what == "inlet" else "inlet"
        if ends[other] is not None:
            ends[other] = ends[other] & ~mask
        if what == "outlet" and ends["outlet"] is not None:
            ends["outlet"] = ends["outlet"] | mask          # several outlets (a T, a manifold)
        else:
            ends[what] = mask
        self._ends = ends
        self._picking = None
        self._show_ends()

    def _run_internal(self, model, cond, quality) -> None:
        import threading

        from core import openfoam_bridge as ofb
        from core import openfoam_internal as oi

        ends = getattr(self, "_ends", {"inlet": None, "outlet": None})
        try:
            e = oi.ends_from_masks(model, ends["inlet"] if ends["inlet"] is not None else [False],
                                   ends["outlet"] if ends["outlet"] is not None else [False])
        except ValueError as exc:
            self._status(str(exc))
            return
        if getattr(self, "_internal_runner", None) is not None:
            self._status("An internal-flow run is going on — abort it (Esc) first.")
            return
        env = self.of_env
        if env is None or not env.available:
            self._error("OpenFOAM needed", "Internal flow is solved with OpenFOAM, which was not found. See "
                        "Simulation ▸ OpenFOAM setup guide.")
            return
        p = self.cfd_panel
        open_inlet, p_out = p.machine_drive()
        case = oi.InternalCase(cond, "x", quality, p.openfoam_iterations(), p.openfoam_layers() or 3,
                               p.openfoam_turbulence(), p.openfoam_procs(), bool(env.is_esi), p.rotor_zone(),
                               open_inlet, p_out)
        p.set_busy(True)
        p.internal_result.setText("Meshing and solving with OpenFOAM… (minutes; Esc aborts)")
        bridge = getattr(self, "_internal_bridge", None)
        if bridge is None:
            from PySide6.QtCore import QObject
            from PySide6.QtCore import Signal as _Signal

            class _B(QObject):
                done = _Signal(object, str)
                line = _Signal(str)
                progress = _Signal(float, str)

            bridge = _B(self)
            bridge.done.connect(self._internal_done)
            bridge.line.connect(lambda t: log.info("%s", t))
            bridge.line.connect(lambda t: self.cfd_panel.internal_result.setText(f"OpenFOAM: {t.strip()} — Esc aborts")
                                if t.strip().startswith("snappyHexMesh:") else None)     # live meshing progress
            bridge.progress.connect(self._internal_progress)
            self._internal_bridge = bridge

        def work() -> None:
            try:
                layout, settings, ends_ = oi.write_internal_case(model, case, ends=e)
                bridge.line.emit(f"Internal flow case: {layout.case_dir}")
                self._internal_runner = ofb.OpenFOAMRunner(env, on_log=bridge.line.emit,
                                                           on_progress=lambda f, m: bridge.progress.emit(float(f), str(m)))
                self._internal_runner.run(layout, settings)
                res = oi.read_results(layout.case_dir, case, ends_)
                bridge.done.emit((res, layout.case_dir, ends_, case, model), "")
            except Exception as exc:  # noqa: BLE001 - reported in the window
                bridge.done.emit(None, str(exc))

        threading.Thread(target=work, name="internal-flow", daemon=True).start()

    def _internal_progress(self, frac: float, message: str) -> None:
        """Progress of the OpenFOAM stages (mesh, solver iterations) in the status bar and the Flow type card."""
        self.sb_progress.show()
        self.sb_progress.setValue(int(max(0.0, min(frac, 1.0)) * 1000))
        self.cfd_panel.internal_result.setText(f"OpenFOAM: {message} ({frac * 100:.0f} %) — Esc aborts")
        self._status(f"Internal flow: {message} ({frac * 100:.0f} %)")

    def _internal_done(self, payload, error: str) -> None:
        import numpy as np
        import pyvista as pv

        from core import openfoam_bridge as ofb
        from core import openfoam_internal as oi

        self._internal_runner = None
        self.sb_progress.hide()
        p = self.cfd_panel
        p.set_busy(False)
        if payload is None:
            p.internal_result.setText(f"⚠ {error}")
            self._error("Internal flow failed", error, modal=False)
            return
        r, case_dir, ends, case, model = payload
        st = case.conditions.atmosphere
        if case.open_inlet:                                 # a machine: what it delivers
            text = (f"Flow rate   {r.flow_rate * 1e3:9.3f} L/s\nPressure rise {r.pressure_rise / 1e3:7.2f} kPa "
                    f"(head {r.head:.2f} m)\nHydraulic power {r.hydraulic_power / 1e3:5.2f} kW\n"
                    f"Inlet speed {r.v_in:9.3f} m/s")
        else:
            text = (f"Flow rate   {r.flow_rate * 1e3:9.3f} L/s\nΔp          {r.dp_static:9.1f} Pa static, "
                    f"{r.dp_total:.1f} Pa total\nLoss K      {r.loss_coefficient:9.3f}\nRe (inlet)  {r.reynolds:9.3g}")
        imb = oi.mass_imbalance(r)
        if np.isfinite(imb) and imb > 0.05:                   # mass not conserved: the numbers are not a solution
            text = (f"⚠ NOT CONVERGED: {r.flow_in * 1e3:.2f} L/s enter but {r.flow_rate * 1e3:.2f} L/s leave. "
                    "Do not use these numbers: run more iterations, a finer mesh, or check the part (closed; the "
                    "rotating zone around the blades only, a few cells clear of the stationary walls).\n") + text
        ymin, ymax, ymean = r.yplus
        if np.isfinite(ymean):
            text += f"\ny+          {ymin:.1f} … {ymax:.1f}"
            if not 30.0 <= ymean <= 300.0:
                h = oi.first_cell_height(r.v_in, max(np.ptp(np.asarray(model.vertices), axis=0).max(), 1e-6),
                                         st.dynamic_viscosity / st.density)
                text += f"\n⚠ y+ wants 30-300: first cell ≈ {h * 1e3:.3g} mm"
        if case.rotor is not None and case.rotor.on:
            text += f"\nImpeller {case.rotor.rpm:.0f} rpm"
        p.internal_result.setText(text)
        path = ofb.find_vtk_output(case_dir)
        if path is None:
            self._status("The run finished but wrote no VTK output for the 3-D view.")
            return
        mesh = pv.read(str(path))
        mesh = mesh.combine() if isinstance(mesh, pv.MultiBlock) else mesh
        if "U" not in mesh.point_data:
            mesh = mesh.cell_data_to_point_data()
        n_in = np.asarray(ends.inlet_normal, float)
        pts = np.asarray(mesh.points)
        rel = pts - ends.inlet_centre
        depth = -(rel @ n_in)                                 # distance into the part from the inlet plane
        radial = np.linalg.norm(rel + depth[:, None] * n_in, axis=1)
        r_in = np.sqrt(ends.inlet_area / np.pi)
        near = pts[(depth > 0) & (depth < 0.15 * r_in + 1e-9 + 0.05 * r_in) & (radial < 0.95 * r_in)]
        if len(near) < 20:
            near = pts[(depth > 0) & (radial < r_in)][:2000]
        rng = np.random.default_rng(1)
        seeds = near[rng.choice(len(near), size=min(150, len(near)), replace=False)] if len(near) else near
        lines = None
        if len(seeds):
            lines = mesh.streamlines_from_source(pv.PolyData(seeds), vectors="U", integration_direction="forward",
                                                 max_steps=20000, initial_step_length=0.2, step_unit="cl")
        self.cfd_view.show_internal_result(mesh, lines, case.conditions.velocity_ms, tuple(-n_in))
        self.cfd_view.hud.show_internal(r.flow_rate * 1e3, r.dp_total, r.loss_coefficient if not case.open_inlet
                                        else float("nan"), r.v_in, r.v_out, r.reynolds,
                                        f"OpenFOAM internal flow · {case.conditions.fluid}"
                                        + (f" · impeller {case.rotor.rpm:.0f} rpm" if case.rotor and case.rotor.on else ""))
        what = (f"head {r.head:.2f} m" if case.open_inlet else f"Δp {r.dp_total:.0f} Pa")
        if np.isfinite(imb) and imb > 0.05:
            self.notify(f"Internal flow did not converge: inlet {r.flow_in * 1e3:.2f} L/s, outlet "
                        f"{r.flow_rate * 1e3:.2f} L/s. See the Flow type card.", "warning")
            return
        self.notify(f"Internal flow: {r.flow_rate * 1e3:.3f} L/s, {what}. Simulation ▸ Streamline replay plays the "
                    "flow from the inlet.", "success")

    def open_pipes(self) -> Any:
        from ui.pipe_dialog import PipeSystemDialog

        return self._show_tool("pipes", PipeSystemDialog)

    def open_airfoil_db(self) -> Any:
        from ui.airfoil_db_dialog import AirfoilDatabaseDialog

        return self._show_tool("airfoildb", AirfoilDatabaseDialog)

    def open_profiler(self) -> Any:
        from ui.profiler_dialog import ProfilerDialog

        return self._show_tool("profiler", ProfilerDialog)

    def open_remote(self) -> Any:
        from ui.remote_dialog import RemoteRunDialog

        return self._show_tool("remote", RemoteRunDialog)

    # -- templates, project comparison, plugins, tutorials, validation (2.4) ------------------------
    def open_templates(self) -> None:
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QListWidget, QListWidgetItem, QVBoxLayout

        from core.templates import TEMPLATES

        dlg = QDialog(self)
        dlg.setWindowTitle(f"New from template — {APP_NAME}")
        dlg.resize(560, 380)
        lst = QListWidget()
        for key, t in TEMPLATES.items():
            item = QListWidgetItem(f"{t.title}\n{t.description}")
            item.setData(Qt.ItemDataRole.UserRole, key)
            lst.addItem(item)
        lst.setWordWrap(True)
        lst.setCurrentRow(0)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Open | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        lst.itemDoubleClicked.connect(lambda _i: dlg.accept())
        lay = QVBoxLayout(dlg)
        lay.addWidget(lst)
        lay.addWidget(buttons)
        if dlg.exec() == QDialog.DialogCode.Accepted and lst.currentItem() is not None:
            self.apply_template(lst.currentItem().data(Qt.ItemDataRole.UserRole))

    def apply_template(self, key: str) -> None:
        """Load a template's geometry and conditions and open its tools with their inputs."""
        from core.templates import TEMPLATES, geometry_model

        t = TEMPLATES[key]
        if self.mode != AppMode.CFD:
            self._set_mode(AppMode.CFD)
        model = geometry_model(t)
        if model is not None:                        # tools-only templates leave the wind tunnel alone
            self.geometry_mgr.set_model(model)
            self._model_changed(reset_camera=True)
            c = self.cfd_panel.conditions()
            cond = t.conditions
            self.cfd_panel.set_conditions(replace(c, alpha_deg=float(cond.get("alpha", c.alpha_deg)),
                                                  velocity_ms=float(cond.get("speed", c.velocity_ms)),
                                                  altitude_m=float(cond.get("altitude", c.altitude_m))), commit=True)
        for tool_key, state in t.tools.items():
            self._tool_states[tool_key] = state
            dlg = self._tools.get(tool_key)
            if dlg is not None:
                self._apply_tool_state(dlg, state)
            self.open_extra(tool_key)
        self.notify(f"Template: {t.title}.", "success")

    def compare_projects(self) -> None:
        import tempfile

        from core.project import load_project

        paths = []
        for which in ("first", "second"):
            path, _ = QFileDialog.getOpenFileName(self, f"Compare projects: the {which}", str(get_paths().root),
                                                  "AeroFlow project (*.aeroflow)")
            if not path:
                return
            paths.append(path)
        polars = []
        for path in paths:
            try:
                _model, state = load_project(path, Path(tempfile.mkdtemp(prefix="aeroflow_cmp_")))
            except Exception as exc:  # noqa: BLE001
                self._error("Could not read the project", str(exc))
                return
            if state.polar is None:
                self._status(f"{Path(path).name} has no polar: open it, run a polar and save it again.")
                return
            polars.append(state.polar)
        from ui.compare import CompareWindow

        win = CompareWindow(None, None, None, None, self, polars=(polars[0], polars[1]))
        win.setWindowTitle(f"{Path(paths[0]).stem}  vs  {Path(paths[1]).stem} — {APP_NAME}")
        win.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        win.show()

    def show_plugins(self) -> None:
        from PySide6.QtWidgets import QMessageBox

        from core.plugins import plugin_dir

        infos = getattr(self, "_plugins", [])
        if not infos:
            text = (f"No plugins installed. Put .py files with a register(api) function in\n{plugin_dir()}\n"
                    "(see example_plugin.py.txt there) and start the program again.")
        else:
            text = "\n\n".join((f"✔ {p.name}: " + (", ".join(p.actions) or "no commands")) if p.ok
                               else f"✖ {p.name}: {p.error.splitlines()[0]}" for p in infos)
        QMessageBox.information(self, f"Plugins — {APP_NAME}", text)

    def start_tutorial(self, key: str) -> None:
        if getattr(self, "_tutorial", None) is not None:
            try:
                self._tutorial.close_tour(False)
            except RuntimeError:
                pass
        from ui.tutorials import start

        self._tutorial = start(self, key)
        self._tutorial.finished.connect(lambda _c: setattr(self, "_tutorial", None))

    def validation_report(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        from core import validation

        self._status("Running the validation cases…")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            cases = validation.run_all(lambda name: (self._status(f"Validation: {name}…"), QApplication.processEvents()))
            path = validation.write_report(get_paths().exports / "validation_report.html", cases)
        finally:
            QApplication.restoreOverrideCursor()
        passed = sum(c.passed for c in cases)
        self.notify(f"Validation: {passed} of {len(cases)} checks pass. Report: {path.name}",
                    "success" if passed == len(cases) else "warning")
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    # -- tool windows: one per kind, inputs remembered and saved in projects ------------------------
    def _show_tool(self, key: str, cls: Any, *args: Any) -> Any:
        dlg = self._tools.get(key)
        if dlg is not None:
            dlg.show()
            dlg.raise_()
            dlg.activateWindow()
            return dlg
        dlg = cls(*args, self) if args else cls(self)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        st = self._tool_states.get(key)
        if st:
            self._apply_tool_state(dlg, st)
        self._tools[key] = dlg
        dlg.finished.connect(lambda _r, k=key, d=dlg: self._tool_closed(k, d))
        self._install_undo(dlg)
        from ui.accessibility import name_controls
        from ui.window_memory import remember

        remember(dlg, f"tool/{key}")
        name_controls(dlg)
        dlg.show()
        return dlg

    def _install_undo(self, dlg: Any) -> None:
        """Ctrl+Z / Ctrl+Y in the tool window step through its input history."""
        from ui.tool_undo import install

        try:
            install(dlg, lambda d=dlg: self._tool_state(d), lambda st, d=dlg: self._apply_tool_state(d, st))
        except Exception as exc:  # noqa: BLE001 - undo is a convenience; never block the tool
            log.debug("Undo not available for %s: %s", type(dlg).__name__, exc)

    @staticmethod
    def _tool_state(dlg: Any) -> dict:
        from ui.state_io import widget_state

        return dlg.get_state() if hasattr(dlg, "get_state") else widget_state(dlg)

    @staticmethod
    def _apply_tool_state(dlg: Any, st: dict) -> None:
        from ui.state_io import apply_widget_state

        try:
            if hasattr(dlg, "set_state"):
                dlg.set_state(st)
            else:
                apply_widget_state(dlg, st, "recompute")
        except Exception as exc:  # noqa: BLE001 - an old or foreign state must never block a tool
            log.warning("Could not restore the tool's inputs: %s", exc)

    def _tool_closed(self, key: str, dlg: Any) -> None:
        try:
            self._tool_states[key] = self._tool_state(dlg)
        except RuntimeError:
            pass
        self._tools.pop(key, None)

    def _collect_workspaces(self) -> dict:
        tools = dict(self._tool_states)
        for key, dlg in list(self._tools.items()):
            try:
                tools[key] = self._tool_state(dlg)
            except RuntimeError:
                self._tools.pop(key, None)
        ws: dict = {"tools": tools}
        notes = self.cfd_view.notes_3d()
        if notes:
            ws["notes3d"] = [{"point": list(p), "text": t} for p, t in notes]
        if self._experimental:
            ws["experimental"] = [d.to_dict() for d in self._experimental]
        if self._nozzle is not None:
            ws["nozzle"] = self._nozzle._state()
        elif "nozzle" in self._pending_labs:
            ws["nozzle"] = self._pending_labs["nozzle"]
        if self._supersonic is not None:
            from ui.state_io import widget_state

            ws["supersonic"] = widget_state(self._supersonic)
        elif "supersonic" in self._pending_labs:
            ws["supersonic"] = self._pending_labs["supersonic"]
        return ws

    def _restore_workspaces(self, ws: dict) -> None:
        if not isinstance(ws, dict):
            return
        self._tool_states = dict(ws.get("tools") or {})
        try:
            self.cfd_view.clear_notes_3d()
            for n in ws.get("notes3d") or []:
                self.cfd_view.add_note_3d(n["point"], str(n["text"]))
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not restore the 3-D notes: %s", exc)
        try:
            from core.expdata import ExperimentalPolar

            self._experimental = [ExperimentalPolar.from_dict(d) for d in ws.get("experimental") or []]
            self._show_experimental()
        except Exception as exc:  # noqa: BLE001 - old or foreign project data
            log.warning("Could not restore the experimental data: %s", exc)
        for key, dlg in list(self._tools.items()):
            if key in self._tool_states:
                self._apply_tool_state(dlg, self._tool_states[key])
        for lab in ("nozzle", "supersonic"):
            st = ws.get(lab)
            if not st:
                continue
            win = self._nozzle if lab == "nozzle" else self._supersonic
            if win is None:
                self._pending_labs[lab] = st
            else:
                self._apply_lab_state(lab, win, st)

    def _apply_lab_state(self, lab: str, win: Any, st: dict) -> None:
        try:
            if lab == "nozzle":
                win._set_state(st)
            else:
                win.restore_state(st)
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not restore the %s lab: %s", lab, exc)

    def open_aero_calc(self) -> None:
        from ui.aero_calc_dialog import AeroCalculator

        self._show_tool("calc", AeroCalculator)

    def open_propeller_tool(self) -> None:
        from ui.propeller_dialog import PropellerDialog

        def build(d: float, blades: int, pd: float) -> None:
            from core.geometry_manager import build_propeller

            self.geometry_mgr.set_model(build_propeller(d, blades, pd))
            self._model_changed(reset_camera=True)
            self.notify(f"Propeller D {d:g} m, {blades} blades, P/D {pd:g} loaded into the wind tunnel.")

        self._show_tool("propeller", PropellerDialog, build)

    def open_param_study(self) -> None:
        model = self.geometry_mgr.model
        if model is None:
            self._status("Load or generate a geometry first.")
            return
        from ui.param_study import ParamStudyDialog

        dlg = ParamStudyDialog(self.solver, model, self.cfd_panel.conditions(), self.cfd_panel.quality_value(), self)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dlg.show()

    def open_doe(self) -> None:
        model = self.geometry_mgr.model
        if model is None:
            self._status("Load or generate a geometry first.")
            return
        from ui.doe_dialog import DOEDialog

        def apply(cond) -> None:
            self.cfd_panel.set_conditions(cond, commit=True)
            self.notify("Optimum conditions set in the wind tunnel.")

        dlg = DOEDialog(self.solver, model, self.cfd_panel.conditions(), self.cfd_panel.quality_value(), apply, self)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dlg.show()

    def _on_slice_sweep(self, on: bool) -> None:
        if on and not self.cfd_view.has_result:
            self._status("Run a simulation first - the slice sweeps through the flow result.")
            self.cfd_panel.stop_slice_sweep()
            return
        self.cfd_view.update_settings(self.cfd_panel.visual_settings(), immediate=True)
        self.cfd_view.set_slice_sweep(on)

    # -- VTK / ParaView ------------------------------------------------------------
    def export_vtk(self, open_after: bool = False) -> Optional[Path]:
        """Save the current flow result as a VTK multiblock (.vtm) for ParaView / other post-processors."""
        if not self.cfd_view.has_result:
            self._status("Run a simulation first - there is no flow field to export.")
            return None
        if open_after:
            path = str(get_paths().exports / self._default_name(".vtm"))
        else:
            path, _ = QFileDialog.getSaveFileName(self, "Export flow field", str(get_paths().exports /
                                                                                self._default_name(".vtm")),
                                                  "VTK multiblock (*.vtm)")
            if not path:
                return None
        try:
            out = self.cfd_view.export_vtk(path)
        except Exception as exc:  # noqa: BLE001
            self._error("Export failed", str(exc))
            return None
        log.success("Flow field exported: %s", out)
        if not open_after:
            self.notify(f"Flow field exported: {out.name}", "success")
        return out

    @staticmethod
    def _find_paraview() -> Optional[str]:
        import glob
        import shutil

        exe = shutil.which("paraview")
        if exe:
            return exe
        for root in (os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("LOCALAPPDATA", "")):
            hits = sorted(glob.glob(os.path.join(root, "ParaView*", "bin", "paraview.exe")))
            if hits:
                return hits[-1]                       # newest version (sorted by folder name)
        return None

    def open_in_paraview(self) -> None:
        exe = self._find_paraview()
        if exe is None:
            ans = QMessageBox.question(self, "ParaView not found",
                                       "ParaView (free, from Kitware) was not found on this PC.\n\n"
                                       "Open the ParaView download page?")
            if ans == QMessageBox.StandardButton.Yes:
                QDesktopServices.openUrl(QUrl("https://www.paraview.org/download/"))
            return
        out = self.export_vtk(open_after=True)
        if out is None:
            return
        import subprocess

        try:
            subprocess.Popen([exe, str(out)], close_fds=True)  # noqa: S603 - local ParaView executable
            self.notify("Opening the result in ParaView…", "info")
        except OSError as exc:
            self._error("Could not start ParaView", str(exc))

    # -- camera bookmarks --------------------------------------------------------------
    def _save_bookmark(self, n: int) -> None:
        import json

        self._settings().setValue(f"camera/bookmark{n}", json.dumps(self.cfd_view.camera_state()))
        self._status(f"Camera view {n} saved (Alt+{n} to return to it).")

    def _goto_bookmark(self, n: int) -> None:
        import json

        raw = self._settings().value(f"camera/bookmark{n}", "")
        if not raw:
            self._status(f"No view saved as {n} yet - use Ctrl+Alt+{n} to save the current view.")
            return
        if self.mode != AppMode.CFD:
            self._set_mode(AppMode.CFD)
        try:
            self.cfd_view.set_camera_state(json.loads(str(raw)))
        except ValueError:
            self._status(f"Camera view {n} is damaged - save it again.")

    def export_csv(self) -> None:
        """Export the polar as CSV."""
        if self.polar is None:
            self._status("Run a polar sweep first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export polar CSV",
                                              str(get_paths().exports / default_export_name(self.polar, ".csv")),
                                              "CSV (*.csv)")
        if path:
            try:
                export_polar_csv(self.polar, path)
                log.success("Polar CSV saved: %s", path)
                self.notify(f"Polar CSV saved: {Path(path).name}", "success")
            except OSError as exc:
                self._error("Export failed", str(exc))

    def export_report(self) -> None:
        """Export the HTML engineering report."""
        if self._recording:
            return
        model = self.geometry_mgr.model
        if model is None:
            self._status("Nothing to report yet.")
            return
        dlg = ExportReportDialog(self._default_name("_report.html"), self.polar is not None, self.result is not None, self)
        if dlg.exec() != ExportReportDialog.DialogCode.Accepted:
            return
        opt = dlg.options()
        images: list[tuple[str, str | Path]] = []
        try:
            snap_dir = opt.path.parent / (opt.path.stem + "_assets")
            if opt.include_screenshot and self.result is not None:
                previous = self.mode
                if previous != AppMode.CFD:
                    self._set_mode(AppMode.CFD)
                QApplication.processEvents()
                shot = self.cfd_view.save_screenshot(snap_dir / "flow.png", target_width=1920)
                images.append(("3-D flow field", shot))
                if previous != AppMode.CFD:
                    self._set_mode(previous)
            if opt.include_polar_charts and self.polar is not None:
                for name, plot in zip(("Lift curve", "Drag polar", "Efficiency", "Pitching moment"),
                                      self.polar_big.plots()):
                    images.append((name, export_plot_png(plot, snap_dir / f"{sanitize_filename(name)}.png")))
            cond = self.result.conditions if self.result is not None else self.cfd_panel.conditions()
            atm = cond.atmosphere
            engine = self.result.engine if self.result else self.engine.value
            cond_rows = [("Engine", engine),
                         ("Velocity", f"{cond.velocity_ms:.2f} m/s"), ("Angle of attack", f"{cond.alpha_deg:.2f}°"),
                         ("Sideslip", f"{cond.beta_deg:.2f}°"), ("Altitude", f"{cond.altitude_m:.0f} m"),
                         ("Density", f"{atm.density:.4f} kg/m³"), ("Mach", f"{cond.mach:.3f}")]
            out = export_html_report(opt.path, polar=self.polar, kpis=self.result.kpis if self.result else None,
                                     geometry_rows=model.info.rows(), title=f"{model.name} — Aerodynamic Report",
                                     notes=opt.notes, images=images, condition_rows=cond_rows, engine=engine)
            if opt.write_csv and self.polar is not None:
                export_polar_csv(self.polar, opt.path.with_suffix(".csv"))
            log.success("Report saved: %s", out)
            if opt.write_pdf:
                from ui.pdf_export import html_to_pdf

                def pdf_done(path: Optional[Path], error: str) -> None:
                    if path is not None:
                        log.success("PDF report saved: %s", path)
                        self.notify(f"PDF report saved: {path.name}", "success")
                    else:
                        log.warning(error)

                html_to_pdf(Path(out), Path(out).with_suffix(".pdf"), pdf_done)
            self.notify(f"Report saved: {Path(out).name}", "success")
        except Exception as exc:  # noqa: BLE001
            self._error("Report export failed", str(exc))

    def _report_sources(self) -> list:
        """Everything that can go into a combined report right now."""
        from ui import report_builder as rbu
        from core import report_book as rb

        src: list = []
        model = self.geometry_mgr.model
        if model is not None and self.result is not None:
            def tunnel() -> "rb.Section":
                k, c = self.result.kpis, self.result.conditions
                rows = [("Geometry", model.name), ("Engine", str(self.result.engine)),
                        ("Speed", f"{c.velocity_ms:.2f} m/s"), ("Angle of attack", f"{c.alpha_deg:.2f}°"),
                        ("Sideslip", f"{c.beta_deg:.2f}°"), ("Altitude", f"{c.altitude_m:.0f} m"),
                        ("Reynolds number", f"{k.reynolds:.3g}"), ("Mach number", f"{k.mach:.3f}"),
                        ("CL", f"{k.cl:+.4f}"), ("CD", f"{k.cd:.5f}"), ("CM", f"{k.cm:+.4f}"),
                        ("L/D", f"{k.l_over_d:.2f}"), ("Lift", f"{k.lift_n:,.1f} N"), ("Drag", f"{k.drag_n:,.1f} N")]
                rows += list(model.info.rows())
                previous = self.mode
                if previous != AppMode.CFD:
                    self._set_mode(AppMode.CFD)
                QApplication.processEvents()
                shot = self.cfd_view.save_screenshot(rbu.tmpdir() / "flow.png", target_width=1800)
                if previous != AppMode.CFD:
                    self._set_mode(previous)
                return rb.Section("Wind tunnel", rows=rows, images=[("3-D flow field", rbu.file_png(shot))])

            src.append(rbu.Source("tunnel", "Wind tunnel: result and 3-D flow", tunnel))
        if self.polar is not None:
            def polar() -> "rb.Section":
                import numpy as np

                d = rbu.tmpdir()
                imgs = []
                for name, plot in zip(("Lift curve", "Drag polar", "Efficiency", "Pitching moment"),
                                      self.polar_big.plots()):
                    imgs.append((name, rbu.file_png(export_plot_png(plot, d / f"{sanitize_filename(name)}.png"))))
                pl = self.polar
                j = int(np.nanargmax(pl.cl / np.where(np.abs(pl.cd) > 1e-12, pl.cd, np.nan)))
                rows = [("Geometry", pl.geometry_name), ("Engine", pl.engine), ("Reynolds number", f"{pl.reynolds:.3g}"),
                        ("CL max", f"{float(np.nanmax(pl.cl)):.3f} at {pl.alpha_deg[int(np.nanargmax(pl.cl))]:.1f}°"),
                        ("Best L/D", f"{pl.cl[j] / pl.cd[j]:.2f} at {pl.alpha_deg[j]:.1f}°")]
                return rb.Section("Polar", rows=rows, images=imgs)

            src.append(rbu.Source("polar", "Polar: lift, drag, efficiency, moment", polar))
        if self.mode == AppMode.LIVE or getattr(self.lab_view, "has_flow", False):
            src.append(rbu.Source("live", "Live Flow Lab (current view)",
                                  lambda: self._capture_mode(AppMode.LIVE, "Live Flow Lab"), checked=False))
        for attr, title in (("_supersonic", "Supersonic Lab"), ("_nozzle", "Rocket Nozzle Lab")):
            win = getattr(self, attr)
            if win is not None:
                src.append(rbu.Source(attr, title, lambda w=win, t=title, a=attr: self._capture_lab(a[1:], t, w)))
        for key, dlg in list(self._tools.items()):
            try:
                title = dlg.windowTitle().split(" — ")[0]
            except RuntimeError:
                continue
            if hasattr(dlg, "report_section"):          # the tool writes its own table and charts
                src.append(rbu.Source(key, title, dlg.report_section))
            else:
                src.append(rbu.Source(key, title, lambda d=dlg, t=title: rbu.capture_section(t, d)))
        return src

    def _capture_lab(self, key: str, title: str, win: Any):
        """A lab as shown: an embedded lab page is brought forward for the picture, then left again."""
        from ui import report_builder as rbu

        if self.stack.indexOf(win) < 0:
            return rbu.capture_section(title, win)
        before_lab, before_home, before_mode = self._lab_page, self._home_visible, self.mode
        running = bool(getattr(win.view, "running", False))
        self._present_lab(key, win)
        sec = rbu.capture_section(title, win)
        if before_lab is None:
            if before_home:
                self.show_home()
            else:
                self._set_mode(before_mode)
        elif before_lab != key:
            self._present_lab(before_lab, self._supersonic if before_lab == "supersonic" else self._nozzle)
        if not running and getattr(win.view, "running", False):
            win.pause()
        return sec

    def _capture_mode(self, mode: Any, title: str):
        from ui import report_builder as rbu

        previous = self.mode
        self._set_mode(mode)
        sec = rbu.capture_section(title, self)
        self._set_mode(previous)
        return sec

    def export_combined_report(self) -> None:
        from config.theme import PALETTE
        from ui.report_builder import build_report

        sources = self._report_sources()
        if not sources:
            self._status("Nothing to report yet: run a solve, or open a lab or a tool.")
            return
        model = self.geometry_mgr.model
        title = f"{model.name}: engineering report" if model is not None else "Engineering report"
        build_report(self, sources, title, self._default_name("_combined_report.html"), PALETTE.cyan,
                     lambda text, level: self.notify(text, level))

    def show_help(self, tab: str = "") -> None:
        """Help / shortcuts / about / system report."""
        HelpDialog(self, log_dir=get_paths().logs, tab=tab, openfoam=self._openfoam_summary()).exec()

    def _openfoam_summary(self) -> str:
        env = self.of_env
        if env.available:
            return f"OpenFOAM {env.version} ({env.mode.value})"
        return env.detail or "not detected"

    # =====================================================================
    # Recent files
    # =====================================================================
    _RECENT_MAX = 10

    def _recent_files(self) -> list[str]:
        try:
            v = self._settings().value("recent/files", [])
        except Exception:  # noqa: BLE001
            return []
        if isinstance(v, str):
            v = [v]
        return [str(p) for p in (v or []) if p]

    def _add_recent(self, path: str | Path) -> None:
        p = str(Path(path).resolve())
        items = [x for x in self._recent_files() if os.path.normcase(x) != os.path.normcase(p)]
        items.insert(0, p)
        self._settings().setValue("recent/files", items[:self._RECENT_MAX])

    def _fill_recent_menu(self) -> None:
        m = self.m_recent
        m.clear()
        files = self._recent_files()
        existing = [f for f in files if Path(f).is_file()]
        for i, f in enumerate(existing):
            act = m.addAction(f"&{(i + 1) % 10}  {Path(f).name}")
            act.setToolTip(f)
            act.setStatusTip(f)
            act.triggered.connect(lambda _c=False, p=f: self.open_project(p) if p.lower().endswith(".aeroflow")
                                  else self.load_file(p))
        if not existing:
            none = m.addAction("No recent files")
            none.setEnabled(False)
        m.addSeparator()
        clear = m.addAction("Clear list")
        clear.setEnabled(bool(files))
        clear.triggered.connect(lambda: self._settings().setValue("recent/files", []))

    # =====================================================================
    # Updates
    # =====================================================================
    def _auto_update_enabled(self) -> bool:
        v = self._settings().value("updates/auto", True)
        return v if isinstance(v, bool) else str(v).lower() not in ("false", "0")

    def _maybe_auto_check_updates(self) -> None:
        """At most one automatic check a day, in the background, only if enabled."""
        if not self._auto_update_enabled() or os.environ.get("AEROFLOW_NO_UPDATE_CHECK"):
            return
        try:
            last = float(self._settings().value("updates/last_check", 0.0) or 0.0)
        except (TypeError, ValueError):
            last = 0.0
        if time.time() - last < 24 * 3600:
            return
        self.check_for_updates(manual=False)

    def check_for_updates(self, manual: bool = True) -> None:
        if self._update_checker.busy:
            return
        self._update_manual = manual
        if manual:
            self._status("Checking for updates…")
        self._update_checker.start()

    def _on_update_result(self, info: Optional[ReleaseInfo], error: str) -> None:
        manual = self._update_manual
        if error:
            log.info("Update check: %s", error)
            if manual:
                QMessageBox.information(self, "Check for updates", f"Could not check for updates.\n\n{error}")
            return
        self._settings().setValue("updates/last_check", time.time())
        if info is None or not is_newer(info.version):
            self._latest_release = None
            self.sb_update.hide()
            if manual:
                QMessageBox.information(self, "Check for updates",
                                        f"You are running the latest version ({APP_NAME} {APP_VERSION}).")
            return
        self._latest_release = info
        self.sb_update.setText(f"⬆ Update {info.version} available")
        self.sb_update.show()
        log.info("A new version is available: %s (%s)", info.version, info.page_url)
        if manual:
            self._show_update_dialog()
        else:
            self.toasts.show(f"{APP_NAME} {info.version} is available — click the update button in the status bar.",
                             "info", 8.0)

    def _show_update_dialog(self) -> None:
        info = self._latest_release
        if info is None:
            return
        dlg = UpdateDialog(info, self)
        dlg.install_started.connect(lambda: QTimer.singleShot(300, self.close))
        dlg.exec()

    # =====================================================================
    # Status helpers
    # =====================================================================
    def _progress(self, fraction: float, message: str) -> None:
        self.sb_progress.show()
        self.sb_progress.setValue(int(fraction * 1000))
        self.sb_msg.setText(message)

    def _progress_done(self) -> None:
        # TaskManager removes a finished task *before* its on_finished callback runs, so the count here is
        # the number of tasks still running.
        if self.tasks.active_count == 0 and not self._recording:
            self.sb_progress.hide()
            self.sb_progress.setValue(0)

    def notify(self, text: str, level: str = "info") -> None:
        """Non-modal toast in the bottom-right corner (also mirrored to the status bar)."""
        self.sb_msg.setText(text)
        if not self._closing:
            self.toasts.show(text, level)

    def resizeEvent(self, event: Any) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.toasts.relayout()

    def _status(self, text: str) -> None:
        self.sb_msg.setText(text)

    def _show_fps(self, fps: float, source: AppMode) -> None:
        if self.mode == source:
            self.sb_fps.setText(f"{fps:5.1f} FPS")

    def _on_busy(self, busy: bool) -> None:
        if not busy and not self._recording:
            self.sb_progress.hide()

    def _error(self, title: str, message: str, modal: bool = True) -> None:
        """Report an error: always logged and shown in the status bar; a dialog only when ``modal`` and
        no other error dialog is already open (so repeated failures never stack dialogs)."""
        log.error("%s: %s", title, message)
        first = message.splitlines()[0] if message else ""
        self._status(f"{title}: {first}")
        if not modal or self._error_box_open:
            if not self._closing:
                self.toasts.show(f"{title}: {first}", "error")
            return
        if self._closing:
            return
        box = QMessageBox(QMessageBox.Icon.Warning, title, message.split("\n--- last output ---")[0], parent=self)
        if "--- last output ---" in message:
            box.setDetailedText(message.split("--- last output ---", 1)[1].strip())
        self._error_box_open = True
        try:
            box.exec()
        finally:
            self._error_box_open = False

    # =====================================================================
    # Qt events
    # =====================================================================
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        md = event.mimeData()
        if md.hasUrls() and any(Path(u.toLocalFile()).suffix.lower() in SUPPORTED_MESH_EXTENSIONS for u in md.urls()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if Path(path).suffix.lower() in SUPPORTED_MESH_EXTENSIONS:
                event.acceptProposedAction()
                self.load_file(path)
                return

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """Stop timers, kill workers / OpenFOAM, and close the VTK interactor before exit."""
        if self._recording:
            event.ignore()
            return
        self._closing = True
        log.info("Shutting down…")
        self._save_layout()
        if self._share is not None:
            self._share.stop()
        try:
            self.cfd_view.set_animation_paused(True)
            self.lab_view.shutdown()
            if self._supersonic is not None:
                self._supersonic.shutdown()
                self._supersonic.close()
            if self._nozzle is not None:
                self._nozzle.shutdown()
                self._nozzle.close()
            self.residual_chart.stop()
            self.tasks.shutdown(timeout_ms=5000)
        finally:
            self.cfd_view.shutdown()
        event.accept()
