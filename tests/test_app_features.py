"""Checks for the 2.3 program features that are not physics: sharing, scripting, libraries, units, portable mode."""

from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path

import pytest

from core.share_server import ShareServer


def test_share_server_serves_only_chosen_files(tmp_path: Path) -> None:
    ok = tmp_path / "report.html"
    ok.write_text("<h1>ok</h1>", encoding="utf-8")
    secret = tmp_path / "secret.txt"
    secret.write_text("no", encoding="utf-8")
    s = ShareServer("Test")
    s.set_files([ok])
    s.start(host="127.0.0.1")
    try:
        base = s.local_url()
        assert b"report.html" in urllib.request.urlopen(base, timeout=5).read()
        assert urllib.request.urlopen(base + "report.html", timeout=5).read() == b"<h1>ok</h1>"
        for bad in ("secret.txt", "../secret.txt", "..%2Fsecret.txt"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(base + bad, timeout=5)
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"http://127.0.0.1:{s.port}/not-the-token/report.html", timeout=5)
        old = base
        s.new_token()
        with pytest.raises(urllib.error.HTTPError):                 # a new link invalidates the old one
            urllib.request.urlopen(old + "report.html", timeout=5)
    finally:
        s.stop()
    assert not s.running


def test_script_console_runs_code_and_reports_errors() -> None:
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from ui.script_console import ScriptConsole

    class FakeWindow:
        pass

    con = ScriptConsole(FakeWindow())
    assert con.execute("x = 6 * 7\nprint('x is', x)")
    assert con.execute("x + 1") and con.ns["_"] == 43
    assert not con.execute("1 / 0")
    text = con.out.toPlainText()
    assert "x is 42" in text and "43" in text and "ZeroDivisionError" in text and "script_console" not in text
    assert con.execute("r = unsteady.flutter(unsteady.TypicalSection()); print(round(r.flutter_speed, 2))")
    assert "2.18" in con.out.toPlainText()
    assert "af.solve" in con.api.help()
    con.close()
    del app


def test_material_and_propellant_libraries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core import materials as mt
    from core import nozzle as nz

    monkeypatch.setattr(mt, "_path", lambda kind: tmp_path / f"{kind}.json")
    assert any(m.name == "PICA" for m in mt.ablators()) and all(m.builtin for m in mt.materials())
    mine = mt.Material("My ablator", "Ablator", 300.0, heat_of_ablation=20e6, max_heat_flux=5e6)
    mt.save_user("materials", [mine])
    assert mt.find_material("My ablator") is not None and not mt.find_material("My ablator").builtin
    assert any(m.name == "My ablator" for m in mt.ablators())
    # a user entry with a built-in's name replaces it
    mt.save_user("materials", [mine, mt.Material("PICA", "Ablator", 999.0, heat_of_ablation=1e6)])
    assert mt.find_material("PICA").density == 999.0
    # export / import round trip
    out = mt.export_file("materials", [mine], tmp_path / "share.json")
    mt.save_user("materials", [])
    assert [m.name for m in mt.import_file("materials", out)] == ["My ablator"]
    assert mt.find_material("My ablator").density == 300.0
    # propellants reach the nozzle lab's list
    mt.save_user("propellants", [mt.PropellantEntry("Test prop", gamma=1.25, molar_mass=20.0,
                                                    chamber_temperature=3100.0)])
    try:
        assert mt.register_user_propellants() == 1 and nz.PROPELLANTS["Test prop"].gamma == 1.25
    finally:
        nz.PROPELLANTS.pop("Test prop", None)
    (tmp_path / "materials.json").write_text("{ broken", encoding="utf-8")
    assert mt.load_user("materials") == []                                 # a damaged file is ignored


def test_unit_systems_and_spin_boxes() -> None:
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from config import units
    from ui.unit_spin import UnitSpinBox, make_spin

    try:
        speed = make_spin(0, 400, 60, 1, "m/s", 5)
        alt = make_spin(0, 15000, 1000, 0, "m", 100)
        span = make_spin(0.5, 200, 10, 2, "m", 0.5)
        ang = make_spin(-10, 10, 2, 1, "°", 1)
        assert isinstance(speed, UnitSpinBox) and not isinstance(ang, UnitSpinBox)
        units.set_system("Imperial")
        assert speed.text().endswith("kt") and alt.text().endswith("ft") and span.text().endswith("ft")
        units.set_system("Mixed")                       # knots and feet for altitude, metres for lengths
        assert speed.text().endswith("kt") and alt.text().endswith("ft") and span.text().endswith("m")
        for s in ("SI", "Imperial", "Mixed", "Custom") * 3:
            units.set_system(s)
        assert (speed.value(), alt.value(), span.value()) == (60.0, 1000.0, 10.0)     # no rounding drift
        units.set_system("Imperial")
        speed.lineEdit().setText("200 kt")
        speed.interpretText()
        assert speed.value() == pytest.approx(200 * 0.514444, rel=1e-4)
        units.set_system("Custom", {"mass": "Imperial"})
        assert units.spin_conversion("kg")[1] == "lb" and units.spin_conversion("m/s")[1] == "m/s"
        assert units.spin_conversion("m/s", 8000.0) == (1.0, "m/s")
        units.set_system("Imperial")
        assert units.spin_conversion("m/s", 8000.0)[1] == "ft/s"                # rocket speeds in ft/s
        assert units.fmt_value(1000.0, "m", 0) == "3,281 ft"
    finally:
        units.set_system("SI", {})
    del app


def test_chart_annotations() -> None:
    import pyqtgraph as pg
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from visualization import annotations
    from visualization.telemetry_charts import _style_plot

    pw = pg.PlotWidget()
    _style_plot(pw, "x", "y")                             # every styled chart gets the note menu
    assert getattr(pw, "_aeroflow_notes_enabled", False)
    pw.plot([0, 1, 2], [0, 1, 4])
    annotations.add_note(pw, 1.0, 1.0, "here")
    annotations.add_note(pw, 2.0, 4.0, "and here", arrow=True)
    assert annotations.count(pw) == 2
    annotations.clear(pw)
    assert annotations.count(pw) == 0
    del app


def test_window_recorder_writes_title_card_and_frames(tmp_path: Path) -> None:
    import time

    from PySide6.QtWidgets import QApplication, QLabel

    app = QApplication.instance() or QApplication([])
    from visualization.animation import WindowRecorder, title_card

    card = title_card(320, 180, "Title", "sub")
    assert card.shape == (180, 320, 3) and card.max() > 100           # text drawn on the dark card
    lbl = QLabel("recording")
    lbl.resize(200, 100)
    lbl.show()
    out = tmp_path / "clip.mp4"                                       # (GIF merges identical frames)
    rec = WindowRecorder(lbl, out, seconds=0.5, fps=10, title="T", card_seconds=0.5)
    done = []
    rec.finished.connect(lambda p, e: done.append((p, e)))
    rec.start()
    t0 = time.time()
    while not done and time.time() - t0 < 20:
        app.processEvents()
    assert done and done[0][0] == out and done[0][1] == ""
    import imageio.v3 as iio

    frames = iio.imread(out, index=None)
    assert len(frames) >= 5 + 5                                       # 0.5 s of card + 0.5 s of recording
    lbl.close()


def test_accessibility_palettes_and_text_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    from config import theme

    base = theme.Palette()
    cvd = theme._with_access(base, False, theme.COLOUR_VISION_MODES[1])
    assert (cvd.success, cvd.danger, cvd.indigo) == ("#2EC49A", "#E69F00", "#CC79A7")      # Okabe-Ito family
    hc = theme._with_access(base, False, theme.COLOUR_VISION_MODES[2])
    assert hc.text == "#FFFFFF" and hc.bg == "#000000"
    assert theme._with_access(base, False, theme.COLOUR_VISION_MODES[0]) == base
    monkeypatch.setitem(theme.ACCESS, "text_scale", 1.5)
    monkeypatch.setitem(theme.ACCESS, "focus_ring", True)
    qss = theme._accessible_qss("QLabel { font-size: 12px; } QWidget { font-size: 10px; }")
    assert "font-size: 18px" in qss and "font-size: 15px" in qss and "QTabBar:focus" in qss


def test_accessible_names_from_labels() -> None:
    from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QFormLayout, QPushButton, QWidget

    app = QApplication.instance() or QApplication([])
    from ui.accessibility import first_focusable, name_controls
    from ui.cfd_panel import labeled_row

    w = QWidget()
    form = QFormLayout(w)
    a, b, c = QDoubleSpinBox(), QDoubleSpinBox(), QPushButton()
    c.setToolTip("Reset the view")
    form.addRow("Speed:", a)
    form.addRow(labeled_row("Altitude", b))
    form.addRow(c)
    assert name_controls(w) == 3
    assert (a.accessibleName(), b.accessibleName(), c.accessibleName()) == ("Speed", "Altitude", "Reset the view")
    w.show()
    assert first_focusable(w) is a
    w.close()
    del app


def test_portable_mode_keeps_data_beside_the_program(monkeypatch: pytest.MonkeyPatch) -> None:
    from config import portable, settings

    portable.is_portable.cache_clear()
    monkeypatch.setenv("AEROFLOW_PORTABLE", "1")
    try:
        assert portable.is_portable()
        assert settings._user_data_root() == portable.app_root() / "data"
    finally:
        monkeypatch.setenv("AEROFLOW_PORTABLE", "0")
        portable.is_portable.cache_clear()
    assert not portable.is_portable()
    portable.is_portable.cache_clear()
