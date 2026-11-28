"""Material and propellant libraries: browse the built-in entries, add and edit your own, and share them as files
(see :mod:`core.materials`)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPushButton, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from config.settings import APP_NAME, get_paths
from config.theme import PALETTE
from core import materials as mt

#: (field, header, factor from SI to the shown unit)
MATERIAL_COLS = (("name", "Name", None), ("category", "Category", None), ("density", "ρ (kg/m³)", 1.0),
                 ("youngs_modulus", "E (GPa)", 1e-9), ("yield_strength", "Yield (MPa)", 1e-6),
                 ("ultimate_strength", "Ultimate (MPa)", 1e-6), ("conductivity", "k (W/m·K)", 1.0),
                 ("heat_capacity", "cp (J/kg·K)", 1.0), ("max_temperature", "T max (K)", 1.0),
                 ("emissivity", "ε", 1.0), ("heat_of_ablation", "H abl (MJ/kg)", 1e-6),
                 ("max_heat_flux", "q max (W/cm²)", 1e-4), ("notes", "Notes", None))
PROPELLANT_COLS = (("name", "Name", None), ("kind", "Kind", None), ("oxidiser", "Oxidiser", None),
                   ("fuel", "Fuel", None), ("mixture_ratio", "O/F", 1.0), ("density", "ρ bulk (kg/m³)", 1.0),
                   ("chamber_temperature", "Tc (K)", 1.0), ("molar_mass", "M (kg/kmol)", 1.0), ("gamma", "γ", 1.0),
                   ("isp_vacuum", "Isp vac (s)", 1.0), ("notes", "Notes", None))


class _LibraryTab(QWidget):
    def __init__(self, kind: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.kind = kind
        self.cols = MATERIAL_COLS if kind == "materials" else PROPELLANT_COLS
        self.cls = mt.Material if kind == "materials" else mt.PropellantEntry
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter by name, category or note…")
        self.filter.textChanged.connect(self._apply_filter)
        self.table = QTableWidget(0, len(self.cols))
        self.table.setHorizontalHeaderLabels([c[1] for c in self.cols])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(len(self.cols) - 1, QHeaderView.ResizeMode.Stretch)
        btns = QHBoxLayout()
        for text, fn, tip in (("Add", self._add, "A new entry of your own"),
                              ("Duplicate", self._duplicate, "Copy the selected entry to edit it"),
                              ("Delete", self._delete, "Delete your selected entries (built-ins stay)"),
                              ("Import…", self._import, "Merge a library file someone shared with you"),
                              ("Export…", self._export, "Write the selected entries (or all of yours) to a file")):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            btns.addWidget(b)
        btns.addStretch(1)
        self.status = QLabel("")
        self.status.setProperty("role", "muted")
        lay = QVBoxLayout(self)
        lay.addWidget(self.filter)
        lay.addWidget(self.table, 1)
        lay.addLayout(btns)
        lay.addWidget(self.status)
        self.entries: list = []
        self._loading = False
        self.table.itemChanged.connect(self._edited)
        self.reload()

    def reload(self) -> None:
        self.entries = mt.materials() if self.kind == "materials" else mt.propellants()
        self._loading = True
        self.table.setRowCount(0)
        for e in self.entries:
            self._append(e)
        self._loading = False
        self._apply_filter(self.filter.text())
        mine = sum(1 for e in self.entries if not e.builtin)
        self.status.setText(f"{len(self.entries)} entries, {mine} of them yours (grey: built-in, read-only - "
                            "Duplicate one to change it). Yours are saved as you edit.")

    def _append(self, e) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        for c, (attr, _h, fac) in enumerate(self.cols):
            v = getattr(e, attr)
            text = f"{v * fac:.6g}" if fac is not None else str(v)
            it = QTableWidgetItem(text)
            if e.builtin:
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                it.setForeground(QColor(PALETTE.text_muted))
            self.table.setItem(r, c, it)

    def _apply_filter(self, text: str) -> None:
        t = text.lower().strip()
        for r, e in enumerate(self.entries):
            hay = " ".join(str(getattr(e, a)) for a, _h, f in self.cols if f is None).lower()
            self.table.setRowHidden(r, bool(t) and t not in hay)

    def _row_entry(self, r: int):
        kw = {}
        for c, (attr, _h, fac) in enumerate(self.cols):
            text = self.table.item(r, c).text() if self.table.item(r, c) else ""
            if fac is None:
                kw[attr] = text
            else:
                try:
                    kw[attr] = float(text.replace(",", ".")) / fac
                except ValueError:
                    kw[attr] = getattr(self.entries[r], attr)
        return replace(self.entries[r], **kw)

    def _edited(self, item: QTableWidgetItem) -> None:
        if self._loading:
            return
        r = item.row()
        if self.entries[r].builtin:
            return
        self.entries[r] = self._row_entry(r)
        self._save()

    def _save(self) -> None:
        mt.save_user(self.kind, [e for e in self.entries if not e.builtin])

    def _selected_rows(self) -> list[int]:
        return sorted({i.row() for i in self.table.selectedIndexes()})

    def _add(self) -> None:
        base = self.cls("New entry")
        self.entries.append(base)
        self._save()
        self.reload()
        self.table.selectRow(self.table.rowCount() - 1)

    def _duplicate(self) -> None:
        rows = self._selected_rows()
        if not rows:
            return
        src = self.entries[rows[0]]
        names = {e.name for e in self.entries}
        name, k = f"{src.name} (copy)", 2
        while name in names:
            name, k = f"{src.name} (copy {k})", k + 1
        self.entries.append(replace(src, name=name, builtin=False))
        self._save()
        self.reload()
        self.table.selectRow(self.table.rowCount() - 1)

    def _delete(self) -> None:
        rows = set(self._selected_rows())
        self.entries = [e for i, e in enumerate(self.entries) if i not in rows or e.builtin]
        self._save()
        self.reload()

    def _import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import a library", str(get_paths().root), "Library (*.json)")
        if path:
            new = mt.import_file(self.kind, Path(path))
            self.reload()
            self.status.setText(f"Imported {len(new)} entries from {Path(path).name}.")

    def _export(self) -> None:
        rows = self._selected_rows()
        chosen = [self.entries[r] for r in rows] if rows else [e for e in self.entries if not e.builtin]
        if not chosen:
            self.status.setText("Select the entries to export (or add some of your own first).")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export library", str(get_paths().exports / f"{self.kind}.json"),
                                              "Library (*.json)")
        if path:
            mt.export_file(self.kind, chosen, Path(path))
            self.status.setText(f"Exported {len(chosen)} entries to {Path(path).name}.")


class LibraryDialog(QDialog):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Material and propellant libraries — {APP_NAME}")
        self.resize(1200, 640)
        self.tabs = QTabWidget()
        self.materials = _LibraryTab("materials")
        self.propellants = _LibraryTab("propellants")
        self.tabs.addTab(self.materials, "Materials")
        self.tabs.addTab(self.propellants, "Propellants")
        note = QLabel("Ablators are offered in the entry tool's heat-shield sizing; metals and composites as tank "
                      "materials in the Nozzle Lab's Cycle tab; your propellants in the Nozzle Lab's propellant list "
                      "(the next time the lab opens). Typical handbook values - check the data sheet of your grade.")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        root = QVBoxLayout(self)
        root.addWidget(self.tabs, 1)
        root.addWidget(note)


__all__ = ["LibraryDialog"]
