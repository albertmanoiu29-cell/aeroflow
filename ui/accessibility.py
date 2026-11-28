"""Accessibility helpers: names for screen readers, and keyboard movement between the main regions of a window.

* :func:`name_controls` gives every input the text of its label (form rows and ``labeled_row`` rows) as its
  accessible name, and icon-only buttons their tooltip, so screen readers (Narrator, NVDA) announce them.
* :func:`cycle_regions` moves the keyboard focus to the next (or previous) region - F6 / Shift+F6, the usual Windows
  convention - landing on its first control.
"""

from __future__ import annotations

from typing import Iterable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractButton, QFormLayout, QHBoxLayout, QLabel, QLayout, QWidget,
)


def _clean(text: str) -> str:
    return text.replace("&", "").rstrip(":").strip()


def name_controls(root: QWidget) -> int:
    """Set accessible names from labels and tooltips; returns how many controls were named."""
    n = 0
    for lay in root.findChildren(QLayout):
        if isinstance(lay, QFormLayout):
            for r in range(lay.rowCount()):
                lab = lay.itemAt(r, QFormLayout.ItemRole.LabelRole)
                fld = lay.itemAt(r, QFormLayout.ItemRole.FieldRole)
                if lab is None or fld is None:
                    continue
                lw, fw = lab.widget(), fld.widget()
                if isinstance(lw, QLabel) and fw is not None and lw.text().strip():
                    n += _name(fw, lw.text())
                    lw.setBuddy(fw)
        elif isinstance(lay, QHBoxLayout) and lay.count() == 2:           # labeled_row: label + widget
            a, b = lay.itemAt(0).widget(), lay.itemAt(1).widget()
            if isinstance(a, QLabel) and b is not None and not isinstance(b, QLabel) and a.text().strip():
                n += _name(b, a.text())
    for btn in root.findChildren(QAbstractButton):
        if not btn.accessibleName() and not btn.text().strip() and btn.toolTip():
            btn.setAccessibleName(_clean(btn.toolTip().split("\n")[0])[:80])
            n += 1
    return n


def _name(w: QWidget, text: str) -> int:
    if w.accessibleName():
        return 0
    w.setAccessibleName(_clean(text))
    if w.toolTip() and not w.accessibleDescription():
        w.setAccessibleDescription(w.toolTip())
    return 1


def _focusable(w: QWidget) -> bool:
    return (w.isVisible() and w.isEnabled() and bool(w.focusPolicy() & Qt.FocusPolicy.TabFocus))


def first_focusable(region: QWidget) -> QWidget | None:
    """The first real control in ``region`` (buttons, inputs, lists), else anything that takes the focus."""
    from PySide6.QtWidgets import (
        QAbstractItemView, QAbstractSlider, QAbstractSpinBox, QComboBox, QLineEdit, QPlainTextEdit, QTabBar,
        QTextEdit,
    )

    controls = (QAbstractButton, QAbstractSpinBox, QComboBox, QLineEdit, QAbstractSlider, QAbstractItemView,
                QTabBar, QPlainTextEdit, QTextEdit)
    children = [w for w in region.findChildren(QWidget) if _focusable(w)]
    for w in ([region] if _focusable(region) and isinstance(region, controls) else []) + children:
        if isinstance(w, controls):
            return w
    if _focusable(region):
        return region
    return children[0] if children else None


def cycle_regions(regions: Iterable[QWidget], backwards: bool = False) -> QWidget | None:
    """Focus the first control of the region after the one holding the focus (F6)."""
    from PySide6.QtWidgets import QApplication

    regs = [r for r in regions if r is not None and r.isVisible()]
    if not regs:
        return None
    cur = QApplication.focusWidget()
    idx = -1
    for k, r in enumerate(regs):
        if cur is not None and (cur is r or r.isAncestorOf(cur)):
            idx = k
            break
    order = range(1, len(regs) + 1)
    for step in order:
        k = (idx + (-step if backwards else step)) % len(regs)
        target = first_focusable(regs[k])
        if target is not None:
            target.setFocus(Qt.FocusReason.TabFocusReason)
            return target
    return None


__all__ = ["cycle_regions", "first_focusable", "name_controls"]
