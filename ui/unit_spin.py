"""Number inputs that show and accept the chosen unit system while the program keeps working in SI.

:class:`UnitSpinBox` is a ``QDoubleSpinBox`` whose ``value()``, ``setValue()``, ranges and steps stay in the code's
unit (the ``suffix`` it was made with, e.g. "m/s", "kg", "bar"); what is displayed and typed is converted by
:func:`config.units.spin_conversion`. Every live input follows a change of the unit system at once.
"""

from __future__ import annotations

import math
import weakref

from PySide6.QtWidgets import QDoubleSpinBox

from config import units

_LIVE: "weakref.WeakSet[UnitSpinBox]" = weakref.WeakSet()


def _on_system_changed(_name: str) -> None:
    for sp in list(_LIVE):
        try:
            sp.refresh_units()
        except RuntimeError:              # the C++ object is gone
            _LIVE.discard(sp)


units.add_listener(_on_system_changed)


class UnitSpinBox(QDoubleSpinBox):
    def __init__(self, code_suffix: str, parent=None) -> None:
        super().__init__(parent)
        self._code_suffix = code_suffix.strip()
        self._f = 1.0
        self._lo, self._hi = 0.0, 99.99
        self._step = 1.0
        self._dec = 2
        _LIVE.add(self)

    # -- the code's view (SI / the original unit) ------------------------------------------------------
    _exact = None            # the exact value in the code's unit (the display is rounded)

    def value(self) -> float:  # noqa: D102
        shown = super().value()
        ex = self._exact
        if ex is not None:
            tol = 0.51 * 10.0 ** (-self._shown_decimals())
            if abs(round(ex * self._f, self._shown_decimals()) - shown) <= tol:
                return ex                      # unchanged by the user: no rounding drift
        self._exact = shown / self._f
        return self._exact

    def setValue(self, v: float) -> None:  # noqa: N802, D102
        v = min(max(float(v), self._lo), self._hi)
        self._exact = v
        super().setValue(v * self._f)

    def setRange(self, lo: float, hi: float) -> None:  # noqa: N802, D102
        self._lo, self._hi = float(lo), float(hi)
        super().setRange(self._lo * self._f, self._hi * self._f)

    def setMinimum(self, lo: float) -> None:  # noqa: N802, D102
        self.setRange(lo, self._hi)

    def setMaximum(self, hi: float) -> None:  # noqa: N802, D102
        self.setRange(self._lo, hi)

    def minimum(self) -> float:  # noqa: D102
        return self._lo

    def maximum(self) -> float:  # noqa: D102
        return self._hi

    def setSingleStep(self, s: float) -> None:  # noqa: N802, D102
        self._step = float(s)
        super().setSingleStep(self._step * self._f)

    def singleStep(self) -> float:  # noqa: N802, D102
        return self._step

    def setDecimals(self, d: int) -> None:  # noqa: N802, D102
        self._dec = int(d)
        super().setDecimals(self._shown_decimals())

    def setSuffix(self, s: str) -> None:  # noqa: N802, D102
        self._code_suffix = s.strip()
        self.refresh_units()

    def code_suffix(self) -> str:
        return self._code_suffix

    # -- display ---------------------------------------------------------------------------------------
    def _shown_decimals(self) -> int:
        extra = max(0, math.ceil(-math.log10(self._f))) if 0 < self._f < 1 else 0
        return min(self._dec + extra, 8)

    def refresh_units(self) -> None:
        v = self.value()
        f, shown = units.spin_conversion(self._code_suffix, max(abs(self._hi), abs(self._lo)))
        blocked = self.blockSignals(True)
        try:
            self._f = f
            super().setDecimals(self._shown_decimals())
            super().setRange(self._lo * f, self._hi * f)
            super().setSingleStep(self._step * f)
            super().setSuffix(f" {shown}" if shown else "")
            super().setValue(v * f)
        finally:
            self.blockSignals(blocked)


def make_spin(lo: float, hi: float, val: float, dec: int, suffix: str, step: float, tip: str = "") -> QDoubleSpinBox:
    """The standard number input of the tools: unit-aware when ``suffix`` is an SI unit it can convert."""
    if units.spin_conversion(suffix, max(abs(lo), abs(hi)))[1] != suffix or suffix.strip() in units._SUFFIX:
        sp: QDoubleSpinBox = UnitSpinBox(suffix)
        sp.setDecimals(dec)
        sp.setRange(lo, hi)
        sp.setSingleStep(step)
        sp.refresh_units()
    else:
        sp = QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(dec)
        sp.setSingleStep(step)
        if suffix:
            sp.setSuffix(" " + suffix)
    sp.setValue(val)
    sp.setKeyboardTracking(False)
    if tip:
        sp.setToolTip(tip)
    return sp


__all__ = ["UnitSpinBox", "make_spin"]
