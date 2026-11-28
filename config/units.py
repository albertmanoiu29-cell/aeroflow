"""Display units. All computation stays in SI; only what the user sees and types is converted.

Systems:

* ``SI`` - metres, m/s, kg, N, Pa;
* ``Imperial`` - aviation practice: knots, feet, pounds, lbf, psi / psf, slug/ft³;
* ``Mixed`` - the usual aviation mix: speed in knots and altitude in feet, everything else SI;
* ``Custom`` - SI or imperial chosen per quantity (speed, altitude, length, mass, force, pressure, area, …).

Number inputs everywhere (see :mod:`ui.unit_spin`) convert through :func:`spin_conversion`, keyed by the SI unit
the code works in (its suffix); the main window's panel and HUD use :func:`scale` / :func:`unit` / :func:`fmt`.
"""

from __future__ import annotations

from typing import Callable

SYSTEMS = ("SI", "Imperial", "Mixed", "Custom")

#: Quantities a Custom system chooses individually, with a short description.
CATEGORIES = {
    "speed": "Speed (m/s or knots; ft/s for rocket speeds)",
    "altitude": "Altitude (m or ft)",
    "length": "Lengths (m, mm, km or ft, in, nmi)",
    "mass": "Mass (kg, t or lb)",
    "force": "Force and thrust (N, kN or lbf)",
    "pressure": "Pressure and stress (Pa, bar, MPa or psf, psi)",
    "area": "Area and volume (m², m³ or ft², ft³)",
    "density": "Density and loading (kg/m³, N/m² or lb/ft³, lb/ft²)",
    "power": "Power (kW or hp)",
    "temperature": "Temperature differences (K or °F)",
}

_MIXED = {"speed": "Imperial", "altitude": "Imperial"}

# quantity -> (scale, unit) per side for the panel and HUD: display = SI value * scale
_TABLE: dict[str, dict[str, tuple[float, str]]] = {
    "speed": {"SI": (1.0, "m/s"), "Imperial": (1.0 / 0.514444, "kt")},
    "altitude": {"SI": (1.0, "m"), "Imperial": (1.0 / 0.3048, "ft")},
    "temp_delta": {"SI": (1.0, "K"), "Imperial": (1.8, "°F")},
    "force": {"SI": (1.0, "N"), "Imperial": (1.0 / 4.448222, "lbf")},
    "density": {"SI": (1.0, "kg/m³"), "Imperial": (1.0 / 515.379, "slug/ft³")},
    "pressure": {"SI": (1.0, "Pa"), "Imperial": (1.0 / 47.880259, "psf")},
    "length": {"SI": (1.0, "m"), "Imperial": (1.0 / 0.3048, "ft")},
}
_TABLE_CATEGORY = {"speed": "speed", "altitude": "altitude", "temp_delta": "temperature", "force": "force",
                   "density": "density", "pressure": "pressure", "length": "length"}

#: code suffix -> (category, imperial factor, imperial suffix); display = code value × factor
_SUFFIX: dict[str, tuple[str, float, str]] = {
    "m/s": ("speed", 1.0 / 0.514444, "kt"),
    "m": ("length", 1.0 / 0.3048, "ft"),
    "km": ("length", 1.0 / 1.852, "nmi"),
    "mm": ("length", 1.0 / 25.4, "in"),
    "kg": ("mass", 2.204623, "lb"),
    "t": ("mass", 2.204623, "klb"),
    "N": ("force", 1.0 / 4.448222, "lbf"),
    "kN": ("force", 1.0 / 4.448222, "klbf"),
    "Pa": ("pressure", 1.0 / 6894.757, "psi"),
    "bar": ("pressure", 14.50377, "psi"),
    "MPa": ("pressure", 145.0377, "psi"),
    "m²": ("area", 10.76391, "ft²"),
    "m³": ("area", 35.31467, "ft³"),
    "kg/m³": ("density", 0.06242796, "lb/ft³"),
    "N/m²": ("density", 1.0 / 47.880259, "lb/ft²"),
    "kg/s": ("mass", 2.204623, "lb/s"),
    "kW": ("power", 1.341022, "hp"),
}

_system = "SI"
_custom: dict[str, str] = {}
_listeners: list[Callable[[str], None]] = []


def system() -> str:
    return _system


def set_system(name: str, custom: dict | None = None) -> None:
    global _system, _custom
    name = name if name in SYSTEMS else "SI"
    if custom is not None:
        _custom = {k: v for k, v in custom.items() if k in CATEGORIES and v in ("SI", "Imperial")}
    _system = name
    for fn in list(_listeners):
        fn(name)


def custom_choices() -> dict[str, str]:
    return {k: _custom.get(k, "SI") for k in CATEGORIES}


def add_listener(fn: Callable[[str], None]) -> None:
    if fn not in _listeners:
        _listeners.append(fn)


def remove_listener(fn: Callable[[str], None]) -> None:
    if fn in _listeners:
        _listeners.remove(fn)


def side(category: str) -> str:
    """'SI' or 'Imperial' for a category in the current system."""
    if _system == "Imperial":
        return "Imperial"
    if _system == "Mixed":
        return _MIXED.get(category, "SI")
    if _system == "Custom":
        return _custom.get(category, "SI")
    return "SI"


def is_si(category: str = "") -> bool:
    return side(category) == "SI" if category else _system == "SI"


def scale(quantity: str) -> float:
    return _TABLE[quantity][side(_TABLE_CATEGORY[quantity])][0]


def unit(quantity: str) -> str:
    return _TABLE[quantity][side(_TABLE_CATEGORY[quantity])][1]


def fmt(value_si: float, quantity: str, decimals: int = 1) -> str:
    """``"12.3 kt"`` - an SI value shown in the current system."""
    return f"{value_si * scale(quantity):,.{decimals}f} {unit(quantity)}"


def spin_conversion(suffix: str, maximum: float = 0.0) -> tuple[float, str]:
    """(factor, shown suffix) for a number input whose code works in ``suffix``; display = value × factor.

    Inputs in metres up to more than 2000 m are altitudes (feet in the Mixed system); speeds above 1500 m/s are
    rocket speeds (ft/s rather than knots)."""
    entry = _SUFFIX.get(suffix.strip())
    if entry is None:
        return 1.0, suffix
    cat, factor, imp = entry
    if suffix.strip() == "m" and maximum > 2000.0:
        cat = "altitude"
    if side(cat) == "SI":
        return 1.0, suffix
    if suffix.strip() == "m/s" and maximum > 1500.0:
        return 1.0 / 0.3048, "ft/s"
    return factor, imp


def fmt_value(value: float, suffix: str, decimals: int = 1) -> str:
    """A value in the code's ``suffix`` unit shown in the current system: ``fmt_value(5000, 'm') -> '16,404 ft'``."""
    f, shown = spin_conversion(suffix, abs(value))
    return f"{value * f:,.{decimals}f} {shown}"
