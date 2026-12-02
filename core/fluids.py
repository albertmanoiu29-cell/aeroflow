"""Fluids for every solver: air (the standard atmosphere), liquids and other gases, with properties that change
with temperature, plus your own fluids saved in the data folder.

* **Liquids** use tables at 1 atm (density, dynamic viscosity, speed of sound, vapour pressure) interpolated in
  temperature; viscosity is interpolated in log space (it falls roughly exponentially with temperature).
* **Gases** are ideal gases: ρ = p / (R T), Sutherland viscosity, a = √(γ R T).
* **Your fluids** have constant properties (JSON file in the data folder; add them in Tools ▸ Fluids).

The solvers read a fluid through :func:`state`, which returns an :class:`config.settings.AtmosphereState`, so the
Instant engine, the labs and OpenFOAM all see the same density, viscosity and speed of sound. Property values are
handbook figures (CRC, Engineering Toolbox, NIST REFPROP for the refrigerants), good to a few per cent.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

AIR = "Air"
LIQUID, GAS = "liquid", "gas"


@dataclass
class Fluid:
    name: str
    kind: str                                        # "liquid" or "gas"
    note: str = ""
    # liquids: tables against temperature (°C)
    t_c: list = field(default_factory=list)
    rho: list = field(default_factory=list)          # kg/m³
    mu: list = field(default_factory=list)           # Pa s
    a: list = field(default_factory=list)            # m/s
    pv: list = field(default_factory=list)           # vapour pressure, Pa
    # gases: ideal-gas constants
    r_gas: float = 287.05                            # J/(kg K)
    gamma: float = 1.4
    mu_ref: float = 1.716e-5                         # Sutherland: μ = μref (T/Tref)^1.5 (Tref + S)/(T + S)
    t_ref: float = 273.15
    sutherland: float = 110.4
    user: bool = False

    def properties(self, temp_k: float, pressure_pa: float = 101325.0) -> tuple[float, float, float, float]:
        """(density, dynamic viscosity, speed of sound, vapour pressure) at this temperature and pressure."""
        if self.kind == GAS:
            t = max(temp_k, 1.0)
            mu = self.mu_ref * (t / self.t_ref) ** 1.5 * (self.t_ref + self.sutherland) / (t + self.sutherland)
            return pressure_pa / (self.r_gas * t), mu, math.sqrt(self.gamma * self.r_gas * t), 0.0
        tc = temp_k - 273.15
        x = np.asarray(self.t_c, float)
        rho = float(np.interp(tc, x, self.rho))
        mu = float(np.exp(np.interp(tc, x, np.log(self.mu))))
        a = float(np.interp(tc, x, self.a)) if self.a else 1400.0
        pv = float(np.exp(np.interp(tc, x, np.log(np.maximum(self.pv, 1e-6))))) if self.pv else 0.0
        return rho, mu, a, pv

    @property
    def range_c(self) -> tuple[float, float]:
        return (min(self.t_c), max(self.t_c)) if self.t_c else (-100.0, 500.0)


def _liq(name, note, t, rho, mu_mpas, a, pv_kpa) -> Fluid:
    return Fluid(name, LIQUID, note, list(t), list(rho), [m * 1e-3 for m in mu_mpas], list(a), [p * 1e3 for p in pv_kpa])


BUILT_IN: dict[str, Fluid] = {f.name: f for f in (
    _liq("Water", "Fresh water", (0, 10, 20, 40, 60, 80, 100),
         (999.8, 999.7, 998.2, 992.2, 983.2, 971.8, 958.4), (1.792, 1.306, 1.002, 0.653, 0.467, 0.355, 0.282),
         (1402, 1447, 1482, 1529, 1551, 1555, 1543), (0.611, 1.228, 2.339, 7.384, 19.95, 47.41, 101.3)),
    _liq("Sea water", "Salinity 35 g/kg", (0, 10, 20, 30, 40),
         (1028.1, 1026.9, 1024.8, 1021.7, 1018.4), (1.88, 1.39, 1.08, 0.87, 0.71),
         (1449, 1490, 1521, 1545, 1563), (0.60, 1.20, 2.29, 4.14, 7.20)),
    _liq("Engine oil (SAE 30)", "Mineral, viscosity grade SAE 30", (0, 20, 40, 60, 80, 100),
         (893, 880, 867, 855, 842, 830), (1500, 290, 88, 35, 17, 9.7), (1500, 1450, 1400, 1350, 1300, 1250),
         (0.001, 0.001, 0.002, 0.005, 0.01, 0.02)),
    _liq("Hydraulic oil (ISO VG 46)", "Mineral hydraulic fluid", (0, 20, 40, 60, 80, 100),
         (883, 871, 858, 846, 834, 822), (500, 120, 40, 18, 9.5, 5.9), (1480, 1420, 1370, 1320, 1270, 1220),
         (0.001, 0.001, 0.002, 0.004, 0.008, 0.015)),
    _liq("Petrol (gasoline)", "Summer grade; vapour pressure varies with the blend", (-20, 0, 20, 40),
         (775, 757, 740, 722), (0.85, 0.71, 0.60, 0.50), (1350, 1300, 1250, 1180), (12, 25, 45, 75)),
    _liq("Diesel", "EN 590", (-10, 0, 20, 40, 60, 80), (853, 846, 832, 818, 804, 790), (9.0, 6.4, 4.0, 2.6, 1.9, 1.4),
         (1450, 1420, 1380, 1320, 1260, 1200), (0.03, 0.05, 0.1, 0.3, 0.8, 2.0)),
    _liq("Kerosene (Jet A-1)", "Aviation turbine fuel", (-40, -20, 0, 20, 40, 60),
         (840, 826, 812, 799, 785, 771), (5.2, 3.3, 2.2, 1.6, 1.2, 0.95), (1460, 1410, 1360, 1320, 1270, 1220),
         (0.05, 0.15, 0.35, 0.7, 1.6, 3.4)),
    _liq("Ethylene glycol 50 %", "Coolant, 50 % by volume in water", (-20, 0, 20, 40, 60, 80, 100),
         (1092, 1084, 1075, 1064, 1052, 1039, 1025), (20.0, 8.0, 3.8, 2.2, 1.4, 0.95, 0.70),
         (1700, 1690, 1660, 1630, 1600, 1560, 1520), (0.12, 0.40, 1.5, 4.5, 11.8, 27.5, 58.0)),
    _liq("Glycerol", "Pure glycerine (very viscous)", (0, 20, 40, 60, 80, 100),
         (1273, 1261, 1249, 1236, 1223, 1210), (12070, 1412, 284, 81, 32, 14.8), (1950, 1923, 1895, 1870, 1840, 1810),
         (0.001, 0.001, 0.002, 0.005, 0.02, 0.05)),
    _liq("Refrigerant R-134a (liquid)", "Saturated liquid", (-20, 0, 20, 40, 60),
         (1359, 1295, 1225, 1147, 1053), (0.348, 0.267, 0.207, 0.161, 0.124), (790, 640, 530, 420, 320),
         (133, 293, 572, 1017, 1682)),
    _liq("Liquid nitrogen", "Saturated near 1 atm", (-210, -200, -196, -190),
         (868, 829, 807, 780), (0.29, 0.18, 0.16, 0.13), (1030, 900, 860, 800), (13, 53, 101, 186)),
    Fluid("Hydrogen", GAS, "Ideal gas", r_gas=4124.2, gamma=1.41, mu_ref=8.41e-6, t_ref=273.15, sutherland=72.0),
    Fluid("Helium", GAS, "Ideal gas", r_gas=2077.1, gamma=1.66, mu_ref=1.87e-5, t_ref=273.15, sutherland=79.4),
    Fluid("Nitrogen", GAS, "Ideal gas", r_gas=296.8, gamma=1.40, mu_ref=1.663e-5, t_ref=273.15, sutherland=107.0),
    Fluid("Carbon dioxide", GAS, "Ideal gas (below ~1 MPa)", r_gas=188.9, gamma=1.29, mu_ref=1.37e-5, t_ref=273.15,
          sutherland=222.0),
    Fluid("Natural gas (methane)", GAS, "Ideal gas", r_gas=518.3, gamma=1.31, mu_ref=1.03e-5, t_ref=273.15,
          sutherland=198.0),
    Fluid("Steam", GAS, "Superheated, ideal-gas approximation (keep above saturation)", r_gas=461.5, gamma=1.33,
          mu_ref=1.20e-5, t_ref=373.15, sutherland=1064.0),
)}


def _user_file() -> Path:
    from config.settings import get_paths

    return get_paths().root / "fluids.json"


def user_fluids() -> dict[str, Fluid]:
    try:
        data = json.loads(_user_file().read_text(encoding="utf-8"))
        return {d["name"]: Fluid(**{**d, "user": True}) for d in data}
    except (OSError, ValueError, TypeError, KeyError):
        return {}


def save_user_fluids(items: list[Fluid]) -> None:
    _user_file().write_text(json.dumps([asdict(f) for f in items], indent=1), encoding="utf-8")


def constant_fluid(name: str, rho: float, mu: float, a: float = 1400.0, pv: float = 0.0, kind: str = LIQUID) -> Fluid:
    """A user fluid with temperature-independent properties."""
    return Fluid(name, kind, "Your fluid (constant properties)", [-273.0, 1000.0], [rho, rho], [mu, mu], [a, a],
                 [max(pv, 1e-6)] * 2, user=True)


def all_fluids() -> dict[str, Optional[Fluid]]:
    """Every fluid by name; ``Air`` maps to None (the standard atmosphere)."""
    out: dict[str, Optional[Fluid]] = {AIR: None}
    out.update(BUILT_IN)
    out.update(user_fluids())
    return out


def get(name: str) -> Optional[Fluid]:
    if not name or name == AIR:
        return None
    f = all_fluids().get(name)
    if f is None:
        raise KeyError(f"Unknown fluid {name!r}")
    return f


def state(name: str, altitude_m: float = 0.0, temperature_offset_k: float = 0.0):
    """The fluid's state for the solvers. Air: the standard atmosphere at this altitude (+ offset). Gases: the
    atmosphere's pressure and temperature. Liquids: the atmosphere's pressure at the surface and a temperature of
    15 °C + offset."""
    from config.settings import AtmosphereState, isa_atmosphere

    atm = isa_atmosphere(altitude_m, temperature_offset_k)
    f = get(name)
    if f is None:
        return atm
    t = atm.temperature_k if f.kind == GAS else 288.15 + temperature_offset_k
    rho, mu, a, _pv = f.properties(t, atm.pressure_pa)
    return AtmosphereState(atm.altitude_m, t, atm.pressure_pa, rho, a, mu)


def vapour_pressure(name: str, temp_k: float) -> float:
    f = get(name)
    return 0.0 if f is None or f.kind == GAS else f.properties(temp_k)[3]


def cavitation_number(name: str, speed: float, altitude_m: float = 0.0, temperature_offset_k: float = 0.0) -> float:
    """σ = (p − p_vapour) / (½ ρ V²); the flow cavitates where the pressure coefficient falls below −σ. Infinite
    for gases."""
    f = get(name)
    if f is None or f.kind == GAS or speed <= 0:
        return math.inf
    st = state(name, altitude_m, temperature_offset_k)
    return (st.pressure_pa - vapour_pressure(name, st.temperature_k)) / (0.5 * st.density * speed * speed)
