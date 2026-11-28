"""Weight and balance: the loading sheet of an aircraft.

Each item has a mass and an arm (distance aft of the datum); the centre of gravity is Σ m x / Σ m, also shown as a
percentage of the mean aerodynamic chord: (x_cg - x_LEMAC) / MAC. The certified envelope is a polygon of
(CG, mass) points; a loading is legal when its point lies inside, and the CG travel as the fuel burns (the fuel
line) must stay inside too. Static margin = neutral point - CG (both in % MAC).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

KINDS = ("Empty aircraft", "Crew", "Passengers", "Baggage / cargo", "Fuel", "Equipment")


@dataclass
class Item:
    name: str
    mass: float            # kg (fuel: the full quantity)
    arm: float             # m aft of the datum
    kind: str = "Equipment"
    include: bool = True


@dataclass
class Aircraft:
    items: list[Item] = field(default_factory=list)
    lemac: float = 2.0     # m: leading edge of the MAC, aft of the datum
    mac: float = 1.5       # m
    mtow: float = 1150.0   # kg maximum take-off mass
    mlw: float = 1100.0    # kg maximum landing mass
    mzfm: float = 0.0      # kg maximum zero-fuel mass (0: none)
    neutral_point: float = 0.40    # fraction of the MAC (stick-fixed)
    envelope: list[tuple[float, float]] = field(default_factory=list)   # (CG % MAC, mass) around the polygon

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Aircraft":
        items = [Item(**i) for i in d.get("items", [])]
        env = [tuple(p) for p in d.get("envelope", [])]
        kw = {k: v for k, v in d.items() if k not in ("items", "envelope")}
        return cls(items, envelope=env, **kw)


@dataclass
class Loading:
    name: str
    mass: float
    x_cg: float            # m aft of the datum
    cg_mac: float          # % MAC
    inside: bool
    notes: list[str] = field(default_factory=list)
    static_margin: float = 0.0   # % MAC


def percent_mac(ac: Aircraft, x: float) -> float:
    return (x - ac.lemac) / max(ac.mac, 1e-9) * 100.0


def x_from_percent(ac: Aircraft, pct: float) -> float:
    return ac.lemac + pct / 100.0 * ac.mac


def inside(poly: list[tuple[float, float]], x: float, y: float) -> bool:
    """Point in polygon (ray casting); points on the edge count as inside."""
    if len(poly) < 3:
        return True
    n, ok = len(poly), False
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if _on_segment(x, y, x1, y1, x2, y2):
            return True                       # on a limit line counts as within the limits
        if (y1 > y) != (y2 > y):
            xc = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if xc > x:
                ok = not ok
    return ok


def _on_segment(x: float, y: float, x1: float, y1: float, x2: float, y2: float, tol: float = 1e-9) -> bool:
    dx, dy = x2 - x1, y2 - y1
    length2 = dx * dx + dy * dy
    if length2 == 0.0:
        return abs(x - x1) <= tol and abs(y - y1) <= tol
    t = ((x - x1) * dx + (y - y1) * dy) / length2
    if t < -tol or t > 1.0 + tol:
        return False
    px, py = x1 + t * dx, y1 + t * dy
    return abs(px - x) <= tol * max(1.0, abs(x)) and abs(py - y) <= tol * max(1.0, abs(y))


def load(ac: Aircraft, name: str, include: Optional[set[str]] = None, fuel_fraction: float = 1.0) -> Loading:
    """A loading: the items named in ``include`` (None: those ticked), fuel at ``fuel_fraction`` of its mass."""
    m = mx = 0.0
    for it in ac.items:
        on = it.include if include is None else (it.name in include or it.kind == "Empty aircraft")
        if not on:
            continue
        mass = it.mass * (fuel_fraction if it.kind == "Fuel" else 1.0)
        m += mass
        mx += mass * it.arm
    x = mx / m if m > 0 else 0.0
    pct = percent_mac(ac, x)
    ok = inside(ac.envelope, pct, m)
    notes = []
    if m > ac.mtow + 1e-9:
        notes.append(f"over the maximum take-off mass by {m - ac.mtow:.1f} kg")
    if not ok:
        notes.append("outside the CG envelope")
    fuel = sum(it.mass for it in ac.items if it.kind == "Fuel" and (include is None and it.include or
                                                                     include is not None and it.name in include))
    if ac.mzfm > 0 and m - fuel * fuel_fraction > ac.mzfm + 1e-9:
        notes.append("over the maximum zero-fuel mass")
    return Loading(name, m, x, pct, ok and m <= ac.mtow + 1e-9, notes, ac.neutral_point * 100.0 - pct)


def fuel_line(ac: Aircraft, include: Optional[set[str]] = None, steps: int = 21) -> tuple[np.ndarray, np.ndarray]:
    """(CG % MAC, mass) as the fuel burns from full to empty."""
    pts = [load(ac, "", include, f) for f in np.linspace(1.0, 0.0, steps)]
    return np.array([p.cg_mac for p in pts]), np.array([p.mass for p in pts])


def standard_cases(ac: Aircraft, reserve: float = 0.15) -> list[Loading]:
    """The loadings that usually bound the envelope."""
    by_kind = {k: [i.name for i in ac.items if i.kind == k] for k in KINDS}
    crew = by_kind["Crew"][:1]
    fuel = by_kind["Fuel"]
    all_payload = by_kind["Crew"] + by_kind["Passengers"] + by_kind["Baggage / cargo"] + by_kind["Equipment"]
    cases = [
        load(ac, "Empty aircraft", set(), 0.0),
        load(ac, "Pilot only, full fuel", set(crew + fuel), 1.0),
        load(ac, "Pilot only, reserve fuel", set(crew + fuel), reserve),
        load(ac, "Everything aboard, full fuel", set(all_payload + fuel), 1.0),
        load(ac, "Everything aboard, reserve fuel", set(all_payload + fuel), reserve),
        load(ac, "Front seats only, full fuel", set(crew + by_kind["Passengers"][:1] + fuel), 1.0),
    ]
    return cases


def max_fuel_for_mtow(ac: Aircraft, include: Optional[set[str]] = None) -> float:
    """Fuel fraction that brings the chosen loading to the MTOW (≤ 1)."""
    zero = load(ac, "", include, 0.0).mass
    full = load(ac, "", include, 1.0).mass
    if full <= ac.mtow or full <= zero:
        return 1.0
    return max(0.0, (ac.mtow - zero) / (full - zero))


def light_aircraft() -> Aircraft:
    """A four-seat light aircraft (generic, typical of the class) with a normal-category envelope."""
    items = [Item("Empty aircraft (with oil)", 765.0, 2.47, "Empty aircraft"),
             Item("Pilot", 85.0, 2.35, "Crew"),
             Item("Front passenger", 80.0, 2.35, "Passengers"),
             Item("Rear passenger left", 75.0, 3.30, "Passengers"),
             Item("Rear passenger right", 75.0, 3.30, "Passengers"),
             Item("Baggage", 25.0, 3.90, "Baggage / cargo"),
             Item("Fuel (200 L avgas)", 144.0, 2.43, "Fuel")]
    env = [(15.0, 650.0), (15.0, 880.0), (25.0, 1150.0), (36.5, 1150.0), (36.5, 650.0)]
    return Aircraft(items, lemac=2.10, mac=1.50, mtow=1150.0, mlw=1150.0, neutral_point=0.45, envelope=env)


__all__ = ["Aircraft", "Item", "KINDS", "Loading", "fuel_line", "inside", "light_aircraft", "load",
           "max_fuel_for_mtow", "percent_mac", "standard_cases", "x_from_percent"]
