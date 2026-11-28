"""Material and propellant libraries: built-in entries plus your own, saved as JSON in the data folder and
exchangeable as files (export a selection, import someone else's).

Materials feed the heat-shield sizing of the entry tool (ablators), the tank masses of the feed-cycle analysis
(metals and composites) and scripts; propellants appear in the Rocket Nozzle Lab's propellant list.
Property values are typical room-temperature handbook figures (MMPDS, ASM, NASA TPSX); check the data sheet of
the exact grade before relying on a margin.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Optional

MATERIAL_CATEGORIES = ("Metal", "Composite", "Wood", "Ablator", "Insulator", "Refractory")
PROPELLANT_KINDS = ("Bipropellant", "Monopropellant", "Solid", "Hybrid", "Cold gas")


@dataclass
class Material:
    name: str
    category: str = "Metal"
    density: float = 2700.0              # kg/m³
    youngs_modulus: float = 70e9         # Pa
    yield_strength: float = 250e6        # Pa (composites: design strength)
    ultimate_strength: float = 300e6     # Pa
    conductivity: float = 150.0          # W/(m K)
    heat_capacity: float = 900.0         # J/(kg K)
    max_temperature: float = 450.0       # K, useful service limit
    emissivity: float = 0.8
    heat_of_ablation: float = 0.0        # J/kg (ablators)
    max_heat_flux: float = 0.0           # W/m² rating (ablators, tiles)
    notes: str = ""
    builtin: bool = False

    @property
    def specific_strength(self) -> float:
        """Yield strength / density, kN·m/kg."""
        return self.yield_strength / self.density / 1e3

    @property
    def specific_stiffness(self) -> float:
        """Young's modulus / density, MN·m/kg."""
        return self.youngs_modulus / self.density / 1e6


@dataclass
class PropellantEntry:
    name: str
    kind: str = "Bipropellant"
    oxidiser: str = ""
    fuel: str = ""
    mixture_ratio: float = 0.0           # O/F (0: not applicable)
    density: float = 1000.0              # kg/m³ bulk (biprop: at the mixture ratio)
    chamber_temperature: float = 3000.0  # K
    molar_mass: float = 22.0             # kg/kmol of the exhaust
    gamma: float = 1.22
    isp_vacuum: float = 0.0              # s, reference (ε ≈ 40-80), informational
    notes: str = ""
    builtin: bool = False

    def gas(self):
        from core.nozzle import Gas

        return Gas(self.gamma, self.molar_mass, self.chamber_temperature)


def _m(name, cat, rho, e, sy, su, k, cp, tmax, eps=0.8, hab=0.0, qmax=0.0, notes=""):
    return Material(name, cat, rho, e * 1e9, sy * 1e6, su * 1e6, k, cp, tmax, eps, hab * 1e6, qmax * 1e4, notes, True)


BUILTIN_MATERIALS = [
    _m("Aluminium 2024-T3", "Metal", 2780, 73.1, 345, 483, 121, 875, 420, 0.1, notes="fuselage skins, damage tolerant"),
    _m("Aluminium 7075-T6", "Metal", 2810, 71.7, 503, 572, 130, 960, 400, 0.1, notes="wing spars, fittings"),
    _m("Aluminium 2219-T87", "Metal", 2840, 73.1, 393, 476, 121, 864, 450, 0.1, notes="cryogenic tanks, weldable"),
    _m("Aluminium-lithium 2195", "Metal", 2710, 76.0, 490, 560, 88, 900, 420, 0.1,
       notes="launcher tanks (Space Shuttle light-weight tank, Falcon 9)"),
    _m("Titanium Ti-6Al-4V", "Metal", 4430, 113.8, 880, 950, 6.7, 526, 670, 0.3, notes="hot structure, fasteners"),
    _m("Steel 4130 (normalised)", "Metal", 7850, 205, 435, 670, 42.7, 477, 650, 0.3, notes="welded tube frames"),
    _m("Stainless 301 full hard", "Metal", 7880, 193, 965, 1275, 16.2, 500, 1100, 0.3,
       notes="balloon tanks; stronger at cryogenic temperature"),
    _m("Stainless 304L", "Metal", 8000, 193, 170, 485, 16.2, 500, 1150, 0.3, notes="cryogenic plumbing, tanks"),
    _m("Inconel 718", "Metal", 8190, 200, 1034, 1240, 11.4, 435, 970, 0.4, notes="turbines, hot gas manifolds"),
    _m("Copper alloy GRCop-42", "Metal", 8790, 115, 210, 330, 320, 385, 1000, 0.2,
       notes="regeneratively cooled combustion-chamber liners"),
    _m("Niobium C-103", "Refractory", 8860, 90, 300, 420, 42, 270, 1650, 0.6,
       notes="radiation-cooled nozzle extensions (silicide coated)"),
    _m("Carbon/epoxy, quasi-isotropic", "Composite", 1580, 55, 450, 600, 5.0, 1100, 390, 0.85,
       notes="design values for a quasi-isotropic laminate; much more along the fibres"),
    _m("Glass/epoxy, quasi-isotropic", "Composite", 1900, 20, 200, 300, 0.4, 950, 390, 0.85,
       notes="fairings, radomes, sailplanes"),
    _m("Sitka spruce", "Wood", 430, 11.0, 40, 70, 0.11, 1700, 350, 0.9, notes="wooden spars (along the grain)"),
    _m("Balsa", "Wood", 160, 3.4, 12, 15, 0.05, 2900, 350, 0.9, notes="models, sandwich cores"),
    _m("PICA", "Ablator", 270, 0.1, 1, 1, 0.25, 1600, 3000, 0.9, 30, 1500,
       notes="phenolic-impregnated carbon ablator (Stardust, MSL, Dragon's PICA-X)"),
    _m("Avcoat", "Ablator", 513, 0.1, 1, 1, 0.40, 1500, 3000, 0.9, 35, 1000, notes="Apollo and Orion heat shields"),
    _m("SLA-561V", "Ablator", 256, 0.05, 0.5, 0.5, 0.06, 1200, 2000, 0.85, 17, 120,
       notes="Mars entry heat shields (Viking to Phoenix)"),
    _m("Carbon phenolic", "Ablator", 1450, 15, 50, 80, 1.2, 1300, 3500, 0.85, 50, 30000,
       notes="extreme heating: Galileo probe, re-entry vehicles, nozzle throats"),
    _m("Reinforced carbon-carbon", "Refractory", 1600, 70, 100, 150, 6.0, 1400, 1900, 0.85,
       notes="Space Shuttle nose and leading edges (oxidation-protected)"),
    _m("Silica tile LI-900", "Insulator", 144, 0.2, 0.2, 0.3, 0.05, 630, 1530, 0.85, qmax=60,
       notes="reusable surface insulation (Shuttle black/white tiles)"),
    _m("Cork (P50)", "Insulator", 480, 0.05, 1, 1, 0.09, 1900, 800, 0.85, 8, 50,
       notes="low-heat ablative insulation on launchers"),
]


def _p(name, kind, ox, fu, of, rho, tc, m, g, isp, notes=""):
    return PropellantEntry(name, kind, ox, fu, of, rho, tc, m, g, isp, notes, True)


BUILTIN_PROPELLANTS = [
    _p("LOX / RP-1 (kerosene)", "Bipropellant", "LOX", "RP-1", 2.6, 1030, 3650, 22.5, 1.22, 338, "Merlin, RD-180"),
    _p("LOX / LH2 (hydrogen)", "Bipropellant", "LOX", "LH2", 6.0, 360, 3400, 13.4, 1.21, 452, "RS-25, Vulcain, RL10"),
    _p("LOX / CH4 (methane)", "Bipropellant", "LOX", "CH4", 3.4, 830, 3550, 21.5, 1.21, 363, "Raptor, BE-4"),
    _p("N2O4 / MMH (hypergolic)", "Bipropellant", "N2O4", "MMH", 1.65, 1190, 3300, 21.5, 1.23, 320,
       "storable spacecraft engines"),
    _p("N2O4 / UDMH (hypergolic)", "Bipropellant", "N2O4", "UDMH", 2.6, 1180, 3400, 23.0, 1.23, 318,
       "storable launchers (Proton, Long March)"),
    _p("APCP solid (AP / Al / HTPB)", "Solid", "AP", "Al + HTPB", 0.0, 1770, 3300, 25.0, 1.20, 285,
       "composite solid rocket motor"),
    _p("Hydrazine (mono)", "Monopropellant", "", "N2H4", 0.0, 1004, 1200, 13.0, 1.28, 230, "attitude thrusters"),
    _p("Hydrogen peroxide 90 % (mono)", "Monopropellant", "", "H2O2", 0.0, 1390, 1020, 22.0, 1.26, 160,
       "catalyst bed thrusters"),
    _p("Paraffin / N2O (hybrid)", "Hybrid", "N2O", "Paraffin", 7.0, 820, 3200, 26.2, 1.23, 280,
       "liquefying hybrid fuel"),
    _p("Cold gas: nitrogen", "Cold gas", "", "N2", 0.0, 280, 300, 28.01, 1.40, 73, "cold-gas thrusters"),
]


# -- the user libraries -----------------------------------------------------------------------------------------
def _path(kind: str) -> Path:
    from config.settings import get_paths

    return get_paths().root / ("materials.json" if kind == "materials" else "propellants.json")


def _from(cls, d: dict):
    known = {f.name for f in fields(cls)}
    obj = cls(**{k: v for k, v in d.items() if k in known})
    obj.builtin = False
    return obj


def load_user(kind: str, path: Optional[Path] = None) -> list:
    p = path or _path(kind)
    cls = Material if kind == "materials" else PropellantEntry
    try:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    rows = data.get(kind, data) if isinstance(data, dict) else data
    out = []
    for d in rows if isinstance(rows, list) else []:
        try:
            out.append(_from(cls, d))
        except TypeError:
            continue
    return out


def save_user(kind: str, entries: list, path: Optional[Path] = None) -> Path:
    p = Path(path or _path(kind))
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = [{k: v for k, v in asdict(e).items() if k != "builtin"} for e in entries if not e.builtin]
    p.write_text(json.dumps({"format": "aeroflow-library", "version": 1, kind: rows}, indent=2), encoding="utf-8")
    return p


def materials() -> list[Material]:
    """Built-ins followed by yours (yours replace a built-in of the same name)."""
    mine = load_user("materials")
    names = {m.name for m in mine}
    return [m for m in BUILTIN_MATERIALS if m.name not in names] + mine


def propellants() -> list[PropellantEntry]:
    mine = load_user("propellants")
    names = {p.name for p in mine}
    return [p for p in BUILTIN_PROPELLANTS if p.name not in names] + mine


def import_file(kind: str, path: Path) -> list:
    """Merge a shared library file into yours (same names are replaced); returns what was imported."""
    new = load_user(kind, path)
    mine = {e.name: e for e in load_user(kind)}
    for e in new:
        mine[e.name] = e
    save_user(kind, list(mine.values()))
    return new


def export_file(kind: str, entries: list, path: Path) -> Path:
    """Write entries (built-ins included if chosen) to a file others can import."""
    p = Path(path)
    rows = [{k: v for k, v in asdict(e).items() if k != "builtin"} for e in entries]
    p.write_text(json.dumps({"format": "aeroflow-library", "version": 1, kind: rows}, indent=2), encoding="utf-8")
    return p


def find_material(name: str) -> Optional[Material]:
    return next((m for m in materials() if m.name == name), None)


def ablators() -> list[Material]:
    return [m for m in materials() if m.category == "Ablator" and m.heat_of_ablation > 0]


def tank_materials() -> list[Material]:
    return [m for m in materials() if m.category in ("Metal", "Composite")]


def register_user_propellants() -> int:
    """Add your propellants to the Nozzle Lab's list (core.nozzle.PROPELLANTS); returns how many."""
    from core import nozzle as nz

    n = 0
    for p in load_user("propellants"):
        if p.name not in nz.PROPELLANTS:
            nz.PROPELLANTS[p.name] = nz.Propellant(p.name, p.gamma, p.molar_mass, p.chamber_temperature,
                                                   p.notes or "your propellant library")
            n += 1
    return n


__all__ = ["BUILTIN_MATERIALS", "BUILTIN_PROPELLANTS", "MATERIAL_CATEGORIES", "Material", "PROPELLANT_KINDS",
           "PropellantEntry", "ablators", "export_file", "find_material", "import_file", "load_user", "materials",
           "propellants", "register_user_propellants", "save_user", "tank_materials"]
