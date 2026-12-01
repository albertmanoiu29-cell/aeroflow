"""Ready-to-run project templates: a geometry in the wind tunnel, flight conditions and the tool windows that fit
the design, pre-filled with realistic numbers.

Each template gives a geometry (a parametric aircraft, a preset or a body), the flow conditions and
``tools`` = {tool key: saved inputs} in the format the main window keeps for its tool windows
(:mod:`ui.state_io`); the tools open with those inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class Template:
    title: str
    description: str
    geometry: Optional[dict]               # {"builder": "aircraft", ...kwargs}, {"preset": name} or None (tools only)
    conditions: dict                       # alpha, speed (m/s), altitude (m)
    tools: dict[str, dict] = field(default_factory=dict)


TEMPLATES: dict[str, Template] = {
    "light_aircraft": Template(
        "Light aircraft (Cessna-class four-seater)",
        "High-wing single-engine tourer: 1,100 kg, 11 m span, cruise 60 m/s at 1,500 m. Opens the stability table "
        "and the wing-loads tool with its numbers.",
        {"builder": "aircraft", "fuselage_length": 8.3, "fuselage_diameter": 1.2, "wing_code": "2412", "span": 11.0,
         "root_chord": 1.63, "taper": 0.69, "dihedral_deg": 1.7, "wing_x": 0.27, "wing_z": 0.9, "htail_span": 3.4,
         "htail_chord": 0.95, "vtail_height": 1.45, "vtail_chord": 1.15},
        {"alpha": 2.0, "speed": 60.0, "altitude": 1500.0},
        {"stability": {"spins": {"mass": 1100, "v": 60, "alt": 1.5, "s": 16.2, "b": 11.0, "mac": 1.5, "dihedral": 1.7,
                                 "sm": 0.12, "sh": 2.0, "lh": 4.6, "sv": 1.1, "lv": 4.8}},
         "aeroelastic": {"spins": {"mass": 1100, "n": 3.8, "v": 60, "span": 11.0, "c": 1.63, "taper": 0.69}}}),
    "glider": Template(
        "Sailplane (18 m class)",
        "Competition glider: 450 kg, 10.5 m² wing, best L/D around 50. Opens the sailplane-performance tool.",
        {"preset": "glider"},
        {"alpha": 3.0, "speed": 28.0, "altitude": 1000.0},
        {"glider": {"spins": {"mass": 450, "s": 10.5, "b": 18.0, "cd0": 0.0085, "e": 0.95, "mc": 2.0}}}),
    "model_rocket": Template(
        "Model rocket",
        "A slender body of revolution at Mach 0.3 for its drag and stability; opens the aerodynamic-heating tool "
        "for the boost phase. Use the Nozzle Lab and the Mission planner for the motor and the flight.",
        {"preset": "sphere", "tail": 6.0},
        {"alpha": 0.0, "speed": 100.0, "altitude": 0.0},
        {"heating": {"spins": {"mach": 0.9, "alt": 0.5, "x": 0.3, "len": 1.0, "rn": 0.02}}}),
    "drone": Template(
        "Quadcopter drone",
        "A 2.5 kg camera quad with 10-inch propellers and a 4S battery; opens the drone sizing and the propeller "
        "noise tools (the wind tunnel keeps its current model).",
        None,
        {"alpha": 0.0, "speed": 10.0, "altitude": 100.0},
        {"drone": {"spins": {"empty": 1.2, "payload": 0.5, "batt": 0.8, "rotors": 4, "dia": 0.254, "cells": 4}},
         "noise": {"spins": {"d": 0.254, "b": 2, "pd": 0.45, "rpm": 6300, "v": 0, "dist": 10}}}),
    "wind_turbine": Template(
        "Wind turbine (2 MW, 80 m rotor)",
        "A three-bladed utility turbine at a 7.5 m/s site; opens the wind-turbine tool (the wind tunnel keeps its "
        "current model).",
        None,
        {"alpha": 0.0, "speed": 10.0, "altitude": 0.0},
        {"windturbine": {"spins": {"d": 80, "b": 3, "tsr": 7, "rated": 2000, "mean": 7.5}}}),
}


def geometry_model(t: Template) -> Any:
    """The template's geometry as a GeometryModel (None for a tools-only template)."""
    if t.geometry is None:
        return None
    from config.settings import GeometryPreset
    from core.geometry_manager import build_parametric_aircraft, build_preset

    g = dict(t.geometry)
    if g.pop("builder", None) == "aircraft":
        return build_parametric_aircraft(**g)
    name = g.get("preset", "")
    preset = next(p for p in GeometryPreset if p.name.lower() == name or p.value.lower() == name)
    return build_preset(preset, tail_ratio=float(g.get("tail", 0.0)))
