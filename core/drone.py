"""Multicopter / eVTOL sizing: hover power, endurance, range and the battery that maximises them.

Hover (momentum theory with a figure of merit): P = W^1.5 / (FM √(2 ρ A)) / η, A the total disc area of the
N rotors and η the motor-and-controller efficiency. Forward flight: induced power from Glauert's level-flight
momentum relation, profile power growing with (1 + 4.65 μ²) and the body's parasite power ½ ρ V³ CdA.
Endurance and range come from the usable battery energy; sweeping the battery mass shows the classic optimum
(more battery adds energy but also weight, and hover power grows as W^1.5). The motor speed in hover follows
from a static thrust coefficient CT ≈ 0.11, its Kv from the pack voltage (80 % of the no-load speed).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

G = 9.80665


@dataclass(frozen=True)
class Drone:
    empty_mass: float = 1.2              # kg: frame, motors, electronics (without battery and payload)
    payload: float = 0.5
    battery_mass: float = 0.8
    specific_energy: float = 180.0       # Wh/kg (pack)
    usable_fraction: float = 0.8
    rotors: int = 4
    prop_diameter: float = 0.254         # m (10 in)
    figure_of_merit: float = 0.65
    efficiency: float = 0.80             # motor x ESC
    cda: float = 0.04                    # m², body drag area
    cells: int = 4                       # Li-ion / LiPo cells in series (3.7 V nominal)
    tip_speed_ref: float = 150.0         # m/s, for the profile-power growth with μ

    @property
    def mass(self) -> float:
        return self.empty_mass + self.payload + self.battery_mass

    @property
    def disc_area(self) -> float:
        return self.rotors * math.pi * 0.25 * self.prop_diameter ** 2

    def energy_j(self) -> float:
        return self.battery_mass * self.specific_energy * 3600.0 * self.usable_fraction


@dataclass
class DroneResult:
    mass: float
    hover_power: float                   # W electrical
    hover_minutes: float
    disc_loading: float                  # N/m²
    hover_rpm: float
    motor_kv: float
    best_range_speed: float              # m/s
    range_km: float
    best_endurance_battery: float        # kg (battery mass that maximises hover time)


def hover_power(d: Drone, rho: float = 1.225) -> float:
    w = d.mass * G
    return w ** 1.5 / (d.figure_of_merit * math.sqrt(2.0 * rho * d.disc_area)) / d.efficiency


def power_curve(d: Drone, rho: float = 1.225, v_max: float = 30.0, n: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Electrical power (W) against forward speed (m/s)."""
    w = d.mass * G
    vh = math.sqrt(w / (2.0 * rho * d.disc_area))
    v = np.linspace(0.0, v_max, n)
    vi = np.sqrt(np.maximum((-v ** 2 + np.sqrt(v ** 4 + 4.0 * vh ** 4)) / 2.0, 0.0))
    p_ideal = w * vh
    p_profile = p_ideal * (1.0 / d.figure_of_merit - 1.0) * (1.0 + 4.65 * (v / d.tip_speed_ref) ** 2)
    p = (1.15 * w * vi + p_profile + 0.5 * rho * v ** 3 * d.cda) / d.efficiency
    return v, p


def analyse(d: Drone, rho: float = 1.225) -> DroneResult:
    p_h = hover_power(d, rho)
    v, p = power_curve(d, rho)
    k = int(np.argmax(np.where(v > 0.5, v / p, 0.0)))
    e = d.energy_j()
    thrust = d.mass * G / d.rotors
    n_rev = math.sqrt(thrust / (0.11 * rho * d.prop_diameter ** 4))
    rpm = n_rev * 60.0
    kv = rpm / (0.8 * 3.7 * d.cells)
    masses, minutes = endurance_vs_battery(d, rho)
    return DroneResult(d.mass, p_h, e / p_h / 60.0, d.mass * G / d.disc_area, rpm, kv, float(v[k]),
                       float(e / p[k] * v[k] / 1e3), float(masses[int(np.argmax(minutes))]))


def endurance_vs_battery(d: Drone, rho: float = 1.225, n: int = 80) -> tuple[np.ndarray, np.ndarray]:
    masses = np.linspace(0.05, 4.0 * (d.empty_mass + d.payload), n)
    minutes = []
    for m in masses:
        dd = Drone(**{**d.__dict__, "battery_mass": float(m)})
        minutes.append(dd.energy_j() / hover_power(dd, rho) / 60.0)
    return masses, np.array(minutes)
