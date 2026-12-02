"""Pipe and duct systems: steady flow through networks of pipes, fittings, valves and pumps, the pump's operating
point, and the transient when a pump is switched on or off.

* **Friction**: Darcy-Weisbach h = f (L/D) V²/2g with f = 64/Re (laminar, Re < 2300), Swamee-Jain's explicit form
  of Colebrook-White (Re > 4000) and a linear blend between; **minor losses** h = K V²/2g (bends, valves, entries,
  exits, filters, heat exchangers).
* **Pumps**: a quadratic curve H = H0 (n/n0)² − k Q² (affinity laws for the speed), efficiency around the best
  point, shaft power ρ g Q H / η and the NPSH margin at the inlet. A pump that is **off** stands as a resistance
  (its stopped impeller, K ≈ 10) unless it has a non-return valve, which then closes against back-flow.
* **Networks**: nodes with an elevation and either a fixed head (a reservoir or an open end) or a flow demand;
  elements join two nodes. The heads and flows solve the energy equation along every element and continuity at
  every free node (Newton, :func:`scipy.optimize.root`).
* **Start-up / shut-down**: the rigid-column equation (L/gA) dQ/dt = H_pump(Q, n(t)) − ΔH_static − losses(Q) for a
  series system with the pump speed ramping over a chosen time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import brentq, root

G = 9.80665

#: loss coefficients for common fittings (Crane TP-410 / Idelchik typical values)
FITTINGS: dict[str, float] = {
    "Bend 90° (long radius)": 0.3, "Bend 90° (short)": 0.75, "Bend 45°": 0.2, "Tee (branch)": 1.0,
    "Tee (straight)": 0.4, "Pipe entry (sharp)": 0.5, "Pipe entry (rounded)": 0.05, "Exit into tank": 1.0,
    "Gate valve (open)": 0.17, "Globe valve (open)": 6.0, "Ball valve (open)": 0.05, "Butterfly valve (open)": 0.3,
    "Check valve (swing)": 2.0, "Filter / strainer": 2.5, "Heat exchanger": 5.0, "Sudden contraction 2:1": 0.35,
    "Sudden expansion 1:2": 0.56,
}


def friction_factor(re: float, rel_roughness: float) -> float:
    """Darcy friction factor (laminar, transitional blend, Swamee-Jain)."""
    re = max(re, 1e-9)
    lam = 64.0 / re
    if re < 2300.0:
        return lam
    turb = 0.25 / math.log10(rel_roughness / 3.7 + 5.74 / max(re, 4000.0) ** 0.9) ** 2
    if re > 4000.0:
        return turb
    w = (re - 2300.0) / 1700.0
    return (1.0 - w) * 64.0 / 2300.0 + w * turb


@dataclass
class Pipe:
    length: float                        # m
    diameter: float                      # m
    roughness: float = 0.045e-3          # m (commercial steel; PVC 1.5 µm, cast iron 0.26 mm)
    k_minor: float = 0.0                 # sum of fitting K values on this pipe

    @property
    def area(self) -> float:
        return math.pi * 0.25 * self.diameter ** 2

    def head_loss(self, q: float, rho: float, mu: float) -> float:
        """Signed head loss (m) for flow q (m³/s) in the element's direction."""
        v = abs(q) / self.area
        re = rho * v * self.diameter / mu
        f = friction_factor(re, self.roughness / self.diameter)
        return math.copysign((f * self.length / self.diameter + self.k_minor) * v * v / (2 * G), q)


@dataclass
class Pump:
    shutoff_head: float = 30.0           # m at zero flow, nominal speed
    k: float = 2.0e4                     # H = H0 − k Q² (s²/m⁵)
    best_flow: float = 0.025             # m³/s at nominal speed
    best_efficiency: float = 0.75
    npsh_required: float = 3.0           # m at the best flow
    speed: float = 1.0                   # n / n_nominal
    on: bool = True
    check_valve: bool = True
    diameter: float = 0.1                # connecting pipe (for the stopped-impeller loss)
    k_stopped: float = 10.0

    def head(self, q: float, speed: Optional[float] = None) -> float:
        n = self.speed if speed is None else speed
        return self.shutoff_head * n * n - self.k * q * abs(q)

    def efficiency(self, q: float) -> float:
        qb = self.best_flow * max(self.speed, 1e-6)
        return max(self.best_efficiency * (1.0 - (q / qb - 1.0) ** 2), 0.02)

    def head_gain(self, q: float) -> float:
        """Head added in the flow direction (negative = a loss)."""
        if self.on:
            return self.head(q)
        area = math.pi * 0.25 * self.diameter ** 2
        return -math.copysign(self.k_stopped * (q / area) ** 2 / (2 * G), q)


@dataclass
class Node:
    elevation: float = 0.0               # m
    head: Optional[float] = None         # fixed total head (reservoir surface / open end), m; None = free node
    demand: float = 0.0                  # m³/s leaving the network here (free nodes)


@dataclass
class Element:
    a: int                               # node indices (positive flow a -> b)
    b: int
    part: object                         # Pipe or Pump
    name: str = ""


@dataclass
class NetworkResult:
    flows: np.ndarray                    # m³/s per element
    heads: np.ndarray                    # m per node
    converged: bool
    message: str = ""


def solve_network(nodes: list[Node], elements: list[Element], rho: float = 998.2, mu: float = 1.0e-3,
                  q_guess: float = 0.01) -> NetworkResult:
    """Steady flows and heads of a network; at least one node needs a fixed head."""
    free = [i for i, n in enumerate(nodes) if n.head is None]
    if len(free) == len(nodes):
        raise ValueError("At least one node needs a fixed head (a reservoir or an open end).")
    ne = len(elements)

    def unpack(x):
        heads = np.array([n.head if n.head is not None else 0.0 for n in nodes], float)
        heads[free] = x[ne:]
        return x[:ne], heads

    def residual(x):
        q, h = unpack(x)
        r = np.zeros(ne + len(free))
        for k, e in enumerate(elements):
            if isinstance(e.part, Pump):
                pump = e.part
                if not pump.on and pump.check_valve:
                    r[k] = q[k]                  # closed non-return valve: no flow
                    continue
                r[k] = h[e.a] + pump.head_gain(q[k]) - h[e.b]
            else:
                r[k] = h[e.a] - h[e.b] - e.part.head_loss(q[k], rho, mu)
        for j, i in enumerate(free):
            inflow = sum(q[k] for k, e in enumerate(elements) if e.b == i) - sum(q[k] for k, e in enumerate(elements) if e.a == i)
            r[ne + j] = inflow - nodes[i].demand
        return r

    fixed = [n.head for n in nodes if n.head is not None]
    x0 = np.r_[np.full(ne, q_guess), np.full(len(free), float(np.mean(fixed)))]
    sol = root(residual, x0, method="hybr")
    if not sol.success:
        sol = root(residual, x0 * 0.1, method="lm")
    q, h = unpack(sol.x)
    return NetworkResult(q, h, bool(sol.success and np.max(np.abs(residual(sol.x))) < 1e-6), sol.message)


# -- a series system: reservoir -> parts -> reservoir / open end, the common case ------------------------------
@dataclass
class SeriesSystem:
    pipes: list[Pipe] = field(default_factory=list)
    pump: Optional[Pump] = None
    static_lift: float = 10.0            # m, outlet level − inlet level (+ pressure difference / ρg)
    inlet_pressure_head: float = 10.33   # m absolute at the suction surface (1 atm of water)
    suction_index: int = 1               # the pump sits after this many pipes (for NPSH)

    def losses(self, q: float, rho: float, mu: float, upto: Optional[int] = None) -> float:
        parts = self.pipes if upto is None else self.pipes[:upto]
        return sum(p.head_loss(q, rho, mu) for p in parts)

    def system_head(self, q: float, rho: float, mu: float) -> float:
        return self.static_lift + self.losses(q, rho, mu)


@dataclass
class OperatingPoint:
    flow: float                          # m³/s
    head: float                          # m (pump head, or 0 without a pump)
    velocity: float                      # m/s in the first pipe
    reynolds: float
    regime: str
    power: float                         # W shaft
    efficiency: float
    npsh_available: float                # m
    npsh_required: float
    pressure_drop: float                 # Pa across the pipes and fittings


def operating_point(sys_: SeriesSystem, rho: float = 998.2, mu: float = 1.0e-3, pv: float = 2339.0) -> OperatingPoint:
    """Where the pump curve meets the system curve (or the gravity flow without a running pump)."""
    pump = sys_.pump

    def balance(q: float) -> float:
        gain = pump.head_gain(q) if pump is not None else 0.0
        return gain - sys_.system_head(q, rho, mu)

    if balance(0.0) <= 0.0 and (pump is None or pump.on or pump.check_valve):
        q = 0.0                          # not enough head to lift the fluid (or a closed non-return valve)
    else:
        hi = 1e-3
        while balance(hi) > 0.0 and hi < 1e3:
            hi *= 2.0
        q = brentq(balance, 0.0, hi) if balance(0.0) > 0 else brentq(balance, -hi, 0.0)
    p0 = sys_.pipes[0] if sys_.pipes else Pipe(1.0, 0.1)
    v = q / p0.area
    re = rho * abs(v) * p0.diameter / mu
    regime = "laminar" if re < 2300 else ("transitional" if re < 4000 else "turbulent")
    head = pump.head_gain(q) if pump is not None and pump.on else 0.0
    eff = pump.efficiency(q) if pump is not None and pump.on else 0.0
    power = rho * G * q * head / eff if eff > 0 else 0.0
    npsha = (sys_.inlet_pressure_head - pv / (rho * G) - sys_.losses(q, rho, mu, sys_.suction_index) + v * v / (2 * G))
    npshr = pump.npsh_required * (q / max(pump.best_flow * pump.speed, 1e-9)) ** 2 if pump is not None and pump.on else 0.0
    return OperatingPoint(q, head, v, re, regime, power, eff, npsha, npshr, rho * G * sys_.losses(q, rho, mu))


def startup(sys_: SeriesSystem, rho: float = 998.2, mu: float = 1.0e-3, ramp_s: float = 2.0, t_end: float = 20.0,
            switch_off_at: Optional[float] = None, n: int = 600) -> dict[str, np.ndarray]:
    """Flow against time after the pump is switched on (speed ramping linearly over ``ramp_s``), and optionally
    switched off again at ``switch_off_at`` (speed decaying over the same ramp). Rigid-column model."""
    if sys_.pump is None:
        raise ValueError("The system has no pump.")
    inertia = sum(p.length / (G * p.area) for p in sys_.pipes) or 1.0      # s²/m²
    pump = sys_.pump
    t = np.linspace(0.0, t_end, n)
    dt = t[1] - t[0]
    q = np.zeros(n)
    speed = np.zeros(n)
    for i in range(1, n):
        ti = t[i]
        s = min(ti / max(ramp_s, 1e-6), 1.0) * pump.speed
        if switch_off_at is not None and ti >= switch_off_at:
            s = max(1.0 - (ti - switch_off_at) / max(ramp_s, 1e-6), 0.0) * pump.speed
        speed[i] = s
        qi = q[i - 1]
        for _ in range(4):               # implicit (backward Euler) step: stable for stiff short systems
            h = pump.head(qi, s) - sys_.system_head(qi, rho, mu)
            qn = q[i - 1] + dt * h / inertia
            if pump.check_valve:
                qn = max(qn, 0.0)
            qi = 0.5 * (qi + qn)
        q[i] = qi
    return {"t": t, "flow": q, "speed": speed}
