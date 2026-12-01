"""Where the time goes: a light-weight timing registry for the solvers, plus CPU and GPU load.

``with timed("name"):`` or :func:`instrument` (wraps module functions and class methods in place) records the
duration of each call. :func:`stats` summarises them; :func:`cpu_percent` is this process's CPU use since the
last call (all cores = 100 % × cores) and :func:`gpu_load` asks ``nvidia-smi`` for an NVIDIA GPU's utilisation.
The overhead is two clock reads per call, so the wrappers stay on.
"""

from __future__ import annotations

import functools
import importlib
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional

_lock = threading.Lock()
_samples: dict[str, deque] = defaultdict(lambda: deque(maxlen=500))
_counts: dict[str, int] = defaultdict(int)
_totals: dict[str, float] = defaultdict(float)

#: what the main window instruments at start-up: (module, attribute or Class.method, label)
DEFAULT_TARGETS = (
    ("core.instant_solver", "InstantSolver.solve", "Instant engine: solve"),
    ("core.polar_generator", "sweep_polar", "Instant engine: polar sweep"),
    ("core.panel", "solve", "Panel method: solve"),
    ("core.panel", "polar", "Panel method: polar"),
    ("core.lifting_line", "solve", "Lifting line: solve"),
    ("core.bem", "solve", "Propeller BEM: solve"),
    ("core.transonic", "solve", "Transonic TSD: solve"),
    ("core.wind_turbine", "solve", "Wind turbine BEM: solve"),
    ("core.boundary_layer", "solve", "Boundary layer: solve"),
)


def record(name: str, seconds: float) -> None:
    with _lock:
        _samples[name].append(seconds)
        _counts[name] += 1
        _totals[name] += seconds


@contextmanager
def timed(name: str):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        record(name, time.perf_counter() - t0)


def _wrap(fn, label: str):
    if getattr(fn, "__aeroflow_timed__", False):
        return fn

    @functools.wraps(fn)
    def inner(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            record(label, time.perf_counter() - t0)

    inner.__aeroflow_timed__ = True
    return inner


def instrument(targets=DEFAULT_TARGETS) -> int:
    """Wrap each target in place; returns how many were found."""
    n = 0
    for mod_name, attr, label in targets:
        try:
            mod = importlib.import_module(mod_name)
            owner, name = mod, attr
            if "." in attr:
                cls, name = attr.split(".", 1)
                owner = getattr(mod, cls)
            original = getattr(owner, name)
            wrapped = _wrap(original, label)
            setattr(owner, name, wrapped)
            if owner is mod:                       # `from core.x import solve` elsewhere: rebind those names too
                for other in list(sys.modules.values()):
                    if other is None or not getattr(other, "__name__", "").startswith(("core.", "ui.")):
                        continue
                    for key, val in list(vars(other).items()):
                        if val is original:
                            setattr(other, key, wrapped)
            n += 1
        except (ImportError, AttributeError):
            continue
    return n


@dataclass
class Stat:
    name: str
    calls: int
    total: float          # s
    mean: float           # s (recent calls)
    last: float           # s
    worst: float          # s (recent calls)


def stats() -> list[Stat]:
    with _lock:
        out = [Stat(k, _counts[k], _totals[k], sum(v) / len(v), v[-1], max(v)) for k, v in _samples.items() if v]
    return sorted(out, key=lambda s: s.total, reverse=True)


def reset() -> None:
    with _lock:
        _samples.clear()
        _counts.clear()
        _totals.clear()


_cpu_last: Optional[tuple[float, float]] = None


def cpu_percent() -> float:
    """CPU used by this process since the previous call (100 % = one core)."""
    global _cpu_last
    t = os.times()
    now = (time.monotonic(), t.user + t.system)
    if _cpu_last is None:
        _cpu_last = now
        return 0.0
    dt = now[0] - _cpu_last[0]
    used = now[1] - _cpu_last[1]
    _cpu_last = now
    return 100.0 * used / dt if dt > 0 else 0.0


def gpu_load() -> Optional[tuple[float, float, float]]:
    """(utilisation %, memory used MB, memory total MB) of the first NVIDIA GPU, or None."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=3,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout   # noqa: S603
        u, m, tot = (float(x) for x in out.splitlines()[0].split(","))
        return u, m, tot
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None
