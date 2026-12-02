"""Calibration of the Instant engine against OpenFOAM from your own runs.

Every OpenFOAM result is paired with an Instant-engine solve of the same geometry and conditions and kept in the
data folder (``calibration.json``). From those pairs the program reports how far the Instant engine typically is
from OpenFOAM (median absolute differences of CL and CD, and the linear fit CL_OF ≈ a + b CL_Instant), and shows
that band next to Instant results. Nothing is corrected silently: the numbers are a confidence band, and the fit
is there to read.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np

_lock = threading.Lock()


@dataclass
class Pair:
    geometry: str
    fluid: str
    alpha: float
    speed: float
    cl_instant: float
    cd_instant: float
    cl_openfoam: float
    cd_openfoam: float
    when: float = 0.0


def _file() -> Path:
    from config.settings import get_paths

    return get_paths().root / "calibration.json"


def load() -> list[Pair]:
    try:
        return [Pair(**d) for d in json.loads(_file().read_text(encoding="utf-8"))]
    except (OSError, ValueError, TypeError):
        return []


def add(pair: Pair) -> None:
    with _lock:
        items = load()
        pair.when = pair.when or time.time()
        items.append(pair)
        _file().write_text(json.dumps([asdict(p) for p in items[-500:]], indent=1), encoding="utf-8")


def clear() -> None:
    with _lock:
        _file().unlink(missing_ok=True)


@dataclass
class Band:
    n: int
    cl_error: float                      # median |CL_OF − CL_I|
    cd_error_rel: float                  # median |CD_OF − CD_I| / CD_OF
    cl_fit: tuple[float, float]          # a, b in CL_OF ≈ a + b CL_I
    cd_fit: tuple[float, float]


def band(pairs: Optional[list[Pair]] = None, geometry: Optional[str] = None) -> Optional[Band]:
    """The typical Instant-vs-OpenFOAM difference (for one geometry when it has three pairs, else all)."""
    pairs = load() if pairs is None else pairs
    if geometry:
        own = [p for p in pairs if p.geometry == geometry]
        if len(own) >= 3:
            pairs = own
    if len(pairs) < 3:
        return None
    ci = np.array([p.cl_instant for p in pairs])
    co = np.array([p.cl_openfoam for p in pairs])
    di = np.array([p.cd_instant for p in pairs])
    do = np.array([p.cd_openfoam for p in pairs])

    def fit(x, y):
        if np.ptp(x) < 1e-9:
            return float(np.mean(y - x)), 1.0
        b, a = np.polyfit(x, y, 1)
        return float(a), float(b)

    return Band(len(pairs), float(np.median(np.abs(co - ci))),
                float(np.median(np.abs(do - di) / np.maximum(np.abs(do), 1e-9))), fit(ci, co), fit(di, do))


def record_async(model, conditions, cl_openfoam: float, cd_openfoam: float) -> None:
    """Solve the same case with the Instant engine in the background and store the pair."""
    def work() -> None:
        try:
            from core.instant_solver import InstantSolver

            r = InstantSolver().solve(model, conditions, compute_field=False)
            if math.isfinite(r.kpis.cl) and math.isfinite(cl_openfoam):
                add(Pair(model.name, conditions.fluid, conditions.alpha_deg, conditions.velocity_ms, float(r.kpis.cl),
                         float(r.kpis.cd), float(cl_openfoam), float(cd_openfoam)))
        except Exception:  # noqa: BLE001 - calibration is a bonus; never disturb the run
            pass

    threading.Thread(target=work, name="calibration", daemon=True).start()
