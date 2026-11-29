"""The UIUC airfoil coordinate database (about 1,600 sections, Selig format) with search by name, thickness,
camber and their positions.

The archive (≈ 1 MB) is downloaded once from the UIUC Applied Aerodynamics Group on first use and kept in the
cache folder; after that everything works offline. Each section is read with :func:`core.shapes2d.read_airfoil_dat`
and measured on a common chordwise grid: maximum thickness t/c and its position, maximum camber and its position.
The database holds coordinates only (no measured polars), so Reynolds-number data come from the panel method
(Tools ▸ Airfoil analysis) once a section is opened.
"""

from __future__ import annotations

import io
import json
import logging
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

log = logging.getLogger("aeroflow.core.airfoil_db")

URL = "https://m-selig.ae.illinois.edu/ads/archives/coord_seligFmt.zip"
INDEX_VERSION = 1


@dataclass(frozen=True)
class AirfoilEntry:
    key: str                  # file stem, e.g. "naca2412"
    name: str                 # the file's title line
    t_c: float                # maximum thickness / chord
    x_t: float                # its position (x/c)
    camber: float             # maximum camber / chord
    x_c: float                # its position


def _cache_dir() -> Path:
    from config.settings import get_paths

    d = get_paths().cache / "uiuc_airfoils"
    d.mkdir(parents=True, exist_ok=True)
    return d


def measure(outline: np.ndarray) -> tuple[float, float, float, float]:
    """(t/c, x of t, camber, x of camber) of a closed outline, normalised to unit chord."""
    p = np.asarray(outline, float)
    le = int(np.argmin(p[:, 0]))
    x0, x1 = float(p[:, 0].min()), float(p[:, 0].max())
    chord = max(x1 - x0, 1e-9)
    a, b = p[: le + 1], p[le:]
    xs = np.linspace(0.01, 0.99, 99)

    def interp(s):
        s = s[np.argsort(s[:, 0])]
        return np.interp(xs, (s[:, 0] - x0) / chord, s[:, 1] / chord)

    ya, yb = interp(a), interp(b)
    upper, lower = np.maximum(ya, yb), np.minimum(ya, yb)
    thick = upper - lower
    y_le = float(p[le, 1]) / chord
    y_te = 0.5 * float(p[0, 1] + p[-1, 1]) / chord
    camb = 0.5 * (upper + lower) - (y_le + (y_te - y_le) * xs)          # mean line above the chord line
    kt, kc = int(np.argmax(thick)), int(np.argmax(np.abs(camb)))
    return float(thick[kt]), float(xs[kt]), float(camb[kc]), float(xs[kc])


def download(progress: Optional[Callable[[str], None]] = None, timeout: float = 60.0) -> Path:
    """Fetch the archive into the cache (no-op when it is there)."""
    target = _cache_dir() / "coord_seligFmt.zip"
    if target.exists() and target.stat().st_size > 100_000:
        return target
    if progress:
        progress("Downloading the UIUC airfoil database (about 1 MB)…")
    req = urllib.request.Request(URL, headers={"User-Agent": "AeroFlow-Studio"})
    with urllib.request.urlopen(req, timeout=timeout) as r:        # noqa: S310 - fixed https URL
        data = r.read()
    zipfile.ZipFile(io.BytesIO(data)).testzip()
    target.write_bytes(data)
    return target


def _read_member(zf: zipfile.ZipFile, member: str) -> tuple[str, np.ndarray]:
    from core.shapes2d import read_airfoil_dat

    tmp = _cache_dir() / "_tmp.dat"
    tmp.write_bytes(zf.read(member))
    return read_airfoil_dat(tmp)


def load_index(progress: Optional[Callable[[str], None]] = None) -> list[AirfoilEntry]:
    """Every section with its measured shape figures (built once, then read from the cache)."""
    idx = _cache_dir() / "index.json"
    if idx.exists():
        try:
            data = json.loads(idx.read_text(encoding="utf-8"))
            if data.get("version") == INDEX_VERSION:
                return [AirfoilEntry(**e) for e in data["entries"]]
        except (OSError, ValueError, TypeError, KeyError):
            pass
    archive = download(progress)
    entries: list[AirfoilEntry] = []
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.namelist() if m.lower().endswith(".dat")]
        for k, member in enumerate(members):
            if progress and k % 200 == 0:
                progress(f"Measuring sections {k}/{len(members)}…")
            try:
                name, outline = _read_member(zf, member)
                t, xt, c, xc = measure(outline)
            except Exception:  # noqa: BLE001 - a few files in the archive are not airfoils or are malformed
                continue
            if 0.005 < t < 0.6:
                entries.append(AirfoilEntry(Path(member).stem.lower(), name.strip() or Path(member).stem, round(t, 4),
                                            round(xt, 3), round(c, 4), round(xc, 3)))
    entries.sort(key=lambda e: e.key)
    idx.write_text(json.dumps({"version": INDEX_VERSION, "entries": [asdict(e) for e in entries]}), encoding="utf-8")
    return entries


def outline(key: str) -> tuple[str, np.ndarray]:
    """Name and closed outline of one section of the database."""
    with zipfile.ZipFile(download()) as zf:
        for member in zf.namelist():
            if Path(member).stem.lower() == key.lower() and member.lower().endswith(".dat"):
                return _read_member(zf, member)
    raise KeyError(key)


def search(entries: list[AirfoilEntry], text: str = "", t_min: float = 0.0, t_max: float = 1.0,
           c_min: float = -1.0, c_max: float = 1.0) -> list[AirfoilEntry]:
    words = [w for w in text.lower().split() if w]
    return [e for e in entries
            if t_min <= e.t_c <= t_max and c_min <= e.camber <= c_max
            and all(w in e.key or w in e.name.lower() for w in words)]
