"""Experimental data: read measured polars (CSV, TSV, whitespace tables, XFOIL polar files) to overlay on the charts.

Columns are recognised by their header (any case, units in brackets ignored):

* angle of attack: ``alpha``, ``aoa``, ``a``, ``α``
* coefficients: ``cl``, ``cd``, ``cm`` (``cdp``/``cdf`` from XFOIL are ignored when ``cd`` is there)
* error bars: ``cl_err``, ``dcl``, ``cl_sd``, ``cl_sigma``, ``±cl``, ``cl+-`` (same for cd, cm)

Without a header the columns are taken as α, CL, CD, CM in that order.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

QUANTITIES = ("alpha", "cl", "cd", "cm")
_ALIASES = {
    "alpha": ("alpha", "aoa", "a", "α", "angle", "alfa", "angleofattack"),
    "cl": ("cl", "clift", "liftcoefficient", "c_l"),
    "cd": ("cd", "cdrag", "dragcoefficient", "c_d"),
    "cm": ("cm", "cmoment", "momentcoefficient", "c_m", "cm25", "cmc/4"),
}
_ERR_PATTERNS = ("{q}_err", "{q}err", "d{q}", "{q}_sd", "{q}sd", "{q}_sigma", "{q}_std", "±{q}", "+-{q}", "{q}+-",
                 "{q}±", "err_{q}", "sigma_{q}", "u{q}", "{q}_unc")


@dataclass
class ExperimentalPolar:
    name: str
    alpha: np.ndarray
    cl: Optional[np.ndarray] = None
    cd: Optional[np.ndarray] = None
    cm: Optional[np.ndarray] = None
    errors: dict = field(default_factory=dict)       # "cl" -> array of ± values
    source: str = ""
    reynolds: float = 0.0
    mach: float = 0.0

    def has(self, q: str) -> bool:
        v = getattr(self, q, None)
        return v is not None and len(v) == len(self.alpha) and bool(np.isfinite(v).any())

    def err(self, q: str) -> Optional[np.ndarray]:
        e = self.errors.get(q)
        return None if e is None or len(e) != len(self.alpha) else e

    @property
    def ld(self) -> Optional[np.ndarray]:
        if not (self.has("cl") and self.has("cd")):
            return None
        return self.cl / np.where(np.abs(self.cd) > 1e-12, self.cd, np.nan)

    def summary(self) -> str:
        have = [q.upper() for q in ("cl", "cd", "cm") if self.has(q)]
        bars = [q.upper() for q in ("cl", "cd", "cm") if self.err(q) is not None]
        s = f"{self.name}: {len(self.alpha)} points, α {self.alpha.min():.1f}° … {self.alpha.max():.1f}°, " \
            f"{', '.join(have) or 'no coefficients'}"
        if bars:
            s += f" (error bars on {', '.join(bars)})"
        if self.reynolds:
            s += f", Re {self.reynolds:.2e}"
        return s

    def to_dict(self) -> dict:
        d = {"name": self.name, "alpha": self.alpha.tolist(), "source": self.source, "reynolds": self.reynolds,
             "mach": self.mach, "errors": {k: v.tolist() for k, v in self.errors.items()}}
        for q in ("cl", "cd", "cm"):
            v = getattr(self, q)
            d[q] = None if v is None else [None if not np.isfinite(x) else float(x) for x in v]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ExperimentalPolar":
        def arr(v):
            return None if v is None else np.array([np.nan if x is None else x for x in v], float)

        return cls(d.get("name", "data"), arr(d["alpha"]), arr(d.get("cl")), arr(d.get("cd")), arr(d.get("cm")),
                   {k: arr(v) for k, v in (d.get("errors") or {}).items()}, d.get("source", ""),
                   float(d.get("reynolds", 0.0)), float(d.get("mach", 0.0)))


class DataError(ValueError):
    pass


def _norm(h: str) -> str:
    h = re.sub(r"[\(\[\{].*?[\)\]\}]", "", h.strip().lower())   # drop units like "(deg)" or "[-]"
    return h.replace(" ", "").replace("-", "_") if h not in ("+-",) else h


def _classify(headers: list[str]) -> dict[str, int]:
    norm = [_norm(h) for h in headers]
    cols: dict[str, int] = {}
    for q, names in _ALIASES.items():
        for i, h in enumerate(norm):
            if h in names and q not in cols:
                cols[q] = i
    for q in ("cl", "cd", "cm"):
        pats = {p.format(q=q) for p in _ERR_PATTERNS}
        for i, h in enumerate(norm):
            if h in pats:
                cols[f"{q}_err"] = i
                break
    return cols


def _numbers(row: list[str]) -> Optional[list[float]]:
    out = []
    for cell in row:
        cell = cell.strip().replace("−", "-")
        if not cell:
            out.append(np.nan)
            continue
        try:
            out.append(float(cell.replace(",", ".") if cell.count(",") == 1 and "." not in cell else cell))
        except ValueError:
            return None
    return out


def _split(text: str) -> list[list[str]]:
    sample = "\n".join(text.splitlines()[:40])
    if "\t" in sample:
        return list(csv.reader(io.StringIO(text), delimiter="\t"))
    if ";" in sample:
        return list(csv.reader(io.StringIO(text), delimiter=";"))
    if "," in sample and sample.count(",") >= len(sample.splitlines()):
        return list(csv.reader(io.StringIO(text)))
    return [line.split() for line in text.splitlines()]


def _xfoil(text: str, name: str) -> Optional[ExperimentalPolar]:
    """XFOIL / XFLR5 polar save files: a header block, a dashed line, then alpha CL CD CDp CM … columns."""
    if "xfoil" not in text.lower() and "xflr" not in text.lower():
        return None
    lines = text.splitlines()
    head_i = next((i for i, ln in enumerate(lines) if re.match(r"\s*alpha\s+CL\s+CD", ln, re.I)), None)
    if head_i is None:
        return None
    headers = lines[head_i].split()
    rows = [_numbers(ln.split()) for ln in lines[head_i + 1:] if ln.strip() and not set(ln.strip()) <= {"-", " "}]
    rows = [r for r in rows if r is not None and len(r) >= 3]
    if not rows:
        return None
    a = np.array([r + [np.nan] * (len(headers) - len(r)) for r in rows])
    cols = {h.lower(): i for i, h in enumerate(headers)}
    re_m = re.search(r"Re\s*=\s*([\d.]+)\s*e\s*([+-]?\d+)", text)
    ma_m = re.search(r"Mach\s*=\s*([\d.]+)", text)
    return ExperimentalPolar(name, a[:, cols["alpha"]], a[:, cols["cl"]], a[:, cols["cd"]],
                             a[:, cols["cm"]] if "cm" in cols else None, {}, "XFOIL polar",
                             float(re_m.group(1)) * 10 ** int(re_m.group(2)) if re_m else 0.0,
                             float(ma_m.group(1)) if ma_m else 0.0)


def parse(text: str, name: str = "data") -> ExperimentalPolar:
    xf = _xfoil(text, name)
    if xf is not None:
        return xf
    rows = [r for r in _split(text) if r and any(c.strip() for c in r)]
    rows = [r for r in rows if not r[0].lstrip().startswith(("#", "%", "//"))]
    if not rows:
        raise DataError("The file has no data rows.")
    header: Optional[list[str]] = None
    data: list[list[float]] = []
    for r in rows:
        nums = _numbers(r)
        if nums is None:
            if not data:
                header = r                   # the last non-numeric row before the numbers is the header
            continue
        data.append(nums)
    if len(data) < 2:
        raise DataError("Fewer than two numeric rows were found.")
    width = max(len(r) for r in data)
    arr = np.array([r + [np.nan] * (width - len(r)) for r in data], float)
    cols = _classify(header) if header else {}
    if "alpha" not in cols:
        if header and any(_norm(h) for h in header) and len(cols) > 0:
            raise DataError("No angle-of-attack column (alpha / aoa) was found in the header.")
        cols = {q: i for i, q in enumerate(QUANTITIES) if i < width}
    if not any(q in cols for q in ("cl", "cd", "cm")):
        raise DataError("No CL, CD or CM column was found.")

    def col(key: str) -> Optional[np.ndarray]:
        i = cols.get(key)
        return None if i is None or i >= width else arr[:, i].copy()

    alpha = col("alpha")
    ok = np.isfinite(alpha)
    order = np.argsort(alpha[ok])

    def pick(v: Optional[np.ndarray]) -> Optional[np.ndarray]:
        return None if v is None else v[ok][order]

    errs = {q: np.abs(pick(col(f"{q}_err"))) for q in ("cl", "cd", "cm") if f"{q}_err" in cols}
    re_m = re.search(r"re(?:ynolds)?\s*[=:]\s*([\d.eE+]+)", text, re.I)
    try:
        reyn = float(re_m.group(1)) if re_m else 0.0
    except ValueError:
        reyn = 0.0
    return ExperimentalPolar(name, alpha[ok][order], pick(col("cl")), pick(col("cd")), pick(col("cm")), errs,
                             "table", reyn)


def load(path: str | Path) -> ExperimentalPolar:
    p = Path(path)
    raw = p.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    out = parse(text, p.stem)
    out.source = f"{out.source} · {p.name}"
    return out


def compare(exp: ExperimentalPolar, alpha: np.ndarray, values: dict[str, np.ndarray]) -> dict[str, float]:
    """RMS difference between the data and a computed polar, at the data's angles inside the computed range."""
    out: dict[str, float] = {}
    lo, hi = float(np.min(alpha)), float(np.max(alpha))
    m = (exp.alpha >= lo) & (exp.alpha <= hi)
    for q, v in values.items():
        if not exp.has(q) or m.sum() == 0:
            continue
        model = np.interp(exp.alpha[m], alpha, v)
        d = getattr(exp, q)[m] - model
        d = d[np.isfinite(d)]
        if len(d):
            out[q] = float(np.sqrt(np.mean(d * d)))
    return out


__all__ = ["DataError", "ExperimentalPolar", "compare", "load", "parse"]
