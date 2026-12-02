"""Internal-flow geometries for the Live Flow Lab: the fluid enters a duct at the left and leaves it at the right,
between no-slip walls (bounce-back cells). Each builder returns the solid mask and the reference length (the inlet
channel height, so the Reynolds number is the duct's)."""

from __future__ import annotations

import numpy as np

KINDS = ("Straight duct", "Sudden expansion", "Contraction (nozzle)", "Venturi", "Orifice plate",
         "Half-open gate valve", "Dog-leg bend", "Duct with a cylinder")


def duct_mask(kind: str, nx: int, ny: int) -> tuple[np.ndarray, float]:
    x = np.arange(nx)[None, :] / nx                 # 0 … 1 along the lab
    y = np.arange(ny)[:, None] + 0.5                # cell centres
    mid = 0.5 * ny
    h = 0.36 * ny                                   # inlet channel height
    wall = max(2, int(0.03 * ny))

    def channel(lo, hi):                            # fluid between lo(x) and hi(x)
        return np.broadcast_to((y >= lo) & (y <= hi), (ny, nx)).copy()

    if kind == "Straight duct":
        fluid = channel(mid - h / 2, mid + h / 2)
    elif kind == "Sudden expansion":
        wide = np.where(x < 0.3, h / 2, 1.0 * h)
        fluid = channel(mid - wide, mid + wide)
    elif kind == "Contraction (nozzle)":
        t = np.clip((x - 0.3) / 0.2, 0, 1)
        half = 0.9 * h - (0.9 * h - 0.35 * h) * (3 * t * t - 2 * t ** 3)
        fluid = channel(mid - half, mid + half)
    elif kind == "Venturi":
        t = np.clip((x - 0.25) / 0.15, 0, 1)
        s = np.clip((x - 0.45) / 0.3, 0, 1)
        half = h / 2 - 0.27 * h * (3 * t * t - 2 * t ** 3) + 0.27 * h * (3 * s * s - 2 * s ** 3)
        fluid = channel(mid - half, mid + half)
    elif kind == "Orifice plate":
        fluid = channel(mid - h / 2, mid + h / 2)
        plate = (np.abs(x - 0.3) < wall / nx) & (np.abs(y - mid) > 0.22 * h)
        fluid &= ~plate
    elif kind == "Half-open gate valve":
        fluid = channel(mid - h / 2, mid + h / 2)
        gate = (np.abs(x - 0.3) < 1.5 * wall / nx) & (y > mid)
        fluid &= ~gate
    elif kind == "Dog-leg bend":
        t = np.clip((x - 0.3) / 0.15, 0, 1)
        shift = 0.3 * ny * (3 * t * t - 2 * t ** 3) - 0.15 * ny
        fluid = channel(mid + shift - h / 2, mid + shift + h / 2)
    elif kind == "Duct with a cylinder":
        fluid = channel(mid - h / 2, mid + h / 2)
        cyl = (np.arange(nx)[None, :] - 0.3 * nx) ** 2 + (y - mid - 0.4) ** 2 <= (0.2 * h) ** 2
        fluid &= ~cyl
    else:
        raise ValueError(f"Unknown duct {kind!r}")
    solid = ~np.broadcast_to(fluid, (ny, nx)).copy()
    return solid, h
