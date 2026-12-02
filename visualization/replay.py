"""Streamline replay for any PyVista plotter: the streamlines grow from their seeds through the flow, with a marker
at each front. Used by the wind-tunnel view and the internal-flow viewer."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pyvista as pv


class StreamlineReplay:
    def __init__(self, plotter, lines: pv.PolyData, v_ref: float, freestream_dir=(1.0, 0.0, 0.0),
                 color_by: str = "speed", cmap: str = "viridis", vectors: str = "velocity",
                 bar_args: Optional[dict] = None) -> None:
        self.plotter = plotter
        pts = np.asarray(lines.points, dtype=float)
        conn = np.asarray(lines.lines)
        t = np.asarray(lines.point_data["IntegrationTime"], dtype=float) if "IntegrationTime" in lines.point_data else None
        vel = np.asarray(lines.point_data[vectors], dtype=float) if vectors in lines.point_data else None
        seg_a, seg_b, seg_t, line_id = [], [], [], []
        i = k = 0
        while i < len(conn):
            n = int(conn[i])
            ids = conn[i + 1:i + 1 + n]
            i += n + 1
            if n < 2:
                continue
            tt = (t[ids] - t[ids][0]) if t is not None else np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts[ids], axis=0), axis=1))]
            seg_a.append(ids[:-1])
            seg_b.append(ids[1:])
            seg_t.append(tt[1:])
            line_id.append(np.full(n - 1, k))
            k += 1
        if not seg_a:
            raise ValueError("no streamlines to replay")
        self.a, self.b, self.t, self.line = (np.concatenate(x) for x in (seg_a, seg_b, seg_t, line_id))
        self.n_lines = k
        self.T = float(self.t.max())
        self.big = self.T * 2.0 + 1.0
        self.keys = self.t + self.line * self.big
        self.pts = pts
        if vel is not None and color_by == "deflection":
            d = np.asarray(freestream_dir, dtype=float)
            d = d / max(np.linalg.norm(d), 1e-12)
            sp = np.maximum(np.linalg.norm(vel, axis=1), 1e-12)
            scal = np.degrees(np.arccos(np.clip(vel @ d / sp, -1.0, 1.0)))
            title, cm, clim = "Flow deflection (°)", "magma", (0.0, max(float(np.percentile(scal, 99)), 5.0))
        else:
            scal = (np.linalg.norm(vel, axis=1) / max(v_ref, 1e-12)) if vel is not None else np.ones(len(pts))
            lo, hi = (float(np.percentile(scal, q)) for q in (1.0, 99.5))
            title, cm, clim = "Speed V/V ref", cmap, (lo, max(hi, lo + 0.05))     # the speeds actually present
        self.poly = pv.PolyData(pts.copy())
        self.poly.verts = np.empty(0, dtype=np.int64)      # PolyData(points) draws every point: no preview of the paths
        self.poly.point_data["replay"] = scal.astype(np.float32)
        self.poly.lines = np.empty(0, dtype=np.int64)
        self.heads = pv.PolyData(np.zeros((1, 3)))
        self.heads.verts = np.empty(0, dtype=np.int64)
        args = dict(bar_args or {})
        args.setdefault("title", title)
        plotter.add_mesh(self.poly, name="replay_lines", scalars="replay", cmap=cm, clim=clim, line_width=3,
                         render_lines_as_tubes=True, scalar_bar_args=args, reset_camera=False)
        plotter.add_mesh(self.heads, name="replay_heads", color="#FFFFFF", point_size=9.0,
                         render_points_as_spheres=True, lighting=False, reset_camera=False, pickable=False)

    def frame(self, tau: float, render: bool = True) -> None:
        """Show every segment the flow has reached by time ``tau`` and a marker at each line's front."""
        mask = self.t <= tau
        segs = np.column_stack([np.full(int(mask.sum()), 2), self.a[mask], self.b[mask]]).ravel()
        self.poly.lines = segs if segs.size else np.empty(0, dtype=np.int64)
        idx = np.searchsorted(self.keys, np.arange(self.n_lines) * self.big + tau, side="right") - 1
        started = (idx >= 0) & (self.line[np.clip(idx, 0, None)] == np.arange(self.n_lines))
        front = self.b[idx[started]]
        if front.size:
            self.heads.points = self.pts[front]
            self.heads.verts = np.column_stack([np.ones(front.size, np.int64), np.arange(front.size)]).ravel()
        else:
            self.heads.verts = np.empty(0, dtype=np.int64)
        if render:
            self.plotter.render()

    def remove(self) -> None:
        for name in ("replay_lines", "replay_heads"):
            try:
                self.plotter.remove_actor(name, render=False)
            except Exception:  # noqa: BLE001 - already gone
                pass
