"""Storm nowcast (PLAN 6.2).

Find storm blobs in the observed intensity field, track each centroid over the
last 4 ticks, estimate velocity, advect the blob forward up to 12 ticks and
widen it by 3% of its radius per tick to express growing uncertainty.
"""
from __future__ import annotations

from collections import deque

import numpy as np
from scipy import ndimage


class StormNowcaster:
    def __init__(self, n: int, horizon: int = 12, threshold: float = 0.08):
        self.n = n
        self.horizon = horizon
        self.threshold = threshold
        self.tracks: deque[tuple[int, list[tuple[float, float, float]]]] = deque(maxlen=5)  # (tick, [(cx, cy, mass)])
        yy, xx = np.mgrid[0:n, 0:n]
        self.xx, self.yy = xx.astype(float), yy.astype(float)

    def _blobs(self, S: np.ndarray) -> tuple[np.ndarray, int, list[tuple[float, float, float]]]:
        lab, k = ndimage.label(S > self.threshold)
        out = []
        for i in range(1, k + 1):
            m = lab == i
            mass = float(S[m].sum())
            cx = float((S * m * self.xx).sum() / mass)
            cy = float((S * m * self.yy).sum() / mass)
            out.append((cx, cy, mass))
        return lab, k, out

    def observe(self, S: np.ndarray, tick: int) -> None:
        _, _, blobs = self._blobs(S)
        if self.tracks and self.tracks[-1][0] == tick:
            self.tracks[-1] = (tick, blobs)
        else:
            self.tracks.append((tick, blobs))

    def _velocity(self, cx: float, cy: float) -> tuple[float, float]:
        """Match this centroid backwards through the history (nearest neighbour); fit velocity in cells per TICK."""
        if not self.tracks:
            return 0.0, 0.0
        t_now = self.tracks[-1][0]
        pts = [(t_now, cx, cy)]
        cur = (cx, cy)
        for t, blobs in reversed(list(self.tracks)[:-1]):
            if not blobs:
                break
            gap = max(1, pts[-1][0] - t)
            d = [np.hypot(b[0] - cur[0], b[1] - cur[1]) for b in blobs]
            j = int(np.argmin(d))
            if d[j] > 1.6 * gap + 1.0:        # storms move at most ~1 cell per tick
                break
            cur = (blobs[j][0], blobs[j][1])
            pts.append((t, cur[0], cur[1]))
        if len(pts) < 2:
            return 0.0, 0.0
        ts = np.array([p[0] for p in pts], dtype=float)
        vx = float(np.polyfit(ts, [p[1] for p in pts], 1)[0])
        vy = float(np.polyfit(ts, [p[2] for p in pts], 1)[0])
        return vx, vy

    def forecast(self, S: np.ndarray, steps: list[int]) -> dict[int, np.ndarray]:
        """Advected intensity fields at the requested future ticks (each <= horizon)."""
        lab, k, blobs = self._blobs(S)
        out = {s: np.zeros_like(S) for s in steps}
        for i, (cx, cy, _mass) in enumerate(blobs, start=1):
            part = np.where(lab == i, S, 0.0)
            # spread the soft edge too: include the sub-threshold halo near this blob
            halo = ndimage.binary_dilation(lab == i, iterations=6) & (lab == 0)
            part = part + np.where(halo, S, 0.0)
            vx, vy = self._velocity(cx, cy)
            rad = np.sqrt(max(1.0, float((part > self.threshold).sum())) / np.pi)
            for s in steps:
                s_eff = min(s, self.horizon)
                moved = ndimage.shift(part, (vy * s_eff, vx * s_eff), order=1, mode="constant", cval=0.0)
                widen = 0.03 * rad * s_eff
                if widen > 0.3:
                    moved = ndimage.gaussian_filter(moved, widen)
                out[s] = np.maximum(out[s], moved)
        return out
