"""Hidden worm process: the ground truth that models and planners never see.

A test parses the imports of ``sentinel_world.ml`` and ``sentinel_world.planning``
and fails if either imports this module.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..config import Params
from .terrain import Terrain

TRAFFIC_SCALE = 0.31   # traffic EMA of one parked harvester inside its disk


@dataclass
class ThumperState:
    cell: tuple[int, int]
    ticks_left: int


@dataclass
class HiddenWormProcess:
    p: Params
    terrain: Terrain
    rng: np.random.Generator
    z_static: np.ndarray = field(init=False)
    recent: np.ndarray = field(init=False)
    _history: deque = field(default_factory=deque)
    _disk: np.ndarray = field(init=False)
    last_p: np.ndarray | None = None
    reloc_rng: np.random.Generator | None = None

    def __post_init__(self) -> None:
        t, w = self.terrain, self.p.worm
        n = t.size
        zc = w.z_clip
        z_dune = np.clip((t.dune - 0.5) / 0.3, -zc, zc)
        z_rock = np.clip((np.exp(-t.rock_dist_km / 4.0) - 0.35) / 0.25, -zc, zc)
        z_spice = np.clip((t.spice - 0.1) / 0.25, -zc, zc)
        self.z_static = w.coef_dune * z_dune + w.coef_rock * z_rock + w.coef_spice * z_spice
        self.recent = np.zeros((n, n))
        r = w.recent_radius
        ky, kx = np.mgrid[-r:r + 1, -r:r + 1]
        self._disk = ((kx**2 + ky**2) <= r * r).astype(float)

    def _stamp(self, x: int, y: int, sign: float) -> None:
        n = self.terrain.size
        r = self.p.worm.recent_radius
        x0, x1 = max(0, x - r), min(n, x + r + 1)
        y0, y1 = max(0, y - r), min(n, y + r + 1)
        self.recent[y0:y1, x0:x1] += sign * self._disk[y0 - (y - r):y1 - (y - r), x0 - (x - r):x1 - (x - r)]

    def probability(self, seismic_total: np.ndarray, traffic: np.ndarray, rate_multiplier: float = 1.0) -> np.ndarray:
        w = self.p.worm
        zc = w.z_clip
        z = (w.coef_seis * np.clip(seismic_total, -zc, w.seis_clip) + w.coef_traffic * np.clip(traffic / TRAFFIC_SCALE, 0.0, zc)
             + self.z_static + w.coef_recent * (self.recent / 2.0))
        pe = w.p0 * w.rate_multiplier * rate_multiplier * np.exp(z)
        pe = np.clip(pe, 0.0, w.p_max)
        pe[self.terrain.rock] = 0.0
        return pe

    def step(self, tick: int, seismic_total: np.ndarray, traffic: np.ndarray,
             thumpers: list[ThumperState], rate_multiplier: float = 1.0) -> list[tuple[int, int]]:
        """Sample worm events for this tick. Returns event cells (x, y)."""
        w = self.p.worm
        # expire old history
        while self._history and self._history[0][0] <= tick - w.recent_window:
            _, ox, oy = self._history.popleft()
            self._stamp(ox, oy, -1.0)
        pe = self.probability(seismic_total, traffic, rate_multiplier)
        self.last_p = pe
        hits = np.argwhere(self.rng.random(pe.shape) < pe)
        events: list[tuple[int, int]] = []
        th = self.p.thumper
        n = self.terrain.size
        rr = self.reloc_rng or self.rng
        for y, x in hits:
            x, y = int(x), int(y)
            for t in thumpers:
                if t.ticks_left <= 0:
                    continue
                if (x - t.cell[0]) ** 2 + (y - t.cell[1]) ** 2 <= th.radius**2 and rr.random() < th.relocation_prob:
                    for _ in range(20):
                        ang = rr.uniform(0, 2 * np.pi)
                        r = th.decoy_radius * np.sqrt(rr.random())
                        nx = int(round(t.cell[0] + r * np.cos(ang)))
                        ny = int(round(t.cell[1] + r * np.sin(ang)))
                        if 0 <= nx < n and 0 <= ny < n and not self.terrain.rock[ny, nx]:
                            x, y = nx, ny
                            break
                    break
            events.append((x, y))
        for x, y in events:
            self._history.append((tick, x, y))
            self._stamp(x, y, +1.0)
        return events
