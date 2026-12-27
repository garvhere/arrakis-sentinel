"""Thumper placement (PLAN 4.1 D).

The planner knows what a thumper does (radius, relocation probability, decoy
radius) the way an operator would, but never imports the hidden process. It
estimates the effect analytically: blended risk inside the radius is scaled by
(1 - relocation_prob) and the decoy site is kept away from every route.
Greedy: choose the cell that lowers expected loss along the next `life` ticks
of active routes the most; deploy only if the saving exceeds the cost.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RouteExposure:
    cells: np.ndarray        # (k, 2) x, y cells the harvester occupies during the thumper's life
    dwell: float             # extra ticks spent at cells[-1] (extraction)
    per_cell: float = 1.0    # ticks per route cell (1 / speed)


@dataclass
class ThumperChoice:
    cell: tuple[int, int]
    saving: float


def _loss(R: np.ndarray, ex: RouteExposure, M: float, gamma: float) -> float:
    if len(ex.cells) == 0:
        return 0.0
    s = float(R[ex.cells[:, 1], ex.cells[:, 0]].sum()) * ex.per_cell
    if ex.dwell > 0:
        x, y = ex.cells[-1]
        s += ex.dwell * float(R[y, x])
    return M * min(1.0, gamma * s)


def place_thumpers(R: np.ndarray, rock: np.ndarray, exposures: list[RouteExposure], n_slots: int,
                   radius: float, relocation_prob: float, decoy_radius: float, cost: float,
                   M: float, gamma: float, stride: int = 2) -> list[ThumperChoice]:
    if n_slots <= 0 or not exposures:
        return []
    n = R.shape[0]
    yy, xx = np.mgrid[0:n, 0:n]
    occupied = np.concatenate([e.cells for e in exposures if len(e.cells)]) if exposures else np.zeros((0, 2), int)
    if len(occupied) == 0:
        return []
    # candidate decoy cells: sand, within radius of some route cell, and far enough from all route cells
    near = np.zeros((n, n), dtype=bool)
    far_ok = np.ones((n, n), dtype=bool)
    for x, y in occupied:
        d2 = (xx - x) ** 2 + (yy - y) ** 2
        near |= d2 <= radius**2
        far_ok &= d2 > (decoy_radius + 2) ** 2
    cand = near & far_ok & ~rock
    cand[::stride, :] &= True
    mask = np.zeros_like(cand)
    mask[::stride, ::stride] = True
    cells = np.argwhere(cand & mask)
    base_R = R.copy()
    choices: list[ThumperChoice] = []
    for _ in range(n_slots):
        base = sum(_loss(base_R, e, M, gamma) for e in exposures)
        best, best_cell, best_R = 0.0, None, None
        for y, x in cells:
            inside = (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
            R2 = np.where(inside, base_R * (1.0 - relocation_prob), base_R)
            saving = base - sum(_loss(R2, e, M, gamma) for e in exposures)
            if saving > best:
                best, best_cell, best_R = saving, (int(x), int(y)), R2
        if best_cell is None or best <= cost:
            break
        choices.append(ThumperChoice(best_cell, best))
        base_R = best_R
    return choices
