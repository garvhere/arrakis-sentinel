"""Rescue dispatch with hard arrival deadlines (PLAN 4.1 F).

Cost of rescuer r for harvester h is flight time (ticks). A pair is feasible
only if flight time <= deadline. Hungarian method with infeasible pairs priced
at a large constant: this maximises the number saved, then minimises total
flight time.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Alert:
    harvester: int
    cell: tuple[float, float]
    deadline: int


@dataclass
class RescueResult:
    assignments: list[tuple[int, int, int]]     # (rescuer index, harvester index, eta ticks)
    unsaved: list[tuple[int, int]]              # (harvester index, shortfall ticks)


def flight_ticks(a: tuple[float, float], b: tuple[float, float], speed: float) -> int:
    return int(math.ceil(math.hypot(a[0] - b[0], a[1] - b[1]) / speed - 1e-9))


def dispatch(rescuers: list[tuple[float, float]], alerts: list[Alert], speed: float, big: float = 1e6) -> RescueResult:
    if not alerts:
        return RescueResult([], [])
    if not rescuers:
        return RescueResult([], [(a.harvester, a.deadline + 1) for a in alerts])
    _R, _A = len(rescuers), len(alerts)
    ft = np.array([[flight_ticks(r, a.cell, speed) for a in alerts] for r in rescuers], dtype=float)
    dl = np.array([a.deadline for a in alerts], dtype=float)
    feas = ft <= dl[None, :]
    cost = np.where(feas, ft, big)
    rows, cols = linear_sum_assignment(cost)
    assigned: list[tuple[int, int, int]] = []
    saved = set()
    for r, c in zip(rows, cols):
        if feas[r, c]:
            assigned.append((int(r), alerts[c].harvester, int(ft[r, c])))
            saved.add(int(c))
    unsaved = []
    for c, a in enumerate(alerts):
        if c not in saved:
            shortfall = int(max(1, ft[:, c].min() - a.deadline))
            unsaved.append((a.harvester, shortfall))
    return RescueResult(assigned, unsaved)
