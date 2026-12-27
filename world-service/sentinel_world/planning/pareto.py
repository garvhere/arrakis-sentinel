"""Pareto plan picker (PLAN 4.1 E).

Sweep (beta, profit weight) over a 5 x 5 grid, solve assignment and routing for
each, record expected tonnes, expected loss and water use, keep non-dominated
plans (more tonnes, less loss, less water).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class ParetoPoint:
    beta: float
    profit_weight: float
    exp_tonnes: float
    exp_loss: float          # expected harvesters lost on the planned sorties
    water_use: float         # litres of crew water for the planned sorties
    dominated: bool = False


def dominates(a: ParetoPoint, b: ParetoPoint) -> bool:
    ge = a.exp_tonnes >= b.exp_tonnes and a.exp_loss <= b.exp_loss and a.water_use <= b.water_use
    gt = a.exp_tonnes > b.exp_tonnes or a.exp_loss < b.exp_loss or a.water_use < b.water_use
    return ge and gt


def mark_dominated(points: list[ParetoPoint]) -> list[ParetoPoint]:
    for p in points:
        p.dominated = any(dominates(q, p) for q in points if q is not p)
    return points


def sweep(solve: Callable[[float, float], tuple[float, float, float]], betas: list[float],
          weights: list[float]) -> list[ParetoPoint]:
    pts = []
    for b in betas:
        for w in weights:
            t, loss, wu = solve(b, w)
            pts.append(ParetoPoint(b, w, t, loss, wu))
    mark_dominated(pts)
    # de-duplicate identical outcomes, keep the first
    seen = set()
    out = []
    for p in pts:
        if p.dominated:
            continue
        key = (round(p.exp_tonnes, 3), round(p.exp_loss, 4), round(p.water_use, 1))
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out
