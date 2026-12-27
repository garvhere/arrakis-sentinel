"""8-connected A* on a CostField with an octile heuristic.

Every step costs at least its geometric length (all multipliers >= 1 and the
risk term >= 0), so the octile distance is admissible and A* is optimal.
"""
from __future__ import annotations

import heapq

import numpy as np

from .costs import OFFSETS, SQRT2, CostField


def octile(a: tuple[int, int], b: tuple[int, int]) -> float:
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    return (SQRT2 - 1.0) * min(dx, dy) + max(dx, dy)


def astar(cf: CostField, start: tuple[int, int], goal: tuple[int, int], h_scale: float = 1.0) -> tuple[list[tuple[int, int]], float]:
    """Return (path including both ends, cost). Empty path and inf if unreachable."""
    n = cf.n
    if start == goal:
        return [start], 0.0
    g = np.full((n, n), np.inf)
    parent = -np.ones((n, n), dtype=np.int64)
    closed = np.zeros((n, n), dtype=bool)
    sx, sy = start
    g[sy, sx] = 0.0
    heap: list[tuple[float, float, int, int]] = [(octile(start, goal) * h_scale, 0.0, sx, sy)]
    step = cf.step
    gx, gy = goal
    while heap:
        f, gc, x, y = heapq.heappop(heap)
        if closed[y, x]:
            continue
        closed[y, x] = True
        if x == gx and y == gy:
            break
        for k, (dx, dy) in enumerate(OFFSETS):
            nx, ny = x + dx, y + dy
            if nx < 0 or ny < 0 or nx >= n or ny >= n or closed[ny, nx]:
                continue
            ng = gc + step[k, y, x]
            if ng < g[ny, nx]:
                g[ny, nx] = ng
                parent[ny, nx] = y * n + x
                hx, hy = abs(nx - gx), abs(ny - gy)
                h = ((SQRT2 - 1.0) * min(hx, hy) + max(hx, hy)) * h_scale
                heapq.heappush(heap, (ng + h, ng, nx, ny))
    if not np.isfinite(g[gy, gx]):
        return [], float("inf")
    path = [(gx, gy)]
    cur = gy * n + gx
    while cur != sy * n + sx:
        cur = int(parent[cur // n, cur % n])
        path.append((cur % n, cur // n))
    path.reverse()
    return path, float(g[gy, gx])
