"""Grid path cost and many-to-many shortest paths (PLAN section 4).

c(u -> v) = d(u,v) * (1 + kappa_s |dh|) * (1 + kappa_w S(v)) + beta * R(v)

The graph is 8-connected. Costs depend on the target cell, so the graph is
directed; reverse searches use the transposed graph.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

OFFSETS = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
SQRT2 = float(np.sqrt(2.0))
_OFFSET_INDEX = {o: k for k, o in enumerate(OFFSETS)}


@dataclass
class CostField:
    """Directed 8-connected step costs on an n x n grid."""

    n: int
    step: np.ndarray            # (8, n, n): cost of moving from (y, x) in direction k; inf if off-grid
    graph: csr_matrix
    graph_t: csr_matrix

    @staticmethod
    def build(elevation: np.ndarray, storm: np.ndarray | None, risk: np.ndarray | None,
              kappa_s: float, kappa_w: float, beta: float) -> CostField:
        n = elevation.shape[0]
        S = storm if storm is not None else np.zeros_like(elevation)
        R = risk if risk is not None else np.zeros_like(elevation)
        step = np.full((8, n, n), np.inf)
        srcs, dsts, ws = [], [], []
        idx = np.arange(n * n).reshape(n, n)
        for k, (dx, dy) in enumerate(OFFSETS):
            d = SQRT2 if dx and dy else 1.0
            ys = slice(max(0, -dy), n - max(0, dy))
            xs = slice(max(0, -dx), n - max(0, dx))
            yt = slice(max(0, dy), n - max(0, -dy))
            xt = slice(max(0, dx), n - max(0, -dx))
            dh = np.abs(elevation[yt, xt] - elevation[ys, xs])
            c = d * (1 + kappa_s * dh) * (1 + kappa_w * S[yt, xt]) + beta * R[yt, xt]
            step[k, ys, xs] = c
            srcs.append(idx[ys, xs].ravel())
            dsts.append(idx[yt, xt].ravel())
            ws.append(c.ravel())
        src = np.concatenate(srcs)
        dst = np.concatenate(dsts)
        w = np.concatenate(ws)
        g = csr_matrix((w, (src, dst)), shape=(n * n, n * n))
        return CostField(n, step, g, g.T.tocsr())

    def node(self, cell: tuple[int, int]) -> int:
        x, y = cell
        return int(y) * self.n + int(x)

    def cell(self, node: int) -> tuple[int, int]:
        return int(node % self.n), int(node // self.n)

    def from_sources(self, cells: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
        """Costs (k, n*n) and predecessors from each source cell."""
        if not cells:
            return np.zeros((0, self.n * self.n)), np.zeros((0, self.n * self.n), dtype=int)
        nodes = [self.node(c) for c in cells]
        dist, pred = dijkstra(self.graph, directed=True, indices=nodes, return_predecessors=True)
        return np.atleast_2d(dist), np.atleast_2d(pred)

    def to_targets(self, cells: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
        """Costs (k, n*n) from every node TO each target cell (reverse search)."""
        if not cells:
            return np.zeros((0, self.n * self.n)), np.zeros((0, self.n * self.n), dtype=int)
        nodes = [self.node(c) for c in cells]
        dist, pred = dijkstra(self.graph_t, directed=True, indices=nodes, return_predecessors=True)
        return np.atleast_2d(dist), np.atleast_2d(pred)

    def path_from_pred(self, pred_row: np.ndarray, src: tuple[int, int], dst: tuple[int, int]) -> list[tuple[int, int]]:
        """Path src -> dst from a forward predecessor row rooted at src."""
        s, t = self.node(src), self.node(dst)
        out = [t]
        cur = t
        guard = 0
        while cur != s:
            cur = int(pred_row[cur])
            if cur < 0:
                return []
            out.append(cur)
            guard += 1
            if guard > self.n * self.n:
                return []
        return [self.cell(v) for v in reversed(out)]

    def path_to_target(self, pred_row_rev: np.ndarray, src: tuple[int, int], dst: tuple[int, int]) -> list[tuple[int, int]]:
        """Path src -> dst from a reverse predecessor row rooted at dst (pred points toward dst)."""
        s, t = self.node(src), self.node(dst)
        out = [s]
        cur = s
        guard = 0
        while cur != t:
            cur = int(pred_row_rev[cur])
            if cur < 0:
                return []
            out.append(cur)
            guard += 1
            if guard > self.n * self.n:
                return []
        return [self.cell(v) for v in out]

    def path_cost(self, path: list[tuple[int, int]]) -> float:
        total = 0.0
        for (x0, y0), (x1, y1) in zip(path[:-1], path[1:]):
            d = (x1 - x0, y1 - y0)
            if d == (0, 0):
                continue
            if d in _OFFSET_INDEX:
                total += float(self.step[_OFFSET_INDEX[d], y0, x0])
            else:  # non-adjacent (rounded live position): geometric length as a lower bound
                total += float(np.hypot(*d))
        return total


def blended_risk(R: np.ndarray, R_hi: np.ndarray | None, rho: float) -> np.ndarray:
    """R~ = (1 - rho) R + rho R_hi  (PLAN 4.1 B)."""
    if R_hi is None or rho <= 0:
        return R
    return (1.0 - rho) * R + rho * R_hi
