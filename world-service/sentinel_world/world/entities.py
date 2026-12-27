"""Entity roster and the static world (PLAN 6.1).

IDs and names come from config/entities.yaml (the team's shared list).
Positions come from the seed. Engine and planners use kind keys only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import Params, load_entities
from ..rng import stream
from .terrain import Terrain, build_terrain


@dataclass
class Site:
    id: str
    kind: str
    name: str
    cell: tuple[int, int]          # (x, y)
    attrs: dict = field(default_factory=dict)


@dataclass
class World:
    seed: int
    terrain: Terrain
    sites: list[Site]              # static sites: outposts, refineries, depots, vendors, brokers
    harvesters: list[Site]         # start positions
    carriers: list[Site]
    rescuers: list[Site]
    sensors: list[Site]

    def by_kind(self, kind: str) -> list[Site]:
        return [s for s in self.sites if s.kind == kind]

    def all_entities(self) -> list[Site]:
        return self.sites + self.harvesters + self.carriers + self.rescuers + self.sensors


def _pick_separated(rng: np.random.Generator, cands: np.ndarray, k: int, min_sep: float,
                    taken: list[tuple[int, int]] | None = None, taken_sep: float = 3.0) -> list[tuple[int, int]]:
    """Pick k cells (x, y) from candidate (y, x) array with pairwise separation, relaxing if needed."""
    taken = taken or []
    sep = min_sep
    while sep >= 2:
        for _ in range(60):
            order = rng.permutation(len(cands))
            out: list[tuple[int, int]] = []
            for i in order:
                y, x = int(cands[i][0]), int(cands[i][1])
                if all((x - a) ** 2 + (y - b) ** 2 >= sep**2 for a, b in out) and all(
                    (x - a) ** 2 + (y - b) ** 2 >= taken_sep**2 for a, b in taken
                ):
                    out.append((x, y))
                    if len(out) == k:
                        return out
        sep -= 1
    raise RuntimeError("could not place sites")


def build_world(seed: int, p: Params) -> World:
    terrain = build_terrain(seed, p)
    rng = stream(seed, "roster")
    ent = load_entities()
    n = terrain.size
    rock_cells = np.argwhere(terrain.rock)
    # rock cells that touch sand: good for refineries, depots and vendors (reachable)
    from scipy import ndimage

    edge = terrain.rock & ndimage.binary_dilation(~terrain.rock, iterations=1)
    edge_cells = np.argwhere(edge)

    taken: list[tuple[int, int]] = []
    sites: list[Site] = []

    def add(kind: str, cells: list[tuple[int, int]], extra=None):
        names = ent[kind]
        for i, c in enumerate(cells):
            sid, nm = names[i]
            attrs = extra(i) if extra else {}
            sites.append(Site(sid, kind, nm, c, attrs))
            taken.append(c)

    w = p.world
    out_cells = _pick_separated(rng, rock_cells, w.outposts, w.outpost_min_sep)
    pops = rng.integers(w.outpost_pop[0], w.outpost_pop[1] + 1, size=w.outposts)
    add("outpost", out_cells, lambda i: {"pop": int(pops[i])})
    add("refinery", _pick_separated(rng, edge_cells, w.refineries, 20, taken))
    add("depot", _pick_separated(rng, edge_cells, w.depots, 14, taken))
    add("vendor", _pick_separated(rng, edge_cells, w.water_vendors, 8, taken))
    add("broker", _pick_separated(rng, edge_cells, w.spice_brokers, 8, taken))

    starts = [s.cell for s in sites if s.kind in ("refinery", "depot")]
    harvesters = [Site(ent["harvester"][i][0], "harvester", ent["harvester"][i][1], starts[i % len(starts)])
                  for i in range(w.harvesters)]
    depots = [s.cell for s in sites if s.kind == "depot"]
    carriers = [Site(ent["carrier"][i][0], "carrier", ent["carrier"][i][1], depots[i % len(depots)])
                for i in range(w.carriers)]
    rescuers = [Site(ent["rescuer"][i][0], "rescuer", ent["rescuer"][i][1], depots[i % len(depots)])
                for i in range(w.rescuers)]

    # sensors: jittered 6 x 4 grid, then moved so every spice field has one within 4 cells
    sx, sy = p.sensors.count_x, p.sensors.count_y
    pos: list[list[int]] = []
    for j in range(sy):
        for i in range(sx):
            x = (i + 0.5) * n / sx + rng.uniform(-2.5, 2.5)
            y = (j + 0.5) * n / sy + rng.uniform(-2.5, 2.5)
            pos.append([int(np.clip(round(x), 1, n - 2)), int(np.clip(round(y), 1, n - 2))])
    sp = np.array(pos)
    locked: set[int] = set()
    rad = p.sensors.field_cover_radius
    for fx, fy in terrain.fields:
        d = np.hypot(sp[:, 0] - fx, sp[:, 1] - fy)
        if d.min() <= rad:
            locked.add(int(d.argmin()))
            continue
        order = np.argsort(d)
        for k in order:
            if int(k) not in locked:
                ang = rng.uniform(0, 2 * np.pi)
                r = rng.uniform(1.0, 2.5)
                sp[k] = [int(np.clip(round(fx + r * np.cos(ang)), 0, n - 1)), int(np.clip(round(fy + r * np.sin(ang)), 0, n - 1))]
                locked.add(int(k))
                break
    sensors = [Site(f"SEN-{i + 1:02d}", "sensor", f"Pylon {i + 1:02d}", (int(sp[i, 0]), int(sp[i, 1])))
               for i in range(len(sp))]
    return World(seed, terrain, sites, harvesters, carriers, rescuers, sensors)
