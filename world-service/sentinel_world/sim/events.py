"""World events: the seeded evaluation schedule, scenario files and live injects (M9).

World-owned event types:  storm_front, worm_surge, sensor_spoof, water_diversion, supply_cut.
fraud_burst and ledger_tamper belong to the integrity service; the world
service answers them with status "not_owned" so the frontend routes them there.

Evaluation schedule per 7 sim days (scaled to the run length), drawn from the
seed alone so every policy faces the same events:
  4 storm fronts, 2 worm surges, 3 sensor spoofs, 1 water diversion, 1 supply cut.
Adversary model: two of the spoofs target the sensor nearest an active surge
(an attacker hides activity where it matters); the third targets a sensor that
covers a random spice field.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import yaml

from ..config import CONFIG_DIR, Params
from ..rng import stream
from ..world.entities import World

WORLD_EVENTS = ("storm_front", "worm_surge", "sensor_spoof", "water_diversion", "supply_cut")
FOREIGN_EVENTS = ("fraud_burst", "ledger_tamper")
EDGES = ["n", "s", "e", "w", "ne", "nw", "se", "sw"]

DEFAULTS: dict[str, dict[str, Any]] = {
    "storm_front": {"edge": "ne", "radius": 11.0, "peak": 0.95, "life": 70, "speed": 0.8},
    "worm_surge": {"amp": 2.8, "sigma": 8.0, "ticks": 60, "ramp": 6},
    "sensor_spoof": {"ticks": 60, "value": -0.4},
    "water_diversion": {"ticks": 24, "factor": 3.0},
    "supply_cut": {"ticks": 96},
}


def richest_field(world: World) -> int:
    t = world.terrain
    vals = [t.spice[y, x] * t.field_stock[i] for i, (x, y) in enumerate(t.fields)]
    return int(np.argmax(vals))


def sensor_nearest(world: World, cell: tuple[float, float]) -> str:
    d = [np.hypot(s.cell[0] - cell[0], s.cell[1] - cell[1]) for s in world.sensors]
    return world.sensors[int(np.argmin(d))].id


def schedule_for_seed(seed: int, ticks: int, world: World, p: Params) -> list[dict]:
    g = stream(seed, "schedule")
    scale = ticks / 672.0
    n_storm = max(1, round(4 * scale))
    n_surge = max(1, round(2 * scale))
    n_spoof = max(1, round(3 * scale))
    n_div = max(0, round(1 * scale))
    n_cut = max(0, round(1 * scale))
    lo, hi = 24, max(25, ticks - 48)
    ev: list[dict] = []
    for _ in range(n_storm):
        ev.append({"tick": int(g.integers(lo, hi)), "type": "storm_front",
                   "params": {"edge": EDGES[int(g.integers(0, 8))], "radius": float(g.uniform(9, 14)),
                              "peak": float(g.uniform(0.8, 1.0)), "life": int(g.integers(50, 90)),
                              "speed": float(g.uniform(0.6, 1.0))}})
    fields = world.terrain.fields
    surge_cells = []
    for _ in range(n_surge):
        f = int(g.integers(0, len(fields)))
        cx, cy = float(fields[f][0] + g.uniform(-2, 2)), float(fields[f][1] + g.uniform(-2, 2))
        t0 = int(g.integers(lo, hi))
        surge_cells.append((t0, cx, cy))
        ev.append({"tick": t0, "type": "worm_surge",
                   "params": {"cell": [cx, cy], "amp": float(g.uniform(2.2, 3.0)), "sigma": 8.0, "ticks": 60, "ramp": 6}})
    for i in range(n_spoof):
        if i < len(surge_cells):
            t0, cx, cy = surge_cells[i]
            tick = min(ticks - 2, t0 + int(g.integers(8, 20)))
            sid = sensor_nearest(world, (cx, cy))
        else:
            f = int(g.integers(0, len(fields)))
            sid = sensor_nearest(world, (float(fields[f][0]), float(fields[f][1])))
            tick = int(g.integers(lo, hi))
        ev.append({"tick": tick, "type": "sensor_spoof", "params": {"sensor_id": sid, "ticks": 60, "value": -0.4}})
    outs = world.by_kind("outpost")
    for _ in range(n_div):
        o = outs[int(g.integers(0, len(outs)))]
        ev.append({"tick": int(g.integers(lo, hi)), "type": "water_diversion",
                   "params": {"outpost_id": o.id, "ticks": 24, "factor": 3.0}})
    srcs = world.by_kind("depot")
    for _ in range(n_cut):
        s = srcs[int(g.integers(0, len(srcs)))]
        ev.append({"tick": int(g.integers(lo, hi)), "type": "supply_cut", "params": {"source_id": s.id, "ticks": 96}})
    ev.sort(key=lambda e: (e["tick"], e["type"]))
    return ev


def load_scenario(name: str = "scenario_demo") -> dict:
    with open(CONFIG_DIR / f"{name}.yaml") as f:
        return yaml.safe_load(f)


def fill_defaults(ev_type: str, params: dict | None) -> dict:
    out = dict(DEFAULTS.get(ev_type, {}))
    out.update(params or {})
    return out
