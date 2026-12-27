"""Search scenario parameters (never policy code) for the demo narrative (PLAN section 8).

Wanted: under baseline a harvester is lost near the surge; under sentinel_full no harvester is lost
and the spoof is caught within 3 ticks; ideally sentinel_no_trust loses one near the surge after the spoof.
Prints candidates; the chosen one is written to config/scenario_demo.yaml by hand.
"""
import itertools
import math
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def run(args):
    from sentinel_world.sim.engine import Engine
    from sentinel_world.sim.events import load_scenario
    amp, sigma, field, dx, pol = args
    dy = 0
    sc = load_scenario()
    from sentinel_world.config import Params
    from sentinel_world.world.entities import build_world
    w = build_world(int(sc["seed"]), Params.load())
    fx, fy = w.terrain.fields[field]
    cell = [float(fx + dx), float(fy + dy)]
    from sentinel_world.sim.events import sensor_nearest
    sid = sensor_nearest(w, (fx, fy))
    ev = []
    for e in sc["events"]:
        if e.get("owner", "world") != "world":
            continue
        e = dict(e, params=dict(e.get("params", {})))
        if e["type"] == "worm_surge":
            e["params"].update(amp=amp, sigma=sigma, cell=cell)
        if e["type"] == "sensor_spoof":
            e["params"].update(sensor_id=sid)
        ev.append(e)
    eng = Engine(int(sc["seed"]), pol, scenario=ev, ticks=int(sc["ticks"]))
    eng.run(keep_frames=False)
    near = [(h.id, h.lost_tick) for h in eng.harvesters if h.status == "lost"
            and math.hypot(h.pos[0] - cell[0], h.pos[1] - cell[1]) <= 8 and h.lost_tick > 150]
    allloss = [(h.id, h.lost_tick) for h in eng.harvesters if h.status == "lost"]
    lat = [c["latency_ticks"] for c in eng.spoof_catches]
    return (amp, sigma, field, dx, pol, near, allloss, lat, round(eng.kpi["spice_delivered_t"], 1))


if __name__ == "__main__":
    grid = list(itertools.product([3.5, 4.0], [8.0], range(14), [0]))
    jobs = [(a, s, f, d, p) for a, s, f, d in grid for p in ("baseline", "sentinel_no_trust", "sentinel_full")]
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(run, jobs))
    by = {}
    for r in res:
        by.setdefault(r[:4], {})[r[4]] = r
    for key, d in by.items():
        b, n, f = d["baseline"], d["sentinel_no_trust"], d["sentinel_full"]
        ok = bool(b[5]) and not f[6] and f[7] and max(f[7]) <= 3
        bonus = any(t > 200 for _, t in n[5])
        print(("OK " if ok else "   ") + ("+" if bonus else " "), key, "| base near", b[5], "| no_trust near", n[5], "all", n[6],
              "| full all", f[6], "lat", f[7])
