"""Three-policy ablation and feature evaluations for the world service (M11, PLAN 6.6, 6.7).

Runs (672 ticks each, events from the seed alone so every arm faces the same events):
  main         baseline, sentinel_no_trust, sentinel_full  x seeds 71-90  (calibrated difficulty)
  sensitivity  the same three policies x seeds 71-80 at 0.5x and 2x the worm base rate
  robustness   sentinel_full with rho 0.5 vs rho 0, true worm rate x1.5, seeds 71-80
  thumper      sentinel_full with and without thumpers, seeds 71-90
  rescue       sentinel_full with and without rescue dispatch, seeds 71-90
Statistics: mean and 95% bootstrap interval (10,000 resamples) per KPI and arm; paired
differences against the reference arm. Writes artifacts/eval/ablation.json.
The baseline, the KPIs and the gate are never changed to improve results.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sentinel_world.config import ARTIFACTS, Params, seed_range  # noqa: E402

KPIS = ["spice_delivered_t", "harvesters_lost", "water_shortage_hours", "net_profit", "revenue", "fuel",
        "replacement", "thumpers", "shortage_penalty", "water_purchase", "harvesters_saved", "spoofs_caught",
        "thumpers_deployed", "worm_events", "water_per_kg"]
# direction: +1 higher is better, -1 lower is better
GATE_KPIS = {"spice_delivered_t": +1, "harvesters_lost": -1, "water_shortage_hours": -1}


def run_one(args: tuple) -> dict:
    seed, pol, changes, overrides = args
    from sentinel_world.sim.engine import Engine
    from sentinel_world.sim.policies import make_policy

    e = Engine(seed, make_policy(pol, **changes), overrides=overrides, compute_pareto=False)
    e.run(keep_frames=False)
    k, m = e.kpis(), e.kpis_solari()
    out = {key: (k.get(key) if key in k else m.get(key)) for key in KPIS}
    out["thumpers"] = m["thumpers"]
    return {"seed": seed, **{kk: float(v) for kk, v in out.items()}}


def boot_mean(x: np.ndarray, rng: np.random.Generator, n: int = 10_000) -> tuple[float, float, float]:
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarise(arms: dict[str, list[dict]], ref: str, rng: np.random.Generator) -> dict:
    out = {"arms": {}, "paired_vs": ref, "paired": {}}
    seeds = [r["seed"] for r in arms[ref]]
    for name, rows in arms.items():
        rows = sorted(rows, key=lambda r: r["seed"])
        out["arms"][name] = {k: dict(zip(("mean", "lo", "hi"), boot_mean(np.array([r[k] for r in rows]), rng)))
                             for k in KPIS}
        out["arms"][name]["per_seed"] = rows
        if name != ref:
            refrows = {r["seed"]: r for r in arms[ref]}
            pd = {}
            for k in KPIS:
                d = np.array([r[k] - refrows[r["seed"]][k] for r in rows if r["seed"] in refrows])
                mean, lo, hi = boot_mean(d, rng)
                pd[k] = {"mean": mean, "lo": lo, "hi": hi, "excludes_zero": bool(lo > 0 or hi < 0)}
            out["paired"][name] = pd
    out["seeds"] = seeds
    return out


def gate(main: dict) -> dict:
    pd = main["paired"]["sentinel_full"]
    wins, sig = [], []
    for k, sgn in GATE_KPIS.items():
        better = sgn * pd[k]["mean"] > 0
        if better:
            wins.append(k)
            if pd[k]["excludes_zero"]:
                sig.append(k)
    return {"world_kpis": list(GATE_KPIS), "wins": wins, "significant_wins": sig,
            "note": "Team gate (PLAN 6.6): Sentinel full beats baseline on at least 3 of 4 KPIs with the paired "
                    "interval excluding zero on at least 2. Three KPIs are world-side; fraud loss comes from the "
                    "integrity service. World-side pass condition used here: at least 2 of 3 wins, at least 2 significant.",
            "world_side_pass": len(wins) >= 2 and len(sig) >= 2}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="3 seeds per arm, main ablation only")
    a = ap.parse_args()
    p = Params.load()
    test = seed_range(p.seeds.test)
    t10 = test[:10]
    if a.quick:
        test, t10 = test[:3], test[:3]
    jobs: dict[str, list[tuple]] = {}
    for pol in ("baseline", "sentinel_no_trust", "sentinel_full"):
        jobs[f"main/{pol}"] = [(s, pol, {}, {}) for s in test]
    if not a.quick:
        for mult in (0.5, 2.0):
            for pol in ("baseline", "sentinel_no_trust", "sentinel_full"):
                jobs[f"sens{mult}/{pol}"] = [(s, pol, {}, {"worm.rate_multiplier": mult}) for s in t10]
        jobs["robust/rho0.5"] = [(s, "sentinel_full", {}, {"worm.rate_multiplier": 1.5, "cost.rho": 0.5}) for s in t10]
        jobs["robust/rho0"] = [(s, "sentinel_full", {}, {"worm.rate_multiplier": 1.5, "cost.rho": 0.0}) for s in t10]
        jobs["thumper/off"] = [(s, "sentinel_full", {"thumpers": False}, {}) for s in test]
        jobs["rescue/off"] = [(s, "sentinel_full", {"rescue": False}, {}) for s in test]
    flat = [(k, j) for k, js in jobs.items() for j in js]
    t0 = time.time()
    print(f"running {len(flat)} simulations ...", flush=True)
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(run_one, [j for _, j in flat], chunksize=2))
    by: dict[str, list[dict]] = {}
    for (k, _), r in zip(flat, res):
        by.setdefault(k, []).append(r)
    rng = np.random.default_rng(20270106)
    out: dict = {"generated_by": "scripts/run_ablation.py", "ticks": p.grid.run_ticks, "seconds": None}
    main_arms = {pol: by[f"main/{pol}"] for pol in ("baseline", "sentinel_no_trust", "sentinel_full")}
    out["main"] = summarise(main_arms, "baseline", rng)
    out["main"]["vs_no_trust"] = summarise({"sentinel_no_trust": main_arms["sentinel_no_trust"],
                                            "sentinel_full": main_arms["sentinel_full"]}, "sentinel_no_trust", rng)["paired"]
    out["gate"] = gate(out["main"])
    if not a.quick:
        for mult in (0.5, 2.0):
            out[f"sensitivity_{mult}x"] = summarise({pol: by[f"sens{mult}/{pol}"] for pol in
                                                     ("baseline", "sentinel_no_trust", "sentinel_full")}, "baseline", rng)
        out["robustness"] = summarise({"rho0": by["robust/rho0"], "rho0.5": by["robust/rho0.5"]}, "rho0", rng)
        out["thumper"] = summarise({"off": by["thumper/off"], "on": main_arms["sentinel_full"]}, "off", rng)
        out["rescue"] = summarise({"off": by["rescue/off"], "on": main_arms["sentinel_full"]}, "off", rng)
    out["assumptions"] = {"spice_price": p.profit.spice_price, "machine_loads": p.profit.machine_loads,
                          "c_fuel": p.profit.c_fuel, "shortage_penalty_per_outpost_hour": p.profit.shortage_penalty,
                          "thumper_cost": p.thumper.cost, "water_price_per_kl": p.profit.water_price_per_kl,
                          "note": "fraud loss is excluded here; it is reported by the integrity service"}
    out["seconds"] = round(time.time() - t0, 1)
    dest = ARTIFACTS / "eval" / ("ablation_quick.json" if a.quick else "ablation.json")
    dest.write_text(json.dumps(out, indent=2))
    g = out["gate"]
    m = out["main"]["arms"]
    for pol in ("baseline", "sentinel_no_trust", "sentinel_full"):
        print(f"{pol:18s} spice {m[pol]['spice_delivered_t']['mean']:7.1f} t  lost {m[pol]['harvesters_lost']['mean']:.2f}  "
              f"short {m[pol]['water_shortage_hours']['mean']:5.1f} h  net {m[pol]['net_profit']['mean']:10,.0f}")
    print(f"world-side gate: wins {g['wins']}, significant {g['significant_wins']}, pass={g['world_side_pass']}  "
          f"({out['seconds']}s)")


if __name__ == "__main__":
    main()
