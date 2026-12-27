"""Training data collection and model training (PLAN 6.2, 6.3, 4.1 B).

Collection: training worlds (seeds 1-60) run under the `collect` policy, which
sends harvesters to random fields so traffic patterns vary. Scheduled storms,
surges, diversions and supply cuts stay; sensor spoofs are removed so the
training labels describe honest telemetry. Every 4 ticks the 14 risk features
are recorded for all cells and the water features for every outpost.

Labels come from the PUBLIC event log after the run (an event in the 3x3
neighbourhood within the next 8 ticks). The hidden process is never read.
"""
from __future__ import annotations

import json
import multiprocessing as _mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

from ..config import ARTIFACTS, Params, seed_range
from ..sim.engine import Engine, reload_models
from ..sim.events import schedule_for_seed
from ..sim.policies import make_policy
from ..world.entities import build_world
from .features import FEATURES
from .risk_model import RiskModel
from .uncertainty import cqr_margin, fit_bin_bound
from .water_model import WaterModel

_CTX = _mp.get_context("spawn")  # fork after OpenMP use can deadlock

@dataclass
class WorldData:
    seed: int
    X: np.ndarray            # (rows, 14) subsampled risk samples
    y: np.ndarray
    w: np.ndarray
    Xw: np.ndarray           # (rows, 8) water samples
    yw: np.ndarray
    full_p: np.ndarray | None = None      # (samples, n*n) model p on the full grid (evaluation only)
    full_y: np.ndarray | None = None      # (samples, n*n) labels on the full grid
    full_seis: np.ndarray | None = None   # (samples, n*n) 3x3 seismic mean (heuristic baseline)


def training_schedule(seed: int, ticks: int, p: Params) -> list[dict]:
    world = build_world(seed, p)
    return [e for e in schedule_for_seed(seed, ticks, world, p) if e["type"] != "sensor_spoof"]


def collect_world(seed: int, ticks: int, negative_subsample: int = 20, keep_full: bool = False,
                  use_model: bool = False) -> WorldData:
    p = Params.load()
    H = p.model.label_horizon
    every = p.model.forecast_every
    hw = p.water.forecast_horizon
    pol = make_policy("collect", shadow_forecast=use_model)
    e = Engine(seed, pol, ticks=ticks, scenario=training_schedule(seed, ticks, p), compute_pareto=False,
               record_internals=True)
    n = e.n
    Xs, ts, Ws, lv, ps, seis3 = [], [], [], [], [], []
    for _ in range(ticks):
        e.step()
        if e.tick % every == 0:
            if not use_model:
                e.nowcast.observe(e.S, e.tick)
            X = e.features_now()
            Xs.append(X)
            ts.append(e.tick)
            fc = e.nowcast.forecast(e.S, [4, 8, 12])
            Ws.append(e.water_features_now(fc))
            lv.append(np.array([[o.level_l, o.cap_l] for o in e.outposts]))
            if keep_full:
                ps.append(e.risk_model.proba(X))
                seis3.append(X[:, FEATURES.index("seis_mean3")].copy())
    # event grids
    E = np.zeros((ticks + 2, n, n), dtype=bool)
    for t, x, y in e.worm_log:
        E[t, y, x] = True
    E3 = np.stack([ndimage.maximum_filter(E[t], size=3, mode="constant") for t in range(ticks + 2)])
    g = np.random.default_rng(seed + 99991)
    Xr, yr, wr, fp, fy, fs = [], [], [], [], [], []
    for k, t in enumerate(ts):
        if t + H > ticks:
            continue
        lab = E3[t + 1:t + H + 1].any(axis=0).ravel()
        if keep_full:
            fp.append(ps[k])
            fy.append(lab)
            fs.append(seis3[k])
        keep = lab | (g.random(lab.shape) < 1.0 / negative_subsample)
        Xr.append(Xs[k][keep])
        yr.append(lab[keep])
        wr.append(np.where(lab[keep], 1.0, float(negative_subsample)))
    # water targets: natural trajectory 24 ticks ahead
    net = np.array([d["net"] for d in e.internals])          # (ticks, outposts), index = tick - 1
    Xw, yw = [], []
    for k, t in enumerate(ts):
        if t + hw > ticks:
            continue
        level, cap = lv[k][:, 0], lv[k][:, 1]
        fut = level + net[t:t + hw].sum(axis=0)
        Xw.append(Ws[k])
        yw.append(np.clip(fut / cap, 0.0, 1.0))
    return WorldData(seed, np.concatenate(Xr), np.concatenate(yr).astype(np.int8), np.concatenate(wr),
                     np.concatenate(Xw), np.concatenate(yw),
                     np.array(fp, dtype=np.float32) if keep_full else None,
                     np.array(fy, dtype=bool) if keep_full else None,
                     np.array(fs, dtype=np.float32) if keep_full else None)


def _collect_args(a):
    return collect_world(*a)


def collect_many(seeds: list[int], ticks: int, keep_full: bool = False, use_model: bool = False,
                 workers: int = 2) -> list[WorldData]:
    p = Params.load()
    args = [(s, ticks, p.model.negative_subsample, keep_full, use_model) for s in seeds]
    with ProcessPoolExecutor(max_workers=workers, mp_context=_CTX) as ex:
        return list(ex.map(_collect_args, args))


def stack(ds: list[WorldData]) -> tuple[np.ndarray, ...]:
    return (np.concatenate([d.X for d in ds]), np.concatenate([d.y for d in ds]), np.concatenate([d.w for d in ds]),
            np.concatenate([d.Xw for d in ds]), np.concatenate([d.yw for d in ds]))


def weighted_quantile(v: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(v[o][np.searchsorted(cw, q * cw[-1])])


def train_risk(Xtr, ytr, wtr, Xva, yva, wva, gva) -> tuple[RiskModel, dict]:
    clf = HistGradientBoostingClassifier(max_iter=25, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0,
                                         early_stopping=False, warm_start=True, random_state=0)
    best, best_it, stall, hist = np.inf, 0, 0, []
    for it in range(25, 301, 25):
        clf.set_params(max_iter=it)
        clf.fit(Xtr, ytr, sample_weight=wtr)
        ll = log_loss(yva, clf.predict_proba(Xva)[:, 1], sample_weight=wva)
        hist.append({"iter": it, "val_logloss": ll})
        if ll < best - 1e-6:
            best, best_it, stall = ll, it, 0
        else:
            stall += 1
            if stall >= 2:
                break
    final = HistGradientBoostingClassifier(max_iter=best_it, learning_rate=0.06, max_leaf_nodes=31,
                                           l2_regularization=1.0, early_stopping=False, random_state=0)
    final.fit(Xtr, ytr, sample_weight=wtr)
    medians = np.array([weighted_quantile(Xtr[:, j], wtr, 0.5) for j in range(Xtr.shape[1])], dtype=np.float32)
    m = RiskModel(final, None, 1.0, None, medians, meta={"best_iter": best_it, "history": hist,
                                                         "train_rows": int(len(ytr)), "features": FEATURES})
    cal = calibrate(m, Xtr, wtr, Xva, yva, wva, gva)
    return m, {"best_iter": best_it, "history": hist, **cal}


def calibrate(m: RiskModel, Xtr, wtr, Xva, yva, wva, gva, min_tail_events: float = 100.0) -> dict:
    """Isotonic calibration on validation worlds, a pooled cap on the top tail, risk scale and bin bound."""
    raw_va = m.clf.predict_proba(Xva)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(raw_va, yva, sample_weight=wva)
    # the last isotonic blocks can rest on a handful of events; cap at the pooled rate of the
    # highest-scored validation samples that together hold at least `min_tail_events` events
    o = np.argsort(-raw_va)
    cum_pos = np.cumsum(yva[o] * wva[o])
    j = int(np.searchsorted(cum_pos, min_tail_events))
    j = min(max(j, 1), len(o) - 1)
    p_cap = float(cum_pos[j] / wva[o][: j + 1].sum())
    m.iso = iso
    m.meta["p_cap"] = p_cap
    p_tr = m.proba(Xtr)
    m.scale = max(weighted_quantile(p_tr, wtr, Params.load().cost.risk_index_q), 1e-6)
    p_va = m.proba(Xva)
    m.bound = fit_bin_bound(p_va, yva.astype(float), wva, bins=10, conf=0.90, groups=gva)
    return {"scale": m.scale, "p_cap": p_cap, "tail_samples": j + 1}


def train_water(Xtr, ytr, Xva, yva) -> tuple[WaterModel, dict]:
    models = {}
    for q in (0.1, 0.5, 0.9):
        r = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=300, learning_rate=0.05,
                                          max_leaf_nodes=31, early_stopping=True, validation_fraction=0.15,
                                          n_iter_no_change=20, random_state=0)
        r.fit(Xtr, ytr)
        models[q] = r
    lo, hi = models[0.1].predict(Xva), models[0.9].predict(Xva)
    margin = cqr_margin(lo, hi, yva, coverage=0.80)
    raw_cov = float(np.mean((yva >= lo) & (yva <= hi)))
    adj_cov = float(np.mean((yva >= lo - margin) & (yva <= hi + margin)))
    m = WaterModel(models, margin, meta={"val_raw_coverage": raw_cov, "val_cqr_coverage": adj_cov})
    return m, {"cqr_margin": margin, "val_raw_coverage": raw_cov, "val_cqr_coverage": adj_cov}


def _gamma_world(seed: int) -> tuple[float, int, float]:
    """Risk exposure (sum of blended risk index over active harvester-ticks on sand) and worm losses."""
    p = Params.load()
    e = Engine(seed, make_policy("collect", shadow_forecast=True), scenario=training_schedule(seed, p.grid.run_ticks, p),
               compute_pareto=False)
    expo, ticks = 0.0, 0
    for _ in range(p.grid.run_ticks):
        e.step()
        for h in e.harvesters:
            if h.status == "ok" and h.task not in ("idle", "airlift"):
                x, y = h.cell
                if not e.world.terrain.rock[y, x]:
                    expo += float(e.R_blend[y, x])
                    ticks += 1
    return expo, e.kpi["lost_worm"], ticks


def fit_gamma(seeds: list[int]) -> dict:
    with ProcessPoolExecutor(max_workers=2, mp_context=_CTX) as ex:
        res = list(ex.map(_gamma_world, seeds))
    expo = sum(r[0] for r in res)
    losses = sum(r[1] for r in res)
    return {"gamma_fitted": losses / max(expo, 1e-9), "risk_ticks": expo, "worm_losses": losses,
            "harvester_ticks": sum(r[2] for r in res), "seeds": seeds}


def main() -> None:
    from threadpoolctl import threadpool_limits

    threadpool_limits(2)          # training benefits from both cores; inference stays single-threaded
    p = Params.load()
    t0 = time.time()
    train_seeds = seed_range(p.seeds.train)
    val_seeds = seed_range(p.seeds.validation)
    assert p.seeds.demo not in train_seeds + val_seeds, "demo seed must never be used for training"
    ticks = p.model.train_ticks
    print(f"collecting {len(train_seeds)} training worlds x {ticks} ticks ...", flush=True)
    tr = collect_many(train_seeds, ticks)
    print(f"  done in {time.time() - t0:.0f}s; collecting {len(val_seeds)} validation worlds ...", flush=True)
    va = collect_many(val_seeds, ticks)
    Xtr, ytr, wtr, Xwtr, ywtr = stack(tr)
    Xva, yva, wva, Xwva, ywva = stack(va)
    base = float((ytr * wtr).sum() / wtr.sum())
    print(f"  risk rows train {len(ytr):,} (positives {int(ytr.sum()):,}, base rate {base:.4f}); val {len(yva):,}", flush=True)
    gva = np.concatenate([np.full(len(d.y), d.seed) for d in va])
    risk, rinfo = train_risk(Xtr, ytr, wtr, Xva, yva, wva, gva)
    risk.meta["base_rate_train"] = base
    risk.save()
    print(f"  risk model: best iter {rinfo['best_iter']}, scale {rinfo['scale']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    water, winfo = train_water(Xwtr, ywtr, Xwva, ywva)
    water.save()
    print(f"  water model: CQR margin {winfo['cqr_margin']:.4f}, val coverage {winfo['val_raw_coverage']:.3f} -> "
          f"{winfo['val_cqr_coverage']:.3f}", flush=True)
    reload_models()
    print("fitting gamma (loss probability per risk-tick) on validation worlds ...", flush=True)
    g = fit_gamma(val_seeds)
    risk = RiskModel.load()
    risk.meta.update(g)
    risk.save()
    reload_models()
    print(f"  gamma = {g['gamma_fitted']:.4f} ({g['worm_losses']} losses over {g['risk_ticks']:.0f} risk-ticks)")
    out = ARTIFACTS / "eval" / "training.json"
    out.write_text(json.dumps({"risk": {**rinfo, "base_rate_train": base, "rows": int(len(ytr))}, "water": winfo,
                               "gamma": g, "train_seeds": [train_seeds[0], train_seeds[-1]],
                               "val_seeds": [val_seeds[0], val_seeds[-1]], "ticks_per_world": ticks,
                               "seconds": time.time() - t0}, indent=2))
    print(f"training finished in {time.time() - t0:.0f}s")


def recalibrate() -> None:
    """Refit calibration, cap, scale and bound for the saved classifier (no tree retraining)."""
    p = Params.load()
    m = RiskModel.load()
    tr = collect_many(seed_range(p.seeds.train)[:20], p.model.train_ticks)
    va = collect_many(seed_range(p.seeds.validation), p.model.train_ticks)
    Xtr, _, wtr, _, _ = stack(tr)
    Xva, yva, wva, _, _ = stack(va)
    gva = np.concatenate([np.full(len(d.y), d.seed) for d in va])
    info = calibrate(m, Xtr, wtr, Xva, yva, wva, gva)
    m.save()
    reload_models()
    print("recalibrated:", info)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--recalibrate":
        recalibrate()
    else:
        sys.exit(main())
