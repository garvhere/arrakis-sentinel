"""Model metrics on held-out test worlds (PLAN 6.2, 6.3, 6.7). Writes artifacts/eval/{risk,water,storm}.json.

Targets are reported next to actual values; they are never edited to fit.
"""
from __future__ import annotations

import json
import multiprocessing as _mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ..config import ARTIFACTS, Params, seed_range
from ..ml.storm import StormNowcaster
from ..sim.engine import Engine
from .features import FEATURES
from .risk_model import RiskModel
from .train import collect_many, stack, training_schedule
from .water_model import WaterModel

_CTX = _mp.get_context("spawn")  # fork after OpenMP use can deadlock

TARGETS = {
    "roc_auc": ">= 0.85",
    "pr_auc_over_base": ">= 5x base rate",
    "calibration_error_over_base": "<= 0.25",
    "hotspot_recall_top5pct": ">= 0.50",
    "brier": "lower than climatology",
    "water_p50_mae": "<= 0.08 of capacity",
    "water_band_coverage": "0.75 to 0.85 (after CQR: 0.78 to 0.82)",
}


def calibration_bins(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict]:
    o = np.argsort(p)
    out = []
    for chunk in np.array_split(o, bins):
        out.append({"pred": float(p[chunk].mean()), "obs": float(y[chunk].mean()), "n": int(len(chunk)),
                    "p_lo": float(p[chunk].min()), "p_hi": float(p[chunk].max())})
    return out


def eval_risk(full_p: np.ndarray, full_y: np.ndarray, full_seis: np.ndarray, model: RiskModel,
              Xs: np.ndarray, ys: np.ndarray, ws: np.ndarray) -> dict:
    p = full_p.ravel().astype(float)
    y = full_y.ravel().astype(float)
    base = float(y.mean())
    auc = float(roc_auc_score(y, p))
    ap = float(average_precision_score(y, p))
    cal = calibration_bins(p, y)
    cal_err = float(np.mean([abs(b["pred"] - b["obs"]) for b in cal]) / base)
    brier = float(np.mean((p - y) ** 2))
    brier_clim = float(np.mean((base - y) ** 2))
    # hotspot recall: share of positive cells inside the top 5% risk cells of their sample tick
    k = int(round(0.05 * full_p.shape[1]))
    top = np.argpartition(-full_p, k, axis=1)[:, :k]
    hit = np.take_along_axis(full_y, top, axis=1).sum()
    recall = float(hit / max(1, full_y.sum()))
    # heuristic baseline: 3x3 seismic mean above 1.5 standard deviations
    s = full_seis.ravel().astype(float)
    thr = 1.5 * s.std() + s.mean()
    flag = s > thr
    heur = {"roc_auc": float(roc_auc_score(y, s)), "pr_auc": float(average_precision_score(y, s)),
            "flag_share": float(flag.mean()), "flag_recall": float((flag & (y > 0)).sum() / max(1, y.sum())),
            "flag_precision": float((flag & (y > 0)).sum() / max(1, flag.sum()))}
    top_s = np.argpartition(-full_seis, k, axis=1)[:, :k]
    heur["hotspot_recall_top5pct"] = float(np.take_along_axis(full_y, top_s, axis=1).sum() / max(1, full_y.sum()))
    # upper bound coverage per validation bin, measured on test
    b = model.bound
    bins = []
    viol = 0
    for i in range(len(b.upper)):
        lo_e, hi_e = b.edges[i], b.edges[i + 1]
        m = (p >= lo_e) & (p <= hi_e) if i == len(b.upper) - 1 else (p >= lo_e) & (p < hi_e)
        n = int(m.sum())
        obs = float(y[m].mean()) if n else 0.0
        # allow sampling noise: the observed rate's own 90% CP lower limit must stay at or below the bound
        k_obs = float(y[m].sum())
        lower = 0.0 if n == 0 or k_obs == 0 else float(clopper_pearson_lower(k_obs, n))
        v = lower > b.upper[i]
        viol += int(v)
        bins.append({"p_lo": float(lo_e), "p_hi": float(hi_e), "n": n, "observed_rate": obs,
                     "upper_bound": float(b.upper[i]), "violated": bool(v)})
    # permutation importance on the weighted subsample (AUC drop)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(ys), size=min(200_000, len(ys)), replace=False)
    Xs_, ys_, ws_ = Xs[sub], ys[sub], ws[sub]
    base_auc = roc_auc_score(ys_, model.proba(Xs_), sample_weight=ws_)
    imp = {}
    for j, name in enumerate(FEATURES):
        Xp = Xs_.copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        imp[name] = float(base_auc - roc_auc_score(ys_, model.proba(Xp), sample_weight=ws_))
    return {
        "test_cells": int(len(y)), "positives": int(y.sum()), "base_rate": base,
        "roc_auc": auc, "pr_auc": ap, "pr_auc_over_base": ap / base,
        "calibration_error_over_base": cal_err, "calibration_curve": cal,
        "hotspot_recall_top5pct": recall,
        "brier": brier, "brier_climatology": brier_clim, "brier_skill": 1 - brier / brier_clim,
        "climatology": {"roc_auc": 0.5, "pr_auc": base, "brier": brier_clim},
        "heuristic_seismic_1p5sd": heur,
        "upper_bound": {"bins": bins, "bins_violated": viol, "share_violated": viol / len(bins)},
        "permutation_importance_auc_drop": dict(sorted(imp.items(), key=lambda kv: -kv[1])),
        "targets": {k: TARGETS[k] for k in ("roc_auc", "pr_auc_over_base", "calibration_error_over_base",
                                            "hotspot_recall_top5pct", "brier")},
        "model": {"best_iter": model.meta.get("best_iter"), "scale": model.scale,
                  "gamma_fitted": model.meta.get("gamma_fitted")},
    }


def clopper_pearson_lower(k: float, n: float, conf: float = 0.90) -> float:
    from scipy.stats import beta

    if k <= 0:
        return 0.0
    return float(beta.ppf(1 - conf, k, n - k + 1))


def eval_water(Xw: np.ndarray, yw: np.ndarray, model: WaterModel) -> dict:
    lo, mid, hi = model.predict(Xw)
    raw_lo = np.clip(model.models[0.1].predict(Xw), 0, 1)
    raw_hi = np.clip(model.models[0.9].predict(Xw), 0, 1)
    persistence = np.abs(Xw[:, 0] - yw).mean()
    return {"samples": int(len(yw)), "p50_mae": float(np.abs(mid - yw).mean()),
            "persistence_mae": float(persistence),
            "coverage_raw": float(np.mean((yw >= raw_lo) & (yw <= raw_hi))),
            "coverage_cqr": float(np.mean((yw >= lo) & (yw <= hi))),
            "band_width_mean": float((hi - lo).mean()), "cqr_margin": model.margin,
            "targets": {"p50_mae": TARGETS["water_p50_mae"], "coverage": TARGETS["water_band_coverage"]}}


def _storm_world(seed: int) -> dict:
    p = Params.load()
    e = Engine(seed, "collect", scenario=training_schedule(seed, p.grid.run_ticks, p), compute_pareto=False)
    nc = StormNowcaster(e.n)
    hist: list[np.ndarray] = []
    preds: dict[int, list[tuple[int, np.ndarray]]] = {4: [], 8: [], 12: []}
    for _ in range(p.grid.run_ticks):
        e.step()
        hist.append(e.S.copy())
        if e.tick % 4 == 0 and e.S.max() > 0.1:
            nc.observe(e.S, e.tick)
            fc = nc.forecast(e.S, [4, 8, 12])
            for k in preds:
                preds[k].append((e.tick, fc[k]))
    err = {}
    for k, lst in preds.items():
        m_fc, m_per = [], []
        for t, f in lst:
            if t - 1 + k < len(hist):
                act = hist[t - 1 + k]
                mask = (act > 0.1) | (f > 0.1) | (hist[t - 1] > 0.1)
                if mask.any():
                    m_fc.append(np.abs(f - act)[mask].mean())
                    m_per.append(np.abs(hist[t - 1] - act)[mask].mean())
        err[k] = (float(np.mean(m_fc)) if m_fc else None, float(np.mean(m_per)) if m_per else None, len(m_fc))
    return err


def eval_storm(seeds: list[int]) -> dict:
    with ProcessPoolExecutor(max_workers=2, mp_context=_CTX) as ex:
        res = list(ex.map(_storm_world, seeds))
    out = {}
    for k in (4, 8, 12):
        f = [r[k][0] for r in res if r[k][0] is not None]
        pe = [r[k][1] for r in res if r[k][1] is not None]
        out[f"+{k}"] = {"nowcast_mae": float(np.mean(f)), "persistence_mae": float(np.mean(pe)),
                        "samples": int(sum(r[k][2] for r in res))}
    return out


def main() -> None:
    p = Params.load()
    t0 = time.time()
    test = seed_range(p.seeds.test)[:10]       # 71-80 for model metrics
    model = RiskModel.load()
    if model.is_stub:
        raise SystemExit("no trained risk model: run `make train` first")
    print(f"collecting test worlds {test[0]}-{test[-1]} with the trained model ...", flush=True)
    ds = collect_many(test, p.model.train_ticks, keep_full=True, use_model=True)
    Xs, ys, ws, Xw, yw = stack(ds)
    full_p = np.concatenate([d.full_p for d in ds])
    full_y = np.concatenate([d.full_y for d in ds])
    full_s = np.concatenate([d.full_seis for d in ds])
    risk = eval_risk(full_p, full_y, full_s, model, Xs, ys, ws)
    risk["seeds"] = test
    out = ARTIFACTS / "eval"
    out.mkdir(parents=True, exist_ok=True)
    (out / "risk.json").write_text(json.dumps(risk, indent=2))
    print(f"  risk: AUC {risk['roc_auc']:.3f}, PR-AUC/base {risk['pr_auc_over_base']:.1f}, "
          f"cal err {risk['calibration_error_over_base']:.3f}, hotspot recall {risk['hotspot_recall_top5pct']:.3f}, "
          f"Brier skill {risk['brier_skill']:.3f}", flush=True)
    water = eval_water(Xw, yw, WaterModel.load())
    water["seeds"] = test
    (out / "water.json").write_text(json.dumps(water, indent=2))
    print(f"  water: p50 MAE {water['p50_mae']:.4f} (persistence {water['persistence_mae']:.4f}), "
          f"coverage raw {water['coverage_raw']:.3f}, CQR {water['coverage_cqr']:.3f}", flush=True)
    storm = eval_storm(test)
    (out / "storm.json").write_text(json.dumps({"seeds": test, "horizons": storm}, indent=2))
    print("  storm nowcast:", {k: round(v["nowcast_mae"], 4) for k, v in storm.items()},
          "persistence:", {k: round(v["persistence_mae"], 4) for k, v in storm.items()})
    print(f"model evaluation finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
