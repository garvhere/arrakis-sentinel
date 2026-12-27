"""Uncertainty for the planner (PLAN 4.1 B).

Risk: plain split conformal degenerates on binary labels, so the bound is
bin-based. Group validation samples into equal-count bins of predicted
probability and take the one-sided 90% Clopper-Pearson upper limit of the
observed event rate in each bin.

Water: conformalised quantile regression (CQR) on the p10-p90 band.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import beta


def clopper_pearson_upper(k: float, n: float, conf: float = 0.90) -> float:
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta.ppf(conf, k + 1, n - k))


@dataclass
class BinBound:
    edges: np.ndarray        # (B+1,) probability edges
    upper: np.ndarray        # (B,) upper bound per bin (monotone non-decreasing)
    rate: np.ndarray         # (B,) observed weighted rate per bin
    n_eff: np.ndarray        # (B,) effective sample counts

    def __call__(self, p: np.ndarray) -> np.ndarray:
        idx = np.clip(np.searchsorted(self.edges, p, side="right") - 1, 0, len(self.upper) - 1)
        return np.maximum(p, self.upper[idx])

    def to_dict(self) -> dict:
        return {"edges": self.edges.tolist(), "upper": self.upper.tolist(), "rate": self.rate.tolist(),
                "n_eff": self.n_eff.tolist()}

    @staticmethod
    def from_dict(d: dict) -> BinBound:
        return BinBound(np.array(d["edges"]), np.array(d["upper"]), np.array(d["rate"]), np.array(d["n_eff"]))


def fit_bin_bound(p: np.ndarray, y: np.ndarray, w: np.ndarray, bins: int = 10, conf: float = 0.90,
                  groups: np.ndarray | None = None, n_boot: int = 2000, seed: int = 0) -> BinBound:
    """Equal-count bins (by effective weight) of predicted p; upper bound of the weighted event rate per bin.

    The bound is the largest of: the one-sided Clopper-Pearson limit (sampling noise) and, when `groups`
    (world ids) are given, the `conf` quantile of the bin rate under a bootstrap over worlds and the
    `conf` quantile of single-world rates (a predictive bound for one new world). Without the world
    terms the bound only describes sampling noise and is far too tight for a world the model has not seen.
    """
    order = np.argsort(p)
    ps, ys, ws = p[order], y[order], w[order]
    gs = groups[order] if groups is not None else None
    cw = np.cumsum(ws)
    cuts = [0]
    for b in range(1, bins):
        cuts.append(int(np.searchsorted(cw, cw[-1] * b / bins)))
    cuts.append(len(ps))
    edges = [0.0]
    upper, rate, neff = [], [], []
    for b in range(bins):
        lo, hi = cuts[b], cuts[b + 1]
        if hi <= lo:
            hi = min(len(ps), lo + 1)
        k = float((ys[lo:hi] * ws[lo:hi]).sum())
        n = float(ws[lo:hi].sum())
        rate.append(k / max(n, 1e-9))
        ub = clopper_pearson_upper(k, n, conf)
        if gs is not None:
            g_ids, inv = np.unique(gs[lo:hi], return_inverse=True)
            kg = np.bincount(inv, weights=ys[lo:hi] * ws[lo:hi], minlength=len(g_ids))
            ng = np.bincount(inv, weights=ws[lo:hi], minlength=len(g_ids))
            rng = np.random.default_rng(seed + b)
            idx = rng.integers(0, len(g_ids), size=(n_boot, len(g_ids)))
            rates = kg[idx].sum(axis=1) / np.maximum(ng[idx].sum(axis=1), 1e-9)
            per_world = kg / np.maximum(ng, 1e-9)
            # predictive bound for ONE new world: the larger of the empirical conf-quantile of
            # single-world rates and the t-based prediction interval mean + t * sd * sqrt(1 + 1/n),
            # never below the bootstrap bound on the mean rate
            nw = len(per_world)
            pred = float(per_world.mean())
            if nw > 1:
                from scipy.stats import t as student_t
                pred += float(student_t.ppf(conf, nw - 1) * per_world.std(ddof=1) * np.sqrt(1 + 1 / nw))
            ub = max(ub, float(np.quantile(rates, conf)), float(np.quantile(per_world, conf)), pred)
        upper.append(ub)
        neff.append(n)
        edges.append(float(ps[hi - 1]) if b < bins - 1 else 1.0)
    upper_arr = np.maximum.accumulate(np.array(upper))
    return BinBound(np.array(edges), upper_arr, np.array(rate), np.array(neff))


def cqr_margin(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, coverage: float = 0.80) -> float:
    """CQR conformity margin Q so that [lo - Q, hi + Q] covers `coverage` of exchangeable points."""
    e = np.maximum(lo - y, y - hi)
    n = len(e)
    q = min(1.0, np.ceil((n + 1) * coverage) / n)
    return float(np.quantile(e, q, method="higher"))
