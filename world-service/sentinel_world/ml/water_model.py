"""Water Ledger forecast (PLAN 6.3): quantile gradient boosting with CQR bands.

Target: tank level as a fraction of capacity 24 ticks ahead along the NATURAL
trajectory (windtrap supply minus demand and evaporation, no new shipments).
At run time, water already in transit that arrives within the horizon is added
deterministically, so the forecast answers "what happens if we ship nothing
more", which is exactly what the allocation LP needs.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import ARTIFACTS

MODEL_PATH = ARTIFACTS / "models" / "water.pkl"
WATER_FEATURES = ["level_frac", "demand_ema", "supply_ema", "storm_max_fc", "hour_sin", "hour_cos",
                  "pop", "windtrap_ratio"]


def water_features(level_frac: np.ndarray, demand_ema: np.ndarray, supply_ema: np.ndarray, storm_max: np.ndarray,
                   hour: float, pop: np.ndarray, windtrap_ratio: np.ndarray, cap_l: np.ndarray) -> np.ndarray:
    hs, hc = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    k = len(level_frac)
    return np.stack([
        level_frac, demand_ema / cap_l * 96.0, supply_ema / cap_l * 96.0, storm_max,
        np.full(k, hs), np.full(k, hc), pop / 1000.0, windtrap_ratio,
    ], axis=1).astype(np.float32)


@dataclass
class WaterModel:
    models: dict = field(default_factory=dict)    # {0.1: est, 0.5: est, 0.9: est}
    margin: float = 0.0                           # CQR margin added to both band edges
    meta: dict = field(default_factory=dict)

    @property
    def is_stub(self) -> bool:
        return not self.models

    @staticmethod
    def load(path: Path = MODEL_PATH) -> WaterModel:
        if not path.exists():
            return WaterModel()
        with open(path, "rb") as f:
            d = pickle.load(f)
        return WaterModel(d["models"], d["margin"], d.get("meta", {}))

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"models": self.models, "margin": self.margin, "meta": self.meta}, f)

    def predict(self, X: np.ndarray, horizon: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (p10, p50, p90) natural level fractions at +horizon (before adding in-transit water)."""
        if self.is_stub:
            lvl = X[:, 0]
            net = (X[:, 2] - X[:, 1]) / 96.0 * horizon
            p50 = lvl + net
            return np.clip(p50 - 0.08, 0, 1), np.clip(p50, 0, 1), np.clip(p50 + 0.08, 0, 1)
        lo = self.models[0.1].predict(X) - self.margin
        mid = self.models[0.5].predict(X)
        hi = self.models[0.9].predict(X) + self.margin
        mid = np.clip(mid, lo, hi)
        return np.clip(lo, 0, 1), np.clip(mid, 0, 1), np.clip(hi, 0, 1)
