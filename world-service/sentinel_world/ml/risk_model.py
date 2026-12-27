"""Threat Oracle: calibrated worm-risk model behind one interface.

predict_risk(features) -> (p, R, R_hi), each (n, n):
  p     calibrated probability of a worm event in the 3x3 neighbourhood within 8 ticks
  R     risk index = p / scale, clipped to [0, 1] (scale = 99.5th pct on training worlds)
  R_hi  90% bin-based upper bound, same scaling

If no trained model exists yet, a stub with the same interface is used:
risk = clip(smoothed seismic z / 4, 0, 1).
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import ARTIFACTS
from .features import DRIVER_LABELS, FEATURES
from .uncertainty import BinBound

MODEL_PATH = ARTIFACTS / "models" / "risk.pkl"


@dataclass
class RiskModel:
    clf: object | None = None
    iso: object | None = None
    scale: float = 1.0
    bound: BinBound | None = None
    medians: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    @property
    def is_stub(self) -> bool:
        return self.clf is None

    @staticmethod
    def load(path: Path = MODEL_PATH) -> RiskModel:
        if not path.exists():
            return RiskModel()
        with open(path, "rb") as f:
            d = pickle.load(f)
        return RiskModel(d["clf"], d["iso"], d["scale"], BinBound.from_dict(d["bound"]), d["medians"], d.get("meta", {}))

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"clf": self.clf, "iso": self.iso, "scale": self.scale, "bound": self.bound.to_dict(),
                         "medians": self.medians, "meta": self.meta}, f)

    def proba(self, X: np.ndarray) -> np.ndarray:
        if self.clf is None:
            seis = X[:, FEATURES.index("seis_mean3")]
            return np.clip(seis / 4.0, 0.0, 1.0) * 0.2
        raw = self.clf.predict_proba(X)[:, 1]
        return np.clip(self.iso.predict(raw), 0.0, float(self.meta.get("p_cap", 1.0)))

    def predict_risk(self, X: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = self.proba(X)
        if self.clf is None:
            R = np.clip(X[:, FEATURES.index("seis_mean3")] / 4.0, 0.0, 1.0)
            return p.reshape(n, n), R.reshape(n, n), np.clip(R * 1.3, 0, 1).reshape(n, n)
        R = np.clip(p / self.scale, 0.0, 1.0)
        p_hi = self.bound(p) if self.bound is not None else p
        R_hi = np.clip(p_hi / self.scale, 0.0, 1.0)
        return p.reshape(n, n), R.reshape(n, n), R_hi.reshape(n, n)

    def drivers(self, X_rows: np.ndarray, top: int = 3) -> list[list[str]]:
        """Local attribution: drop in p when each feature is replaced by its training median."""
        if self.clf is None or self.medians is None or len(X_rows) == 0:
            return [["seismic activity"] for _ in range(len(X_rows))]
        k, f = X_rows.shape
        base = self.proba(X_rows)
        rep = np.repeat(X_rows, f, axis=0)
        for j in range(f):
            rep[j::f, j] = self.medians[j]
        pr = self.proba(rep).reshape(k, f)
        drop = base[:, None] - pr
        out = []
        for i in range(k):
            labels: list[str] = []
            for j in np.argsort(-drop[i]):
                if drop[i, j] <= 0:
                    break
                lab = DRIVER_LABELS[FEATURES[j]]
                if lab not in labels:
                    labels.append(lab)
                if len(labels) == top:
                    break
            out.append(labels or ["base rate"])
        return out
