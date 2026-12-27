"""Sensor consistency and spoof detection (PLAN 6.5).

expected_i = IDW mean of the natural component at the 4 nearest trusted
neighbours (reading minus the bump predicted from known harvester positions),
plus the bump predicted at sensor i.  z = |reading - expected| / sigma_i,
consistency = exp(-max(0, z - 2) / 2).

sigma_i combines sensor noise with the interpolation error of the neighbour
estimate, which a 6 x 4 sensor grid makes much larger than the noise alone. It
is estimated per sensor before the run from independent draws of the natural
field, and updated slowly from residuals of consistent readings.

A flag latches: once a spoof pattern is seen, the sensor stays flagged while it
keeps reading at least one sigma below its expectation, and clears when it stops.

Safety asymmetry: a reading ABOVE its expectation raises predicted risk, so it
is the cheap kind of error; such deviations count with a discount. Readings
that hide activity (below expectation) count in full.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def neighbour_table(cells: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    d = np.hypot(cells[:, None, 0] - cells[None, :, 0], cells[:, None, 1] - cells[None, :, 1])
    np.fill_diagonal(d, np.inf)
    nb = np.argsort(d, axis=1)[:, :k]
    return nb, np.take_along_axis(d, nb, axis=1)


@dataclass
class SensorChecker:
    cells: np.ndarray            # (m, 2) x, y
    noise: float
    k: int
    spoof_z: float
    spoof_ticks: int
    jump_sigma: float
    high_discount: float
    jump_sd: float = 0.32        # sd of an honest one-tick change (AR drift + 2 noise draws)
    sigma: np.ndarray = field(init=False)
    nb: np.ndarray = field(init=False)
    nbd: np.ndarray = field(init=False)
    run: np.ndarray = field(init=False)
    latched: np.ndarray = field(init=False)
    prev: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.nb, self.nbd = neighbour_table(self.cells, self.k)
        self.sigma = np.full(len(self.cells), max(self.noise, 0.5))
        self.run = np.zeros(len(self.cells), dtype=int)
        self.latched = np.zeros(len(self.cells), dtype=bool)

    def calibrate(self, natural_samples: np.ndarray) -> None:
        """natural_samples: (s, m) natural-field values at the sensor cells from independent draws."""
        w_all = np.ones(len(self.cells))
        res = []
        for vals in natural_samples:
            exp = self._expected_natural(vals + 0.0, w_all)
            res.append(vals - exp)
        res = np.array(res)
        self.sigma = np.sqrt(self.noise**2 + res.var(axis=0)) + 1e-6

    def _expected_natural(self, natural: np.ndarray, w: np.ndarray) -> np.ndarray:
        wn = w[self.nb] / np.maximum(self.nbd, 0.5) ** 2
        s = wn.sum(axis=1)
        val = (wn * natural[self.nb]).sum(axis=1) / np.where(s > 0, s, 1.0)
        return np.where(s > 0, val, natural)

    def check(self, readings: np.ndarray, bump_pred: np.ndarray, weights: np.ndarray,
              online: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (consistency, z, spoof_flag) for this tick."""
        w = weights * online
        natural = readings - bump_pred
        expected = self._expected_natural(natural, w) + bump_pred
        diff = readings - expected
        z = np.abs(diff) / self.sigma
        z = np.where(diff > 0, z * self.high_discount, z)
        cons = np.exp(-np.maximum(0.0, z - 2.0) / 2.0)
        self.run = np.where((z > self.spoof_z) & online, self.run + 1, 0)
        flag = self.run >= self.spoof_ticks
        if self.prev is not None:
            jump = (readings - self.prev) / self.jump_sd
            jump = np.where(jump > 0, jump * self.high_discount, -jump)
            flag |= (jump > self.jump_sigma) & online
        self.prev = readings.copy()
        # latch: a flagged sensor stays flagged while it keeps reading at least one sigma BELOW its
        # expectation (the hiding side); honest noise crosses back quickly, a calm spoof does not
        hiding = (diff / self.sigma) < -1.0
        self.latched = (self.latched & online & hiding) | flag
        flag = self.latched.copy()
        cons = np.where(online, cons, 1.0)
        z = np.where(online, z, 0.0)
        flag &= online
        # slow update of the residual scale from consistent readings
        ok = online & (z < 2.5)
        self.sigma = np.where(ok, np.sqrt(0.995 * self.sigma**2 + 0.005 * (self.noise**2 + diff**2)), self.sigma)
        return cons, z, flag


def sensor_evidence(consistency: np.ndarray, flag: np.ndarray) -> np.ndarray:
    e = np.where(consistency < 0.5, 1.0 - consistency, 0.0)
    return np.where(flag, 1.0, e)
