"""Sensor interpolation, self-healing and new-sensor placement (PLAN 4.1 I, 6.2).

The seismic estimate for every cell is an inverse-distance-weighted mean of
sensor readings, each weighted by its trust weight. Offline and quarantined
sensors get weight 0, so their area is filled from trusted neighbours and the
cells they covered are marked imputed.
"""
from __future__ import annotations

import numpy as np


class IDW:
    def __init__(self, cells: np.ndarray, n: int, power: float = 2.0):
        yy, xx = np.mgrid[0:n, 0:n]
        d = np.hypot(xx.ravel()[:, None] - cells[None, :, 0], yy.ravel()[:, None] - cells[None, :, 1])
        self.W = 1.0 / np.maximum(d, 0.7) ** power          # (n*n, m)
        self.d = d
        self.n = n

    def field(self, readings: np.ndarray, weights: np.ndarray) -> np.ndarray:
        Ww = self.W * weights[None, :]
        s = Ww.sum(axis=1)
        val = (Ww @ readings) / np.where(s > 0, s, 1.0)
        return val.reshape(self.n, self.n)

    def imputed_cells(self, bad: np.ndarray, radius: float = 4.0) -> list[tuple[int, int]]:
        """Cells whose nearest sensor is offline or quarantined and within radius."""
        if not bad.any():
            return []
        nearest = self.d.argmin(axis=1)
        mask = bad[nearest] & (self.d.min(axis=1) <= radius)
        idx = np.where(mask)[0]
        return [(int(i % self.n), int(i // self.n)) for i in idx]


class Kriging:
    """Simple kriging of the natural seismic component (best linear unbiased estimate).

    The natural field is stationary with unit variance and a Gaussian covariance
    exp(-d^2 / (4 s^2)) (s = smoothing sigma of the generator's white noise), so the
    optimal linear estimate at x is k(x)^T (K + N)^-1 r. Trust enters as noise:
    a sensor with weight w gets noise variance sigma^2 / w; weight 0 removes it.
    """

    def __init__(self, cells: np.ndarray, n: int, corr_sigma: float, noise: float, nugget: float = 0.05):
        yy, xx = np.mgrid[0:n, 0:n]
        self.n = n
        self.noise2 = noise**2 + nugget
        d2s = (cells[:, None, 0] - cells[None, :, 0]) ** 2 + (cells[:, None, 1] - cells[None, :, 1]) ** 2
        self.Kss = np.exp(-d2s / (4 * corr_sigma**2))
        d2x = (xx.ravel()[:, None] - cells[None, :, 0]) ** 2 + (yy.ravel()[:, None] - cells[None, :, 1]) ** 2
        self.Kxs = np.exp(-d2x / (4 * corr_sigma**2))           # (n*n, m)

    def field(self, readings: np.ndarray, weights: np.ndarray) -> np.ndarray:
        use = weights > 1e-6
        if not use.any():
            return np.zeros((self.n, self.n))
        idx = np.where(use)[0]
        A = self.Kss[np.ix_(idx, idx)] + np.diag(self.noise2 / weights[idx])
        alpha = np.linalg.solve(A, readings[idx])
        return (self.Kxs[:, idx] @ alpha).reshape(self.n, self.n)


def recommend_sites(trusted_cells: np.ndarray, value: np.ndarray, rock: np.ndarray, radius: float,
                    k: int, stride: int = 2) -> list[tuple[tuple[int, int], float]]:
    """Greedy maximum coverage. A cell is covered if a trusted sensor is within radius.

    value: per-cell weight (mean risk index x spice density, plus a floor).
    Returns up to k (cell, coverage gain) pairs.
    """
    n = value.shape[0]
    yy, xx = np.mgrid[0:n, 0:n]
    covered = np.zeros((n, n), dtype=bool)
    for x, y in trusted_cells:
        covered |= (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
    from scipy import ndimage

    r = int(np.ceil(radius))
    ky, kx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = ((kx**2 + ky**2) <= radius**2).astype(float)
    out = []
    for _ in range(k):
        gain = ndimage.convolve(np.where(covered, 0.0, value), disk, mode="constant")
        y, x = np.unravel_index(int(np.argmax(gain)), gain.shape)
        best = float(gain[y, x])
        if best <= 1e-9:
            break
        out.append(((int(x), int(y)), best))
        covered |= (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
    return out
