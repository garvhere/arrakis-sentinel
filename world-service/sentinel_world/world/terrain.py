"""Static terrain layers (PLAN 6.1): elevation, dune depth, rock, rock distance, spice."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from ..config import Params
from ..rng import stream


@dataclass
class Terrain:
    size: int
    elevation: np.ndarray      # [0,1]
    slope: np.ndarray          # gradient magnitude of elevation (per cell)
    dune: np.ndarray           # [0,1], zero on rock
    rock: np.ndarray           # bool
    rock_dist_km: np.ndarray   # distance to nearest rock cell
    spice: np.ndarray          # [0,1], zero on rock
    fields: np.ndarray         # (14, 2) int cell coords (x, y)
    field_stock: np.ndarray    # tonnes


def _norm(a: np.ndarray) -> np.ndarray:
    lo, hi = float(a.min()), float(a.max())
    return (a - lo) / (hi - lo + 1e-12)


def _fbm(rng: np.random.Generator, n: int, base_sigma: float, octaves: int = 5) -> np.ndarray:
    out = np.zeros((n, n))
    for k in range(octaves):
        w = rng.standard_normal((n, n))
        f = ndimage.gaussian_filter(w, sigma=base_sigma / 2**k, mode="reflect")
        out += 0.5**k * f / (f.std() + 1e-12)
    return _norm(out)


def build_terrain(seed: int, p: Params) -> Terrain:
    n = p.grid.size
    nfields = p.world.spice_fields
    for attempt in range(50):
        rng = stream(seed * 1000 + attempt, "terrain")
        elev = _fbm(rng, n, 16.0)
        thr = np.quantile(elev, 1.0 - p.world.rock_fraction)
        rock = elev >= thr
        lab, nl = ndimage.label(rock)
        sizes = ndimage.sum(rock, lab, index=np.arange(1, nl + 1))
        for i, s in enumerate(sizes, start=1):
            if s < 6:
                rock[lab == i] = False
        yy, xx = np.mgrid[0:n, 0:n]
        t = 0.6
        w = ndimage.gaussian_filter(rng.standard_normal((n, n)), 6.0)
        w /= w.std() + 1e-12
        dune = 0.5 + 0.5 * np.sin(0.9 * (xx * np.cos(t) + yy * np.sin(t)) + 3 * w)
        dune[rock] = 0.0
        rock_dist = ndimage.distance_transform_edt(~rock) * p.grid.cell_km
        # spice: smoothed noise, local maxima on sand, gaussian blobs around the 14 strongest
        sn = ndimage.gaussian_filter(rng.standard_normal((n, n)), 3.0)
        sn[rock] = -np.inf
        sn[rock_dist < 3] = -np.inf          # fields sit at least 3 km into the sand
        border = 3
        sn[:border, :] = sn[-border:, :] = sn[:, :border] = sn[:, -border:] = -np.inf
        mx = ndimage.maximum_filter(sn, size=7, mode="nearest")
        peaks = np.argwhere((sn == mx) & np.isfinite(sn))
        if len(peaks) < nfields:
            continue
        vals = sn[peaks[:, 0], peaks[:, 1]]
        order = np.argsort(-vals)
        chosen: list[tuple[int, int]] = []
        for idx in order:
            y, x = peaks[idx]
            if all((x - cx) ** 2 + (y - cy) ** 2 >= 36 for cx, cy in chosen):
                chosen.append((int(x), int(y)))
            if len(chosen) == nfields:
                break
        if len(chosen) < nfields:
            continue
        spice = np.zeros((n, n))
        strengths = rng.uniform(0.55, 1.0, size=nfields)
        for (cx, cy), s in zip(chosen, strengths):
            sig = rng.uniform(1.8, 2.8)
            spice = np.maximum(spice, s * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig**2)))
        spice[rock] = 0.0
        spice = np.clip(spice, 0, 1)
        gy, gx = np.gradient(elev)
        slope = np.hypot(gx, gy)
        lo, hi = p.world.field_stock_t
        stock = rng.uniform(lo, hi, size=nfields)
        return Terrain(
            size=n,
            elevation=elev,
            slope=slope,
            dune=dune,
            rock=rock,
            rock_dist_km=rock_dist,
            spice=spice,
            fields=np.array(chosen, dtype=int),
            field_stock=stock,
        )
    raise RuntimeError(f"could not build terrain with {nfields} spice fields for seed {seed}")
