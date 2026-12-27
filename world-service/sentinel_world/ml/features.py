"""Threat Oracle features (PLAN 6.2): 14 per cell, vectorised.

Only observable quantities: trust-weighted sensor interpolation, harvester
traffic (GPS), weather, storm intensity, static terrain, and the public log of
past worm events. Nothing from the hidden process.

seis_mean3 is the 3x3 mean of the seismic estimate: trust-weighted simple
kriging of each sensor's natural component (reading minus the vibration predicted from known
harvester positions) plus the predicted harvester vibration at the cell. With
24 sensors about 10 km apart, plain interpolation would miss the local
vibration of the crawlers themselves; the operator knows where its fleet is.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

FEATURES = [
    "seis_mean3", "seis_delta4", "traffic", "wind_speed", "storm", "dune_depth", "rock_dist_km",
    "spice", "ticks_since_event", "hour_sin", "hour_cos", "temp_c", "elevation", "slope",
]

DRIVER_LABELS = {
    "seis_mean3": "seismic activity", "seis_delta4": "rising seismic", "traffic": "harvester traffic",
    "wind_speed": "wind", "storm": "storm", "dune_depth": "deep dunes", "rock_dist_km": "far from rock",
    "spice": "spice field", "ticks_since_event": "recent worm sign", "hour_sin": "time of day",
    "hour_cos": "time of day", "temp_c": "temperature", "elevation": "terrain", "slope": "terrain",
}


@dataclass
class StaticLayers:
    dune: np.ndarray
    rock_dist_km: np.ndarray
    spice: np.ndarray
    elevation: np.ndarray
    slope: np.ndarray


def build_features(seis: np.ndarray, seis_4ago: np.ndarray, traffic: np.ndarray, wind_speed: np.ndarray,
                   storm: np.ndarray, ticks_since_event: np.ndarray, hour: float, temp_c: float,
                   st: StaticLayers) -> np.ndarray:
    n = seis.shape[0]
    m3 = ndimage.uniform_filter(seis, size=3, mode="nearest")
    m3_old = ndimage.uniform_filter(seis_4ago, size=3, mode="nearest")
    hs, hc = np.sin(2 * np.pi * hour / 24.0), np.cos(2 * np.pi * hour / 24.0)
    cols = [
        m3, m3 - m3_old, traffic, wind_speed, storm, st.dune, st.rock_dist_km, st.spice,
        np.minimum(ticks_since_event, 96.0), np.full((n, n), hs), np.full((n, n), hc),
        np.full((n, n), temp_c), st.elevation, st.slope,
    ]
    return np.stack([c.ravel() for c in cols], axis=1).astype(np.float32)
