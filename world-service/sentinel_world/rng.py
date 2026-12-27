"""Deterministic random streams.

One ``numpy.random.Generator`` per named subsystem, derived from
``SeedSequence([seed, crc32(name)])``. No global RNG, no wall clock.
"""
from __future__ import annotations

import zlib

import numpy as np


def stream(seed: int, name: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), zlib.crc32(name.encode())]))


class Streams:
    """Lazily created named generators for one run."""

    def __init__(self, seed: int):
        self.seed = int(seed)
        self._g: dict[str, np.random.Generator] = {}

    def __getitem__(self, name: str) -> np.random.Generator:
        if name not in self._g:
            self._g[name] = stream(self.seed, name)
        return self._g[name]
