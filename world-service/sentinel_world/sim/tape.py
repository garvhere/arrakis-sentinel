"""Grid encoding, canonical JSON and record/replay tapes (M10).

A tape is a gzipped JSON file {meta: {seed, policy, ticks, tape_hash, ...}, world, frames: Snapshot[]}.
tape_hash = SHA-256 of the canonical JSON of the frames (floats rounded to 4
decimals, keys sorted), never of the gzip file.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def b64_grid(a: np.ndarray) -> str:
    """uint8 = round(x * 255), row-major (index = y * n + x)."""
    q = np.clip(np.round(np.asarray(a, dtype=float) * 255.0), 0, 255).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode("ascii")


def decode_grid(s: str, n: int = 64) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.uint8).reshape(n, n).astype(float) / 255.0


def _round(o: Any) -> Any:
    if isinstance(o, float):
        r = round(o, 4)
        return 0.0 if r == 0 else r
    if isinstance(o, dict):
        return {k: _round(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_round(v) for v in o]
    if isinstance(o, np.floating):
        return _round(float(o))
    if isinstance(o, np.integer):
        return int(o)
    return o


def canonical(o: Any) -> str:
    return json.dumps(_round(o), sort_keys=True, separators=(",", ":"))


def tape_hash(frames: list[dict]) -> str:
    h = hashlib.sha256()
    for fr in frames:
        h.update(canonical(fr).encode())
        h.update(b"\n")
    return h.hexdigest()


def write_tape(path: Path, meta: dict, world: dict, frames: list[dict]) -> str:
    th = tape_hash(frames)
    meta = dict(meta, tape_hash=th, ticks=len(frames))
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta, "world": _round(world), "frames": [_round(f) for f in frames]}
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=9) as f:
        json.dump(payload, f, separators=(",", ":"))
    return th


def read_tape(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)
