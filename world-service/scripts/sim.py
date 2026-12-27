"""`make sim`: run 7 sim days headless for all three policies, print KPIs, tape hash and speed.

Runs each policy twice and fails if the two tape hashes differ (determinism gate G1).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel_world.sim.engine import Engine  # noqa: E402
from sentinel_world.sim.policies import POLICY_NAMES  # noqa: E402
from sentinel_world.sim.tape import tape_hash  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--ticks", type=int, default=672)
    a = ap.parse_args()
    ok = True
    for pol in POLICY_NAMES:
        hashes = []
        for _ in range(2):
            e = Engine(a.seed, pol, ticks=a.ticks)
            t = time.perf_counter()
            frames = e.run()
            rate = a.ticks / (time.perf_counter() - t)
            hashes.append(tape_hash(frames))
        k, m = frames[-1]["kpis"], frames[-1]["kpis_solari"]
        same = hashes[0] == hashes[1]
        ok &= same
        print(f"{pol:18s} spice {k['spice_delivered_t']:7.1f} t | lost {k['harvesters_lost']:2d} | shortage "
              f"{k['water_shortage_hours']:5.1f} h | net {m['net_profit']:11,.0f} solari | {rate:5.1f} ticks/s | "
              f"hash {hashes[0][:16]} {'(identical)' if same else '(MISMATCH)'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
