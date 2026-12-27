"""Set the worm base rate p0 (PLAN 6.1).

Under the BASELINE policy on validation seeds 61-70 over 672 ticks, mean losses
should be 3 to 5 harvesters per 7 sim days (target 4). Bisection on log10(p0).
This calibrates scenario difficulty, not the comparison. Seed 2027 is never used.
Writes the value into config/params.yaml and artifacts/eval/calibration.json.
"""
from __future__ import annotations

import json
import math
import multiprocessing as _mp
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sentinel_world.config import CONFIG_DIR, Params, seed_range  # noqa: E402
from sentinel_world.sim.engine import Engine  # noqa: E402

_CTX = _mp.get_context("spawn")  # fork after OpenMP use can deadlock

def losses(args: tuple[int, float]) -> int:
    seed, p0 = args
    e = Engine(seed, "baseline", overrides={"worm.p0": p0}, compute_pareto=False)
    e.run(keep_frames=False)
    return e.kpi["harvesters_lost"]


def mean_losses(seeds: list[int], p0: float) -> float:
    with ProcessPoolExecutor(max_workers=2, mp_context=_CTX) as ex:
        vals = list(ex.map(losses, [(s, p0) for s in seeds]))
    return sum(vals) / len(vals)


def main() -> None:
    p = Params.load()
    seeds = seed_range(p.seeds.validation)
    assert p.seeds.demo not in seeds
    lo, hi = -7.5, -5.0
    target = 4.0
    trace = []
    best = None
    for _ in range(10):
        mid = (lo + hi) / 2
        m = mean_losses(seeds, 10**mid)
        trace.append({"log10_p0": mid, "mean_losses": m})
        print(f"p0=1e{mid:.3f}  mean losses {m:.2f}", flush=True)
        if best is None or abs(m - target) < abs(best[1] - target):
            best = (mid, m)
        if 3.0 <= m <= 5.0 and abs(m - target) <= 0.5:
            break
        if m < target:
            lo = mid
        else:
            hi = mid
    p0 = float(f"{10 ** best[0]:.3e}")
    text = (CONFIG_DIR / "params.yaml").read_text()
    text = re.sub(r"^  p0: .*$", f"  p0: {p0:.3e}               # base rate per cell per tick; set by scripts/calibrate_base_rate.py",
                  text, flags=re.M)
    (CONFIG_DIR / "params.yaml").write_text(text)
    out = ROOT / "artifacts" / "eval" / "calibration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"p0": p0, "mean_baseline_losses": best[1], "seeds": seeds, "target": [3, 5],
                               "trace": trace}, indent=2))
    print(f"p0 = {p0} (mean baseline losses {best[1]:.2f}) written to params.yaml")
    assert not math.isnan(p0)


if __name__ == "__main__":
    main()
