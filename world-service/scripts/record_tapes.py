"""Record the demo scenario for all three policies (M10).

Writes artifacts/tapes/<policy>.json.gz (+ .meta.json) and prints each tape_hash.
Usage: python scripts/record_tapes.py [--scenario scenario_demo] [--out DIR] [--preset arrakis]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sentinel_world.config import ARTIFACTS  # noqa: E402
from sentinel_world.sim.engine import Engine  # noqa: E402
from sentinel_world.sim.events import load_scenario  # noqa: E402
from sentinel_world.sim.policies import POLICY_NAMES  # noqa: E402
from sentinel_world.sim.replay import blackbox  # noqa: E402
from sentinel_world.sim.tape import write_tape  # noqa: E402


def record(scenario: str, preset: str, out: Path, copy_to: Path | None) -> dict:
    sc = load_scenario(scenario)
    events = [e for e in sc["events"] if e.get("owner", "world") == "world"]
    summary = {}
    for pol in POLICY_NAMES:
        e = Engine(int(sc["seed"]), pol, preset=preset, scenario=events, ticks=int(sc["ticks"]))
        frames = e.run()
        name = pol if preset == "arrakis" else f"{preset}_{pol}"
        meta = {"seed": int(sc["seed"]), "policy": pol, "scenario": scenario, "preset": preset, "service": "world"}
        th = write_tape(out / f"{name}.json.gz", meta, e.world_static(), frames)
        losses = [{"id": h.id, "tick": h.lost_tick, "cause": h.lost_cause} for h in e.harvesters if h.status == "lost"]
        k = frames[-1]["kpis"]
        info = {**meta, "tape_hash": th, "ticks": len(frames), "losses": losses,
                "spice_delivered_t": k["spice_delivered_t"], "water_shortage_hours": k["water_shortage_hours"],
                "spoof_catches": e.spoof_catches,
                "blackbox": [blackbox(frames, x["id"])["headline"] for x in losses],
                "bytes": (out / f"{name}.json.gz").stat().st_size}
        (out / f"{name}.meta.json").write_text(json.dumps(info, indent=2))
        if copy_to:
            copy_to.mkdir(parents=True, exist_ok=True)
            shutil.copy(out / f"{name}.json.gz", copy_to / f"{name}.json.gz")
        summary[pol] = info
        print(f"{name:24s} hash {th[:16]}  losses {[(x['id'], x['tick']) for x in losses]}  "
              f"spice {info['spice_delivered_t']:.1f} t  {info['bytes'] / 1e6:.2f} MB", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="scenario_demo")
    ap.add_argument("--preset", default="arrakis")
    ap.add_argument("--out", default=str(ARTIFACTS / "tapes"))
    ap.add_argument("--copy-to", default=None, help="e.g. ../frontend/public/tapes/world")
    a = ap.parse_args()
    record(a.scenario, a.preset, Path(a.out), Path(a.copy_to) if a.copy_to else None)


if __name__ == "__main__":
    main()
