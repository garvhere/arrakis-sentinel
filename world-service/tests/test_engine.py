"""Engine determinism, speed, contract, presets, isolation of ground truth (PLAN 5, 6.1, 6.7)."""
from __future__ import annotations

import ast
import time
from pathlib import Path

import numpy as np

from sentinel_world.api.schemas import Snapshot, WorldStatic
from sentinel_world.config import Params, list_presets, load_preset, seed_range
from sentinel_world.sim.engine import Engine
from sentinel_world.sim.replay import blackbox
from sentinel_world.sim.tape import decode_grid, read_tape, tape_hash, write_tape

PKG = Path(__file__).resolve().parent.parent / "sentinel_world"


def test_same_seed_same_tape_hash():
    a = Engine(2027, "sentinel_full", ticks=96).run()
    b = Engine(2027, "sentinel_full", ticks=96).run()
    assert tape_hash(a) == tape_hash(b)
    c = Engine(2028, "sentinel_full", ticks=96).run()
    assert tape_hash(a) != tape_hash(c)


def test_all_three_policies_run_and_validate():
    for pol in ("baseline", "sentinel_no_trust", "sentinel_full"):
        e = Engine(61, pol, ticks=48)
        frames = e.run()
        Snapshot.model_validate(frames[-1])
        assert frames[-1]["policy"] == pol
    WorldStatic.model_validate(e.world_static())


def test_engine_speed_at_least_40_ticks_per_second():
    e = Engine(62, "sentinel_full", ticks=200)
    e.run(8, keep_frames=False)
    t = time.perf_counter()
    e.run(160, keep_frames=False)
    rate = 160 / (time.perf_counter() - t)
    assert rate >= 40, f"{rate:.1f} ticks/s"


def test_snapshot_payload_under_60kb():
    import json

    e = Engine(2027, "sentinel_full", ticks=120)
    frames = e.run()
    assert max(len(json.dumps(f, separators=(",", ":"))) for f in frames) <= 60_000


def test_tape_roundtrip(tmp_path):
    e = Engine(2027, "baseline", ticks=40)
    frames = e.run()
    th = write_tape(tmp_path / "t.json.gz", {"seed": 2027, "policy": "baseline"}, e.world_static(), frames)
    t = read_tape(tmp_path / "t.json.gz")
    assert t["meta"]["tape_hash"] == th == tape_hash(t["frames"])


def test_ml_and_planning_never_import_hidden_process():
    for sub in ("ml", "planning"):
        for f in (PKG / sub).rglob("*.py"):
            tree = ast.parse(f.read_text())
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [(node.module or "")] + [a.name for a in node.names]
                assert not any("hidden_process" in n for n in names), f"{f} imports the hidden process"


def test_demo_seed_never_in_training_lists():
    p = Params.load()
    assert p.seeds.demo not in seed_range(p.seeds.train) + seed_range(p.seeds.validation) + seed_range(p.seeds.test)


def test_both_presets_load_and_share_schema():
    keys = None
    assert {"arrakis", "mining"} <= set(list_presets())
    for name in ("arrakis", "mining"):
        load_preset(name)
        e = Engine(63, "sentinel_full", preset=name, ticks=96)
        fr = e.run()[-1]
        Snapshot.model_validate(fr)
        k = (sorted(fr.keys()), sorted(fr["kpis"].keys()), sorted(fr["entities"][0].keys()))
        assert keys is None or k == keys
        keys = k
        assert fr["preset"]["name"] == name


def test_mining_preset_changes_parameters_not_only_labels():
    a = Engine(63, "sentinel_full", preset="arrakis", ticks=1)
    b = Engine(63, "sentinel_full", preset="mining", ticks=1)
    assert b.p.cost.beta != a.p.cost.beta and b.p.trust.quarantine_below != a.p.trust.quarantine_below
    assert b.preset.aliases()["harvester"] != a.preset.aliases()["harvester"]


def test_upper_bound_at_least_estimate_everywhere():
    e = Engine(64, "sentinel_full", ticks=24)
    e.run()
    assert (e.R_hi >= e.R - 1e-9).all()


def test_injects_and_foreign_events():
    e = Engine(65, "sentinel_full", scenario=None, ticks=50)
    e.run(5)
    for t in ("storm_front", "worm_surge", "sensor_spoof", "water_diversion", "supply_cut"):
        assert e.inject(t, {})["status"] == "ok"
    assert e.inject("fraud_burst", {})["status"] == "not_owned"
    fr = e.step()
    assert len(fr["active_events"]) >= 4


def test_blackbox_reports_only_recorded_facts():
    frames, lost_id = None, None
    for seed in (61, 62, 63, 64, 65):
        e = Engine(seed, "baseline", ticks=672)
        fr = e.run()
        ids = [h.id for h in e.harvesters if h.status == "lost"]
        if ids:
            frames, lost_id = fr, ids[0]
            break
    assert frames is not None, "expected at least one baseline loss on validation seeds"
    bb = blackbox(frames, lost_id)
    assert bb["lost"]
    by_tick = {f["tick"]: f for f in frames}
    cx, cy = bb["loss_cell"]
    for row in bb["ticks"]:
        f = by_tick[row["tick"]]
        assert abs(row["risk_at_loss_cell"] - float(decode_grid(f["risk_b64"])[cy, cx])) < 1e-4
        ents = {x["id"]: x for x in f["entities"]}
        for s in row["sensors"]:
            assert ents[s["id"]]["trust"] == s["trust"]
    assert bb["warning_tick"] is None or bb["warning_tick"] in by_tick


def test_rescue_and_thumper_controls():
    e = Engine(66, "sentinel_full", scenario=None, ticks=30)
    e.run(8)
    sand = np.argwhere(~e.world.terrain.rock)[0]
    assert e.deploy_thumper((int(sand[1]), int(sand[0])))["status"] == "ok"
    rock = np.argwhere(e.world.terrain.rock)[0]
    assert e.deploy_thumper((int(rock[1]), int(rock[0])))["status"] == "rejected"
