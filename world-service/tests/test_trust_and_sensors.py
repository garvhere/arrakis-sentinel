"""Trust dynamics, sensor screening and the thumper mechanism (PLAN 4, 6.5, 6.7)."""
from __future__ import annotations

import numpy as np

from sentinel_world.config import Params
from sentinel_world.trust.sensor_check import SensorChecker, sensor_evidence
from sentinel_world.trust.sensor_heal import IDW, recommend_sites
from sentinel_world.trust.trust import TrustStore


def store(n=1):
    p = Params.load().trust
    return TrustStore([f"S{i}" for i in range(n)], p.t0, p.eta_up, p.eta_down, p.quarantine_below, p.release_above)


def test_honest_entity_falsely_flagged_keeps_trust():
    rng = np.random.default_rng(0)
    s = store()
    vals = []
    for _ in range(672):
        e = np.array([0.6 if rng.random() < 0.03 else 0.0])
        s.update(e)
        vals.append(s.T[0])
    assert np.mean(vals) >= 0.7


def test_sustained_evidence_quarantines_within_4_ticks():
    s = store()
    for _k in range(1, 5):
        s.update(np.array([1.0]))
    assert s.T[0] < 0.35 and s.quarantined[0]


def test_hysteresis_release():
    s = store()
    for _ in range(6):
        s.update(np.array([1.0]))
    assert s.quarantined[0]
    ticks = 0
    while s.quarantined[0]:
        s.update(np.array([0.0]))
        ticks += 1
    assert s.T[0] > 0.60 and ticks > 10   # slow recovery


def test_spoof_hiding_a_surge_is_caught_within_3_ticks():
    p = Params.load().sensors
    rng = np.random.default_rng(1)
    cells = np.array([[x, y] for y in (8, 24, 40, 56) for x in (5, 16, 27, 37, 48, 59)], dtype=float)
    chk = SensorChecker(cells, p.noise_sigma, p.neighbours, p.spoof_z, p.spoof_ticks, p.jump_sigma, p.high_side_discount)
    chk.sigma = np.full(len(cells), 0.5)
    surge = 2.5 * np.exp(-((cells[:, 0] - 27) ** 2 + (cells[:, 1] - 24) ** 2) / (2 * 8.0**2))
    target = int(np.argmin(np.hypot(cells[:, 0] - 27, cells[:, 1] - 24)))
    w = np.ones(len(cells))
    online = np.ones(len(cells), bool)
    caught = None
    for t in range(10):
        r = surge + rng.normal(0, p.noise_sigma, len(cells))
        if t >= 3:
            r[target] = -0.4 + rng.normal(0, 0.05)
        cons, z, flag = chk.check(r, np.zeros(len(cells)), w, online)
        if t >= 3 and flag[target] and caught is None:
            caught = t - 3
        if t < 3:
            assert not flag.any(), "honest sensors over a surge must not be flagged"
    assert caught is not None and caught <= 2
    ev = sensor_evidence(cons, flag)
    assert ev[target] == 1.0


def test_idw_reweighting_removes_spoof():
    cells = np.array([[10, 10], [20, 10], [10, 20], [20, 20]], dtype=float)
    idw = IDW(cells, 32)
    r = np.array([1.0, 1.0, 1.0, -5.0])
    f_all = idw.field(r, np.ones(4))
    f_trust = idw.field(r, np.array([1, 1, 1, 0.0]))
    assert f_trust[20, 20] > 0.9 and f_all[20, 20] < 0
    assert idw.imputed_cells(np.array([False, False, False, True]), 4.0)


def test_sensor_site_recommendation_adds_coverage():
    v = np.zeros((32, 32))
    v[25:30, 25:30] = 1.0
    sites = recommend_sites(np.array([[5, 5]]), v, np.zeros((32, 32), bool), 4.0, 3)
    assert sites and abs(sites[0][0][0] - 27) <= 2 and abs(sites[0][0][1] - 27) <= 2
    assert sites[0][1] > 0


def test_thumper_relocation_statistics():
    """Events inside an active thumper's radius land in the decoy radius at the stated probability."""
    from sentinel_world.world.hidden_process import HiddenWormProcess, ThumperState
    from sentinel_world.world.terrain import build_terrain

    p = Params.load()
    t = build_terrain(5, p)
    t.rock[:] = False
    hp = HiddenWormProcess(p, t, np.random.default_rng(0))
    th = p.thumper
    cx, cy = 32, 32
    thump = [ThumperState((cx, cy), 10)]
    rng = np.random.default_rng(1)
    moved = total = 0
    # draw events far enough outside the decoy radius that "inside decoy" means relocated
    for _ in range(10_000):
        ang = rng.uniform(0, 2 * np.pi)
        r = rng.uniform(th.decoy_radius + 2, th.radius - 0.5)
        x, y = int(round(cx + r * np.cos(ang))), int(round(cy + r * np.sin(ang)))
        pe = np.zeros((64, 64))
        pe[y, x] = 1.0
        hp.probability = lambda *a, _pe=pe, **k: _pe        # one certain event at (x, y)
        (ex, ey), = hp.step(0, np.zeros((64, 64)), np.zeros((64, 64)), thump)
        total += 1
        if (ex - cx) ** 2 + (ey - cy) ** 2 <= (th.decoy_radius + 0.75) ** 2:
            moved += 1
    rate = moved / total
    sd = np.sqrt(th.relocation_prob * (1 - th.relocation_prob) / total)
    assert abs(rate - th.relocation_prob) < 4 * sd
