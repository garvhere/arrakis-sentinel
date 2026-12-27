"""Planner correctness against brute force (PLAN 6.4, 6.7)."""
from __future__ import annotations

import itertools
import time

import numpy as np
import pytest
from scipy.sparse.csgraph import dijkstra

from sentinel_world.planning.astar import astar
from sentinel_world.planning.costs import CostField
from sentinel_world.planning.harvest import HarvestInputs, HarvestParams, assign_max, risk_sum, value_matrix
from sentinel_world.planning.pareto import ParetoPoint, dominates, mark_dominated, sweep
from sentinel_world.planning.profit import sortie_value
from sentinel_world.planning.rescue import Alert, dispatch, flight_ticks
from sentinel_world.planning.water_lp import plan_water


def random_field(rng, n=16):
    elev = rng.random((n, n))
    storm = rng.random((n, n)) * (rng.random() < 0.5)
    risk = rng.random((n, n)) ** 3
    return CostField.build(elev, storm, risk, 8.0, 3.0, float(rng.uniform(0, 40)))


def test_astar_equals_dijkstra_on_200_grids():
    rng = np.random.default_rng(0)
    for _ in range(200):
        cf = random_field(rng, int(rng.integers(6, 20)))
        n = cf.n
        a = (int(rng.integers(0, n)), int(rng.integers(0, n)))
        b = (int(rng.integers(0, n)), int(rng.integers(0, n)))
        path, cost = astar(cf, a, b)
        d = dijkstra(cf.graph, indices=cf.node(a))[cf.node(b)]
        assert cost == pytest.approx(d, rel=1e-9, abs=1e-9)
        assert path[0] == a and path[-1] == b
        assert cf.path_cost(path) == pytest.approx(cost, rel=1e-9, abs=1e-9)


def test_hungarian_equals_brute_force_on_200_6x6():
    rng = np.random.default_rng(1)
    for _ in range(200):
        V = rng.normal(0, 10, size=(6, 6))
        V[rng.random((6, 6)) < 0.1] = -np.inf
        got = sum(V[h, f] for h, f in assign_max(V))
        best = 0.0
        for perm in itertools.permutations(range(6)):
            best = max(best, sum(max(0.0, V[h, f]) if np.isfinite(V[h, f]) else 0.0 for h, f in enumerate(perm)))
        assert got == pytest.approx(best, abs=1e-9)
        # accept mode: as many acceptable pairs as possible, then the highest value among them
        acc = np.isfinite(V) & (rng.random((6, 6)) < 0.5)
        pairs = assign_max(V, accept=acc)
        best_key = (-1, -np.inf)
        for perm in itertools.permutations(range(6)):
            sel = [(h, f) for h, f in enumerate(perm) if acc[h, f]]
            best_key = max(best_key, (len(sel), sum(V[h, f] for h, f in sel)))
        assert (len(pairs), pytest.approx(sum(V[h, f] for h, f in pairs), abs=1e-6)) == best_key


def _small_instance(rng, n=12):
    cf_elev = rng.random((n, n)) * 0.3
    R = rng.random((n, n)) ** 3 * 0.5
    cf = CostField.build(cf_elev, None, R, 8.0, 3.0, 40.0)
    cells = [(int(x), int(y)) for x, y in rng.choice(n, size=(7, 2))]
    inp = HarvestInputs(
        harvester_cells=cells[:2], field_cells=cells[2:5], field_spice=rng.uniform(0.4, 1, 3),
        field_stock=rng.uniform(20, 300, 3), field_risk=rng.uniform(0, 0.4, 3), dest_cells=cells[5:7],
        dest_trust=rng.uniform(0.2, 1, 2), dest_eligible=rng.random(2) < 0.85, risk=R,
        cargo_space=rng.uniform(4, 10, 2), fuel_frac=np.ones(2))
    if not inp.dest_eligible.any():
        inp.dest_eligible[0] = True
    hp = HarvestParams(P=1200, Y=0.8, W=12, c_fuel=9, M=72000, gamma=0.004, delta=80, profit_weight=1.0, speed=0.8,
                       beta=40.0)
    return cf, inp, hp


def test_profit_value_equals_brute_force_on_100_instances():
    rng = np.random.default_rng(2)
    for _ in range(100):
        cf, inp, hp = _small_instance(rng)
        V, _, _, _, V0 = value_matrix(cf, inp, hp)
        for h, hc in enumerate(inp.harvester_cells):
            for f, fc in enumerate(inp.field_cells):
                p_hf, c_hf = astar(cf, hc, fc)
                best = None
                for d, dc in enumerate(inp.dest_cells):
                    if not inp.dest_eligible[d]:
                        continue
                    p_fd, c_fd = astar(cf, fc, dc)
                    J = c_fd + hp.delta * (1 - inp.dest_trust[d])
                    if best is None or J < best[0]:
                        best = (J, p_fd)
                rs = (risk_sum(p_hf, inp.risk) + risk_sum(best[1], inp.risk)) / hp.speed + hp.W * inp.field_risk[f]
                phys_hf = c_hf - hp.beta * risk_sum(p_hf[1:], inp.risk)
                phys_fd = best[0] - hp.beta * risk_sum(best[1][1:], inp.risk)
                v = sortie_value(P=hp.P, Y=hp.Y, W=hp.W, Q_f=inp.field_spice[f],
                                 cargo=inp.cargo_space[h], stock=inp.field_stock[f], c_fuel=hp.c_fuel,
                                 pathcost_hf=phys_hf, J_fd=phys_fd, M=hp.M, gamma=hp.gamma, risk_sum=rs)
                # equal-cost paths can differ in risk sum; compare value up to that tie freedom
                assert V0[h, f] == pytest.approx(v, rel=1e-6, abs=hp.M * hp.gamma * 0.5 / hp.speed + hp.c_fuel * hp.beta * 0.5)


def test_water_lp_respects_supply_capacity_and_quarantine():
    rng = np.random.default_rng(3)
    for _ in range(50):
        S, O = 4, 5
        pc = rng.uniform(5, 60, (S, O))
        stock = rng.uniform(0, 30, S)
        need = rng.uniform(0, 15, O)
        quar = rng.random(S) < 0.3
        cap = float(rng.uniform(5, 40))
        plan = plan_water(pc, stock, need, np.full(O, 20.0), rng.uniform(0.3, 1, S), quar, cap, 1.5)
        assert plan.status in ("optimal", "no_need")
        f = plan.flows
        assert (f >= -1e-7).all()
        assert (f.sum(axis=1) <= stock + 1e-6).all()
        assert (f[quar].sum() <= 1e-6)
        assert f.sum() <= cap + 1e-6
        assert (f.sum(axis=0) + plan.unmet >= need - 1e-6).all()


def test_rescue_equals_brute_force_on_100_3x4():
    rng = np.random.default_rng(4)
    speed = 4.0
    for _ in range(100):
        resc = [tuple(rng.uniform(0, 64, 2)) for _ in range(3)]
        alerts = [Alert(i, tuple(rng.uniform(0, 64, 2)), int(rng.integers(0, 12))) for i in range(4)]
        res = dispatch(resc, alerts, speed)
        ft = np.array([[flight_ticks(r, a.cell, speed) for a in alerts] for r in resc])
        best = (-1, 0)
        for perm in itertools.permutations(range(4), 3):
            saved = [(r, a) for r, a in enumerate(perm) if ft[r, a] <= alerts[a].deadline]
            key = (len(saved), -sum(ft[r, a] for r, a in saved))
            best = max(best, key)
        got = (len(res.assignments), -sum(e for _, _, e in res.assignments))
        assert got == best
        saved_ids = {h for _, h, _ in res.assignments}
        for h, sf in res.unsaved:
            assert h not in saved_ids
            a = alerts[h]
            assert sf == max(1, int(ft[:, h].min() - a.deadline))


def test_pareto_has_no_dominated_plan():
    rng = np.random.default_rng(5)
    pts = [ParetoPoint(0, 0, float(rng.uniform(0, 100)), float(rng.uniform(0, 2)), float(rng.uniform(0, 50)))
           for _ in range(25)]
    keep = [p for p in mark_dominated(pts) if not p.dominated]
    for a in keep:
        assert not any(dominates(b, a) for b in pts)
    sw = sweep(lambda b, w: (100 - b + w, b / 100, w), [0, 20, 40, 80, 160], [0.5, 0.75, 1, 1.5, 2])
    for a in sw:
        assert not any(dominates(b, a) for b in sw if b is not a)


def test_pareto_25_solves_under_300ms():
    from sentinel_world.sim.engine import Engine

    e = Engine(61, "sentinel_full", ticks=24, compute_pareto=True)
    e.run(12, keep_frames=False)
    t = time.perf_counter()
    e._pareto()
    dt = time.perf_counter() - t
    assert dt < 0.30, f"25 Pareto solves took {dt * 1000:.0f} ms"
    assert e.pareto, "Pareto set should not be empty"
