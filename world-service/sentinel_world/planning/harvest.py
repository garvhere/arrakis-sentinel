"""Harvest Planner: field choice, Hungarian assignment, trust-aware destinations (PLAN 4, 4.1 C, 6.4)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .costs import CostField
from .profit import expected_tonnes, loss_probability, sortie_value


@dataclass
class HarvestInputs:
    harvester_cells: list[tuple[int, int]]       # available harvesters
    field_cells: list[tuple[int, int]]           # candidate fields (not occupied, stock > 0)
    field_spice: np.ndarray                      # spice density at field centre
    field_stock: np.ndarray                      # tonnes remaining
    field_risk: np.ndarray                       # mean blended risk around field
    dest_cells: list[tuple[int, int]]            # refineries
    dest_trust: np.ndarray
    dest_eligible: np.ndarray                    # False if quarantined
    risk: np.ndarray                             # blended risk grid R~ (for route sums)
    cargo_space: np.ndarray                      # per harvester
    fuel_frac: np.ndarray                        # per harvester


@dataclass
class Sortie:
    h: int
    f: int
    d: int
    path_hf: list[tuple[int, int]]
    path_fd: list[tuple[int, int]]
    value: float
    exp_tonnes: float
    p_loss: float
    crew_ticks: float


@dataclass
class HarvestParams:
    P: float
    Y: float
    W: float
    c_fuel: float
    M: float
    gamma: float
    delta: float
    profit_weight: float = 1.0
    speed: float = 0.8               # cells per tick: a route cell is 1/speed ticks of exposure
    beta: float = 0.0                # risk weight inside the cost field (removed again when pricing fuel)
    c_time: float = 0.0              # opportunity cost of one harvester-tick (solari)
    fuel_per_cell: float = 1.1       # fuel units per cell travelled
    fuel_capacity: float = 100.0
    fuel_reserve: float = 0.15       # keep this share of the tank after the sortie


def risk_sum(path: list[tuple[int, int]], R: np.ndarray) -> float:
    if not path:
        return 0.0
    xs = np.fromiter((c[0] for c in path), dtype=int, count=len(path))
    ys = np.fromiter((c[1] for c in path), dtype=int, count=len(path))
    return float(R[ys, xs].sum())


def value_matrix(cf: CostField, inp: HarvestInputs, hp: HarvestParams):
    """Profit value V[h, f] for every harvester-field pair, with the routes behind it."""
    H, F = len(inp.harvester_cells), len(inp.field_cells)
    dist_h, pred_h = cf.from_sources(inp.harvester_cells)
    dist_d, pred_d = cf.to_targets(inp.dest_cells)
    fnodes = [cf.node(c) for c in inp.field_cells]
    # J_f(d) = pathcost(f, d) + delta (1 - T_d), only eligible destinations
    J = dist_d[:, fnodes].T + hp.delta * (1.0 - inp.dest_trust)[None, :]       # (F, D)
    J[:, ~inp.dest_eligible] = np.inf
    best_d = np.argmin(J, axis=1)
    J_best = J[np.arange(F), best_d]
    Q = inp.field_spice
    V = np.full((H, F), -np.inf)
    V0 = np.full((H, F), -np.inf)        # value before the time cost
    meta: dict[tuple[int, int], tuple] = {}
    paths_fd: dict[int, list] = {}
    J_phys: dict[int, float] = {}
    for f in range(F):
        if np.isfinite(J_best[f]):
            paths_fd[f] = cf.path_to_target(pred_d[best_d[f]], inp.field_cells[f], inp.dest_cells[best_d[f]])
            # physical cost of the delivery leg: remove the beta * R term the route search used
            J_phys[f] = float(J_best[f]) - hp.beta * risk_sum(paths_fd[f][1:], inp.risk)
    for h in range(H):
        for f in paths_fd:
            c_hf = dist_h[h, fnodes[f]]
            if not np.isfinite(c_hf):
                continue
            path_hf = cf.path_from_pred(pred_h[h], inp.harvester_cells[h], inp.field_cells[f])
            # exposure in risk-ticks: travel cells take 1/speed ticks each, extraction takes W ticks
            rs = (risk_sum(path_hf, inp.risk) + risk_sum(paths_fd[f], inp.risk)) / hp.speed + hp.W * inp.field_risk[f]
            phys_hf = float(c_hf) - hp.beta * risk_sum(path_hf[1:], inp.risk)
            V[h, f] = sortie_value(P=hp.P, Y=hp.Y, W=hp.W, Q_f=float(Q[f]), cargo=float(inp.cargo_space[h]),
                                   stock=float(inp.field_stock[f]), c_fuel=hp.c_fuel, pathcost_hf=phys_hf,
                                   J_fd=J_phys[f], M=hp.M, gamma=hp.gamma, risk_sum=rs,
                                   profit_weight=hp.profit_weight)
            travel = (len(path_hf) + len(paths_fd[f])) / max(hp.speed, 1e-6)
            need = (len(path_hf) + len(paths_fd[f])) * hp.fuel_per_cell * 1.15 + 0.15 * hp.W
            if inp.fuel_frac[h] * hp.fuel_capacity - need < hp.fuel_reserve * hp.fuel_capacity:
                V[h, f] = -np.inf            # not enough fuel for the round trip: refuel first
                continue
            V0[h, f] = V[h, f]
            V[h, f] -= hp.c_time * (travel + hp.W)
            meta[(h, f)] = (path_hf, expected_tonnes(hp.Y, hp.W, float(Q[f]), float(inp.cargo_space[h]),
                                                     float(inp.field_stock[f])),
                            loss_probability(hp.gamma, rs), travel + hp.W)
    return V, meta, best_d, paths_fd, V0


def assign_max(V: np.ndarray, accept: np.ndarray | None = None) -> list[tuple[int, int]]:
    """Maximum-value one-to-one assignment (Hungarian).

    Without `accept`, pairs with V <= 0 stay idle. With `accept`, the assignment maximises V
    over acceptable pairs only, and every acceptable pair is kept even if V <= 0 (V then only
    ranks the options, e.g. when V carries an opportunity cost of time).
    """
    ok = np.isfinite(V) & (V > 0 if accept is None else accept)
    # unacceptable pairs cost 0 (the same as staying idle). In accept mode every acceptable pair also
    # gets a large bonus, so the solver first maximises how many harvesters work, then their value.
    bonus = 1e7 if accept is not None else 0.0
    cost = np.where(ok, -(np.where(np.isfinite(V), V, 0.0) + bonus), 0.0)
    rows, cols = linear_sum_assignment(cost)
    return [(int(h), int(f)) for h, f in zip(rows, cols) if ok[h, f]]


def plan_harvest(cf: CostField, inp: HarvestInputs, hp: HarvestParams) -> list[Sortie]:
    """Profit-maximising assignment of available harvesters to fields."""
    if not inp.harvester_cells or not inp.field_cells:
        return []
    V, meta, best_d, paths_fd, V0 = value_matrix(cf, inp, hp)
    out: list[Sortie] = []
    # work whenever the sortie pays for itself; the time cost only chooses between fields
    for h, f in assign_max(V, accept=np.isfinite(V0) & (V0 > 0)):
        path_hf, tons, pl, crew = meta[(h, f)]
        out.append(Sortie(h, f, int(best_d[f]), path_hf, paths_fd[f], float(V[h, f]), tons, pl, crew))
    return out


def plan_nearest(cf: CostField, inp: HarvestInputs) -> list[Sortie]:
    """Baseline: each available harvester takes the nearest free field; nearest refinery; risk-blind."""
    H, F = len(inp.harvester_cells), len(inp.field_cells)
    if H == 0 or F == 0:
        return []
    dist_h, pred_h = cf.from_sources(inp.harvester_cells)
    dist_d, pred_d = cf.to_targets(inp.dest_cells)
    fnodes = [cf.node(c) for c in inp.field_cells]
    taken: set[int] = set()
    out: list[Sortie] = []
    order = np.argsort(dist_h[:, fnodes].min(axis=1))
    for h in order:
        cands = [(dist_h[h, fnodes[f]], f) for f in range(F) if f not in taken and np.isfinite(dist_h[h, fnodes[f]])]
        if not cands:
            continue
        _, f = min(cands)
        taken.add(f)
        dsts = dist_d[:, fnodes[f]]
        d = int(np.argmin(dsts))
        path_hf = cf.path_from_pred(pred_h[h], inp.harvester_cells[h], inp.field_cells[f])
        path_fd = cf.path_to_target(pred_d[d], inp.field_cells[f], inp.dest_cells[d])
        out.append(Sortie(int(h), int(f), d, path_hf, path_fd, 0.0, 0.0, 0.0, 0.0))
    return out
