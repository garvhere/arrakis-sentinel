"""Profit-aware sortie value (PLAN 4.1 C, with risk counted once).

p_loss = min(1, gamma * risk exposure of the sortie)
V = P * min(Y W Q_f, cargo, stock) * (1 - p_loss) * profit_weight     (cargo is lost with the machine)
    - c_fuel * (physical route cost h -> f -> d + delta (1 - T_d))
    - M * p_loss

The harvest planner also subtracts c_time * (travel + W ticks): the opportunity
cost of the harvester's time (a modelling assumption, about its earning rate).
Q_f is the field's spice density. Risk enters once, through p_loss. (The plan's
draft also discounted Q_f by (1 - mean risk) and priced the beta * R term of the
path cost as fuel; together that counted the same risk about 2.5 times and made
the planner leave money on the table. See docs/EVAL_NOTES.md.)

Risk exposure is measured in risk-ticks: the blended risk index at the
harvester's cell summed over every tick of the sortie (travel and extraction).
gamma is the probability of loss per risk-tick, fitted on validation worlds.

J_f(d) = pathcost(f, d) + delta (1 - T_d) is in cost units, so it is priced
with c_fuel like the rest of the route. Q_f = spice_f (1 - mean risk at f).
"""
from __future__ import annotations


def expected_tonnes(Y: float, W: float, Q_f: float, cargo: float, stock: float) -> float:
    return max(0.0, min(Y * W * Q_f, cargo, stock))


def loss_probability(gamma: float, risk_sum: float) -> float:
    return min(1.0, max(0.0, gamma * risk_sum))


def sortie_value(*, P: float, Y: float, W: float, Q_f: float, cargo: float, stock: float,
                 c_fuel: float, pathcost_hf: float, J_fd: float, M: float, gamma: float,
                 risk_sum: float, profit_weight: float = 1.0) -> float:
    """pathcost_hf and J_fd are PHYSICAL costs (no risk term); J_fd includes delta (1 - T_d)."""
    pl = loss_probability(gamma, risk_sum)
    rev = P * expected_tonnes(Y, W, Q_f, cargo, stock) * (1.0 - pl) * profit_weight
    return rev - c_fuel * (pathcost_hf + J_fd) - M * pl
