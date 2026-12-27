"""Water allocation linear program (PLAN section 4), solved with HiGHS.

min  sum_o w_o u_o + sum_{s,o} (pathcost(s,o)/100 + lambda_T (1 - T_s)) f_so
s.t. sum_o f_so <= stock_s * 1[s not quarantined]
     sum_s f_so + u_o >= need_o
     sum_{s,o} f_so <= cap_carriers
     f, u >= 0
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class WaterPlan:
    flows: np.ndarray       # (S, O) kL
    unmet: np.ndarray       # (O,) kL
    status: str


def plan_water(pathcost: np.ndarray, stock: np.ndarray, need: np.ndarray, w: np.ndarray,
               trust: np.ndarray, quarantined: np.ndarray, cap_carriers: float, lambda_T: float) -> WaterPlan:
    S, O = pathcost.shape
    if O == 0 or need.sum() <= 1e-9:
        return WaterPlan(np.zeros((S, O)), np.zeros(O), "no_need")
    pc = np.where(np.isfinite(pathcost), pathcost, 1e6)
    c = np.concatenate([(pc / 100.0 + lambda_T * (1.0 - trust)[:, None]).ravel(), w])
    nv = S * O + O
    A, b = [], []
    for s in range(S):                       # supply
        row = np.zeros(nv)
        row[s * O:(s + 1) * O] = 1.0
        A.append(row)
        b.append(0.0 if quarantined[s] else max(0.0, float(stock[s])))
    for o in range(O):                       # need: -(sum_s f_so + u_o) <= -need_o
        row = np.zeros(nv)
        row[[s * O + o for s in range(S)]] = -1.0
        row[S * O + o] = -1.0
        A.append(row)
        b.append(-float(need[o]))
    row = np.zeros(nv)                       # carrier capacity
    row[:S * O] = 1.0
    A.append(row)
    b.append(max(0.0, float(cap_carriers)))
    res = linprog(c, A_ub=np.array(A), b_ub=np.array(b), bounds=[(0, None)] * nv, method="highs")
    if not res.success:
        return WaterPlan(np.zeros((S, O)), need.copy(), f"infeasible:{res.message}")
    x = res.x
    return WaterPlan(x[:S * O].reshape(S, O), x[S * O:], "optimal")
