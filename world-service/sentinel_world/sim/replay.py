"""Black-box replay of a lost harvester (N6).

Works on recorded frames only (a tape, or the live session's frame buffer) and
lists only recorded facts: the risk index at the loss cell each tick, hotspot
drivers near it, whether the route was replanned, the consistency and trust of
nearby sensors. Headline: the last tick at which risk at the loss cell crossed
0.45 while the route had not changed since, or "no warning was available".
"""
from __future__ import annotations

import math

from .tape import decode_grid

WINDOW = 24
WARN = 0.45
SENSOR_RADIUS = 6.0


def _entity(frame: dict, eid: str) -> dict | None:
    for e in frame["entities"]:
        if e["id"] == eid:
            return e
    return None


def blackbox(frames: list[dict], harvester_id: str, n: int = 64) -> dict:
    loss_i = None
    for i, fr in enumerate(frames):
        e = _entity(fr, harvester_id)
        if e is not None and e["status"] == "lost":
            loss_i = i
            break
    if loss_i is None:
        return {"harvester_id": harvester_id, "lost": False, "headline": "This harvester was not lost in the recording."}
    lost = _entity(frames[loss_i], harvester_id)
    cx, cy = int(round(lost["pos"][0])), int(round(lost["pos"][1]))
    cx, cy = min(max(cx, 0), n - 1), min(max(cy, 0), n - 1)
    start = max(0, loss_i - WINDOW)
    rows = []
    for fr in frames[start:loss_i + 1]:
        e = _entity(fr, harvester_id)
        risk = float(decode_grid(fr["risk_b64"], n)[cy, cx])
        drivers = []
        for h in fr.get("hotspots", []):
            if abs(h["cell"][0] - cx) <= 2 and abs(h["cell"][1] - cy) <= 2:
                drivers = h.get("drivers", [])
                break
        sensors = []
        for s in fr["entities"]:
            if s["kind"] == "sensor" and math.hypot(s["pos"][0] - cx, s["pos"][1] - cy) <= SENSOR_RADIUS:
                sensors.append({"id": s["id"], "consistency": s.get("consistency"), "trust": s["trust"],
                                "status": s["status"]})
        rows.append({"tick": fr["tick"], "risk_at_loss_cell": round(risk, 4), "drivers": drivers,
                     "task": e.get("task") if e else None, "replanned_at": e.get("replanned_at") if e else None,
                     "sensors": sensors})
    headline = "No warning was available: risk at the loss cell never crossed 0.45 in the 24 ticks before the loss."
    warn_tick = None
    for k in range(len(rows) - 1, -1, -1):
        prev = rows[k - 1]["risk_at_loss_cell"] if k > 0 else 0.0
        if rows[k]["risk_at_loss_cell"] >= WARN and prev < WARN:
            replanned_after = any((r["replanned_at"] or -1) > rows[k]["tick"] for r in rows[k:])
            if not replanned_after:
                warn_tick = rows[k]["tick"]
            break
    if warn_tick is None and rows and rows[0]["risk_at_loss_cell"] >= WARN:
        if not any((r["replanned_at"] or -1) > rows[0]["tick"] for r in rows):
            warn_tick = rows[0]["tick"]
    if warn_tick is not None:
        lead = frames[loss_i]["tick"] - warn_tick
        headline = (f"Risk at the loss cell crossed {WARN} at tick {warn_tick}, {lead} ticks ({lead * 15} min) "
                    f"before the loss, and the route had not changed.")
    elif any(r["risk_at_loss_cell"] >= WARN for r in rows):
        headline = "Risk at the loss cell crossed 0.45 and the route was replanned, but the harvester was still lost."
    return {"harvester_id": harvester_id, "lost": True, "loss_tick": frames[loss_i]["tick"],
            "loss_cell": [cx, cy], "cause": lost.get("lost_cause"), "policy": frames[loss_i].get("policy"),
            "warning_tick": warn_tick, "headline": headline, "ticks": rows}
