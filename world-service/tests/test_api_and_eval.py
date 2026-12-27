"""API contract tests and checks on committed evaluation artifacts."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from sentinel_world.api.main import app
from sentinel_world.api.schemas import Snapshot
from sentinel_world.config import ARTIFACTS


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_state_and_world(client):
    s = client.get("/api/state").json()
    Snapshot.model_validate(s)
    w = client.get("/api/world").json()
    assert w["size"] == 64 and w["service"] == "world"


def test_control_step_and_policy_flip_keeps_tick(client):
    client.post("/api/control", json={"action": "reset"})
    r = client.post("/api/control", json={"action": "step", "value": 6}).json()
    assert r["tick"] == 6
    r = client.post("/api/control", json={"action": "set_policy", "value": "baseline"}).json()
    assert r["tick"] == 6 and r["policy"] == "baseline"
    client.post("/api/control", json={"action": "set_policy", "value": "sentinel_full"})


def test_inject_validation(client):
    assert client.post("/api/inject", json={"type": "storm_front", "params": {"edge": "ne"}}).json()["status"] == "ok"
    assert client.post("/api/inject", json={"type": "fraud_burst"}).json()["status"] == "not_owned"
    assert client.post("/api/inject", json={"type": "nope"}).status_code == 422


def test_websocket_streams_snapshots(client):
    with client.websocket_connect("/ws") as ws:
        first = json.loads(ws.receive_text())
        assert first["type"] == "snapshot"
        ws.send_text(json.dumps({"type": "control", "action": "step", "value": 1}))
        kinds = {json.loads(ws.receive_text())["type"] for _ in range(2)}
        assert "ack" in kinds or "snapshot" in kinds


def test_explain_replay_thumper_pareto(client):
    sid = client.get("/api/state").json()["entities"]
    sensor = next(e for e in sid if e["kind"] == "sensor")
    ex = client.get(f"/api/explain/{sensor['id']}").json()
    assert "trust_history" in ex
    assert client.get("/api/replay/HRV-01").json()["harvester_id"] == "HRV-01"
    assert client.post("/api/thumper", json={"auto": True}).status_code == 200
    assert client.post("/api/pareto/select", json={"beta": 40.0, "profit": 1.0}).status_code == 200


def _load(name):
    f = ARTIFACTS / "eval" / f"{name}.json"
    if not f.exists():
        pytest.skip(f"{name}.json not generated yet (run make eval-models)")
    return json.loads(f.read_text())


def test_risk_upper_bound_bins_on_test_seeds():
    r = _load("risk")
    assert r["upper_bound"]["share_violated"] <= 0.10


def test_water_band_coverage_after_cqr():
    w = _load("water")
    assert 0.78 <= w["coverage_cqr"] <= 0.82
