import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.schemas import EXAMPLE
from fraud.config import MODELS_DIR, TARGET
from fraud.data import make_synthetic
from fraud.scorer import Scorer


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["champion"].startswith("fraud-scorer:v")


def test_predict_example(client):
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["fraud_probability"] <= 1
    assert body["decision"] in {"approve", "review"}
    assert body["transaction_id"] == EXAMPLE["TransactionID"]
    assert "X-Process-Time-Ms" in r.headers
    # the challenger's opinion must never leak into the response
    assert not any("challenger" in k for k in body)


def test_minimal_payload(client):
    r = client.post("/predict", json={"TransactionDT": 100000, "TransactionAmt": 10})
    assert r.status_code == 200


def test_extra_fields_are_ignored(client):
    r = client.post("/predict", json={**EXAMPLE, "V1": 1.0, "id_38": "T"})
    assert r.status_code == 200


@pytest.mark.parametrize("payload", [
    {"TransactionDT": 1},                                   # amount missing
    {"TransactionDT": 1, "TransactionAmt": -5},             # negative amount
    {"TransactionDT": 1, "TransactionAmt": 5, "card1": "abc"},  # wrong type
])
def test_validation_errors(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_shadow_log_records_both_models(client):
    client.post("/monitoring/reset")
    client.post("/predict", json={**EXAMPLE, "TransactionID": 42})
    events = client.get("/monitoring/predictions").json()["events"]
    ev = [e for e in events if e["transaction_id"] == 42][-1]
    assert 0 <= ev["champion_score"] <= 1
    if (MODELS_DIR / "challenger").exists():
        assert 0 <= ev["challenger_score"] <= 1
        assert ev["challenger_version"] != ev["champion_version"]


def test_api_matches_offline_scoring(client):
    """The deployed path gives the same score as batch scoring in training."""
    rows = make_synthetic(n=200, seed=3).drop(columns=[TARGET]).head(20)
    offline = Scorer.load(MODELS_DIR / "champion").predict_proba(rows)
    for (_, row), expected in zip(rows.iterrows(), offline):
        payload = {k: (None if pd.isna(v) else v) for k, v in row.items()}
        payload["TransactionID"] = int(payload["TransactionID"])
        got = client.post("/predict", json=payload).json()["fraud_probability"]
        assert got == pytest.approx(expected, abs=1e-6)


def test_monitoring_paging(client):
    client.post("/monitoring/reset")
    for i in range(5):
        client.post("/predict", json={**EXAMPLE, "TransactionID": 1000 + i})
    first = client.get("/monitoring/predictions", params={"limit": 2}).json()
    assert first["count"] == 2
    rest = client.get("/monitoring/predictions", params={"since": first["next_since"]}).json()
    assert rest["count"] == 3


def test_admin_token(client, monkeypatch):
    monkeypatch.setattr(main, "ADMIN_TOKEN", "s3cret")
    assert client.get("/monitoring/predictions").status_code == 401
    ok = client.get("/monitoring/predictions", headers={"X-Admin-Token": "s3cret"})
    assert ok.status_code == 200
