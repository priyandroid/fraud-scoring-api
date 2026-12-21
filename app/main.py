"""Real-time fraud scoring API.

* POST /predict      scores with the champion and returns approve/review.
* Shadow mode        the challenger scores the same request *after* the response
                     is sent (BackgroundTasks), so it adds no client latency and
                     its output is never used for the decision.
* Prediction log     every request, both scores and timings go to an in-memory
                     ring buffer (pulled by monitoring/ scripts) and to stdout as
                     JSON (CloudWatch on AWS) and, optionally, to a JSONL file.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request

from app.schemas import Health, ModelInfo, Prediction, Transaction
from fraud.scorer import Scorer

MODELS_DIR = Path(os.getenv("MODELS_DIR", Path(__file__).resolve().parents[1] / "models"))
SHADOW_ENABLED = os.getenv("SHADOW_ENABLED", "true").lower() == "true"
LOG_STDOUT = os.getenv("LOG_PREDICTIONS_STDOUT", "true").lower() == "true"
LOG_PATH = os.getenv("PREDICTION_LOG_PATH")  # optional JSONL file
BUFFER_SIZE = int(os.getenv("PREDICTION_BUFFER_SIZE", "50000"))
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN")  # protects /monitoring/* when set

log = logging.getLogger("fraud-api")
pred_log = logging.getLogger("predictions")
pred_log.addHandler(logging.StreamHandler(sys.stdout))
pred_log.setLevel(logging.INFO)
pred_log.propagate = False


class PredictionStore:
    """Thread-safe ring buffer of prediction events with a monotonically
    increasing sequence number, so a client can page with ?since=."""

    def __init__(self, maxlen: int):
        self._buf: deque[dict] = deque(maxlen=maxlen)
        self._seq = 0
        self._lock = threading.Lock()
        self._file = open(LOG_PATH, "a", buffering=1) if LOG_PATH else None

    def add(self, event: dict) -> None:
        with self._lock:
            self._seq += 1
            event["seq"] = self._seq
            self._buf.append(event)
        line = json.dumps(event, default=str)
        if LOG_STDOUT:
            pred_log.info(line)
        if self._file:
            self._file.write(line + "\n")

    def since(self, seq: int, limit: int) -> list[dict]:
        with self._lock:
            return [e for e in self._buf if e["seq"] > seq][:limit]

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()

    def __len__(self) -> int:
        return len(self._buf)


state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["champion"] = Scorer.load(MODELS_DIR / "champion")
    challenger_dir = MODELS_DIR / "challenger"
    state["challenger"] = Scorer.load(challenger_dir) if SHADOW_ENABLED and challenger_dir.exists() else None
    state["store"] = PredictionStore(BUFFER_SIZE)
    # warm up so the first real request doesn't pay lazy-init costs
    warm = Transaction.model_json_schema()["example"]
    for s in (state["champion"], state["challenger"]):
        if s:
            s.predict_record(warm)
    log.info("loaded champion=%s challenger=%s", state["champion"].version,
             state["challenger"].version if state["challenger"] else None)
    yield
    state.clear()


app = FastAPI(
    title="Fraud Scoring API",
    version="1.0.0",
    description="LightGBM champion with a CatBoost challenger in shadow mode. Trained on IEEE-CIS.",
    lifespan=lifespan,
)


@app.middleware("http")
async def timing_header(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - t0) * 1000:.3f}"
    return response


def require_admin(x_admin_token: str | None = Header(default=None)) -> None:
    if ADMIN_TOKEN and x_admin_token != ADMIN_TOKEN:
        raise HTTPException(status_code=401, detail="invalid admin token")


def _shadow_and_log(record: dict, champ_score: float, champ_ms: float) -> None:
    challenger: Scorer | None = state.get("challenger")
    event = {
        "ts": time.time(),
        "transaction_id": record.get("TransactionID"),
        "champion_version": state["champion"].version,
        "champion_score": champ_score,
        "champion_ms": champ_ms,
        "features": record,
    }
    if challenger is not None:
        t0 = time.perf_counter()
        try:
            event["challenger_score"] = challenger.predict_record(record)
        except Exception as exc:  # a broken challenger must never hurt the live path
            event["challenger_error"] = repr(exc)
        event["challenger_ms"] = (time.perf_counter() - t0) * 1000
        event["challenger_version"] = challenger.version
    state["store"].add(event)


@app.post("/predict", response_model=Prediction)
async def predict(txn: Transaction, background: BackgroundTasks) -> Prediction:
    record = txn.model_dump()
    champion: Scorer = state["champion"]
    t0 = time.perf_counter()
    score = champion.predict_record(record)
    ms = (time.perf_counter() - t0) * 1000
    background.add_task(_shadow_and_log, record, score, ms)
    return Prediction(
        transaction_id=record.get("TransactionID"),
        fraud_probability=round(score, 6),
        decision="review" if score >= champion.threshold else "approve",
        threshold=round(champion.threshold, 6),
        model_version=champion.version,
        latency_ms=round(ms, 3),
    )


@app.get("/health", response_model=Health)
async def health() -> Health:
    ch = state.get("challenger")
    return Health(status="ok", champion=state["champion"].version,
                  challenger=ch.version if ch else None, shadow_enabled=ch is not None)


@app.get("/models", response_model=list[ModelInfo])
async def models() -> list[ModelInfo]:
    out = []
    for slot in ("champion", "challenger"):
        s: Scorer | None = state.get(slot)
        if s:
            m = s.metadata
            out.append(ModelInfo(slot=slot, version=s.version, flavor=s.flavor, threshold=s.threshold,
                                 data_source=m.get("data_source", "unknown"), val_metrics=m.get("val_metrics", {})))
    return out


@app.get("/monitoring/predictions", dependencies=[Depends(require_admin)])
async def predictions(since: int = Query(0, ge=0), limit: int = Query(5000, ge=1, le=20000)) -> dict:
    events = state["store"].since(since, limit)
    return {"count": len(events), "next_since": events[-1]["seq"] if events else since, "events": events}


@app.post("/monitoring/reset", dependencies=[Depends(require_admin)])
async def reset() -> dict:
    state["store"].clear()
    return {"status": "cleared"}
