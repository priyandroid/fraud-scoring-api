from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

from fraud.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES

EXAMPLE = {
    "TransactionID": 3577540,
    "TransactionDT": 15811047,
    "TransactionAmt": 49.0,
    "ProductCD": "W",
    "card1": 2803, "card2": 100.0, "card3": 150.0, "card4": "visa", "card5": 226.0, "card6": "debit",
    "addr1": 325.0, "addr2": 87.0,
    "P_emaildomain": "gmail.com",
    "C1": 1.0, "C2": 1.0, "C13": 1.0, "C14": 1.0,
    "D1": 0.0, "D15": 0.0,
    "M4": None, "M6": "F",
}


class _Base(BaseModel):
    # Clients may send the full 434-column record; we ignore what we don't use.
    model_config = ConfigDict(extra="ignore", json_schema_extra={"example": EXAMPLE})


_fields = {
    "TransactionID": (Optional[int], Field(None, description="Echoed back; used to join shadow logs")),
    "TransactionDT": (float, Field(..., ge=0, description="Seconds from the dataset reference time")),
    **{c: (Optional[float], None) for c in NUMERIC_FEATURES if c != "TransactionAmt"},
    "TransactionAmt": (float, Field(..., gt=0)),
    **{c: (Optional[str], None) for c in CATEGORICAL_FEATURES},
}

Transaction = create_model("Transaction", __base__=_Base, **_fields)


class Prediction(BaseModel):
    transaction_id: Optional[int]
    fraud_probability: float = Field(..., ge=0, le=1)
    decision: Literal["approve", "review"]
    threshold: float
    model_version: str
    latency_ms: float


class ModelInfo(BaseModel):
    slot: str
    version: str
    flavor: str
    threshold: float
    data_source: str
    val_metrics: dict


class Health(BaseModel):
    status: Literal["ok"]
    champion: str
    challenger: Optional[str]
    shadow_enabled: bool
