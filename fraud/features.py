"""Feature engineering shared by training and serving.

The same functions run on a 590k-row training frame and on a one-row DataFrame
built from an API request, which is what keeps train/serve skew out.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from fraud.config import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    RAW_FEATURES,
    TIME_COL,
)

SECONDS_PER_DAY = 86_400
MISSING_CAT = "__missing__"


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    """Return a frame with raw + engineered columns, in MODEL_FEATURES order."""
    out = df.reindex(columns=RAW_FEATURES).copy()
    for col in NUMERIC_FEATURES + [TIME_COL]:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")

    amt = out["TransactionAmt"]
    out["amt_log"] = np.log1p(amt.clip(lower=0))
    out["amt_cents"] = (amt - np.floor(amt)).round(3)

    t = out[TIME_COL]
    out["hour_of_day"] = np.floor(t / 3600) % 24
    day = np.floor(t / SECONDS_PER_DAY)
    out["day_of_week"] = day % 7
    out["d1_norm"] = day - out["D1"]

    p, r = out["P_emaildomain"], out["R_emaildomain"]
    out["email_match"] = np.where(p.isna() | r.isna(), np.nan, (p == r).astype(float))

    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].astype("object").where(out[col].notna(), MISSING_CAT).astype(str)

    return out[MODEL_FEATURES]


_NUMERIC_SET = set(NUMERIC_FEATURES)
_CAT_SET = set(CATEGORICAL_FEATURES)


def _num(v) -> float:
    if v is None:
        return math.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def engineer_record(record: dict) -> list:
    """Single-request fast path. Returns values in MODEL_FEATURES order and must
    match add_engineered() exactly (enforced by tests/test_features.py).
    Avoids pandas: about 100x faster for one row."""
    amt = _num(record.get("TransactionAmt"))
    t = _num(record.get(TIME_COL))
    d1 = _num(record.get("D1"))
    p, r = record.get("P_emaildomain"), record.get("R_emaildomain")

    eng = {
        "amt_log": math.log1p(max(amt, 0.0)) if not math.isnan(amt) else math.nan,
        "amt_cents": round(amt - math.floor(amt), 3) if not math.isnan(amt) else math.nan,
        "hour_of_day": (math.floor(t / 3600) % 24) if not math.isnan(t) else math.nan,
        "day_of_week": (math.floor(t / SECONDS_PER_DAY) % 7) if not math.isnan(t) else math.nan,
        "d1_norm": (math.floor(t / SECONDS_PER_DAY) - d1) if not (math.isnan(t) or math.isnan(d1)) else math.nan,
        "email_match": math.nan if (p is None or r is None) else float(p == r),
    }
    row = []
    for col in MODEL_FEATURES:
        if col in _NUMERIC_SET:
            row.append(_num(record.get(col)))
        elif col in _CAT_SET:
            v = record.get(col)
            row.append(MISSING_CAT if v is None else str(v))
        else:
            row.append(eng[col])
    return row


@dataclass
class CategoryEncoder:
    """Ordinal encoder for LightGBM. Unseen categories map to -1 (LightGBM treats
    negative categorical values as missing)."""

    mapping: dict[str, dict[str, int]] = field(default_factory=dict)
    min_count: int = 20

    def fit(self, df: pd.DataFrame) -> "CategoryEncoder":
        for col in CATEGORICAL_FEATURES:
            counts = df[col].value_counts()
            keep = counts[counts >= self.min_count].index
            self.mapping[col] = {str(v): i for i, v in enumerate(sorted(map(str, keep)))}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in CATEGORICAL_FEATURES:
            m = self.mapping[col]
            out[col] = out[col].map(m).fillna(-1).astype("int32")
        return out

    def encode_row(self, row: list, cat_positions: list[tuple[int, str]]) -> list:
        out = list(row)
        for i, col in cat_positions:
            out[i] = float(self.mapping[col].get(out[i], -1))
        return out

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"min_count": self.min_count, "mapping": self.mapping}))

    @classmethod
    def load(cls, path: Path) -> "CategoryEncoder":
        blob = json.loads(path.read_text())
        return cls(mapping=blob["mapping"], min_count=blob["min_count"])
