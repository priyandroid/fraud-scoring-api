import math

import numpy as np
import pandas as pd
import pytest

from fraud.config import CATEGORICAL_FEATURES, MODEL_FEATURES, TARGET
from fraud.data import make_synthetic
from fraud.features import MISSING_CAT, CategoryEncoder, add_engineered, engineer_record


def _records(df: pd.DataFrame) -> list[dict]:
    return [{k: (None if pd.isna(v) else v) for k, v in r.items()} for r in df.to_dict("records")]


@pytest.fixture(scope="module")
def sample():
    return make_synthetic(n=3000, seed=11).drop(columns=[TARGET])


def test_batch_and_single_record_paths_agree(sample):
    """Train/serve parity: the pandas path used in training and the pure-Python
    path used per request must produce identical features."""
    batch = add_engineered(sample)
    for i, rec in enumerate(_records(sample)):
        single = engineer_record(rec)
        for col, a, b in zip(MODEL_FEATURES, batch.iloc[i].tolist(), single):
            if col in CATEGORICAL_FEATURES:
                assert a == b, (i, col, a, b)
            elif isinstance(a, float) and math.isnan(a):
                assert math.isnan(b), (i, col, a, b)
            else:
                assert a == pytest.approx(b, abs=1e-9), (i, col, a, b)


def test_missing_everything_except_required():
    row = engineer_record({"TransactionDT": 86400 * 3 + 3600 * 5, "TransactionAmt": 12.5})
    feats = dict(zip(MODEL_FEATURES, row))
    assert feats["hour_of_day"] == 5
    assert feats["day_of_week"] == 3
    assert feats["amt_cents"] == 0.5
    assert math.isnan(feats["card1"]) and math.isnan(feats["email_match"])
    assert feats["ProductCD"] == MISSING_CAT


def test_email_match():
    base = {"TransactionDT": 0, "TransactionAmt": 1}
    get = lambda r: dict(zip(MODEL_FEATURES, engineer_record({**base, **r})))["email_match"]
    assert get({"P_emaildomain": "a.com", "R_emaildomain": "a.com"}) == 1.0
    assert get({"P_emaildomain": "a.com", "R_emaildomain": "b.com"}) == 0.0
    assert math.isnan(get({"P_emaildomain": "a.com"}))


def test_encoder_maps_rare_and_unseen_to_minus_one(sample):
    feats = add_engineered(sample)
    enc = CategoryEncoder(min_count=20).fit(feats)
    probe = feats.head(2).copy()
    probe.loc[probe.index[0], "P_emaildomain"] = "never-seen.example"
    out = enc.transform(probe)
    assert out["P_emaildomain"].iloc[0] == -1
    assert out[CATEGORICAL_FEATURES].dtypes.eq(np.int32).all()
