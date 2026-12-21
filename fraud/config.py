"""Single source of truth for features, paths and split boundaries.

Training, serving, load testing and drift monitoring all import from here, so the
feature list can never silently diverge between train and serve.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", ROOT / "reports"))

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
MLFLOW_EXPERIMENT = "ieee-cis-fraud"
REGISTERED_MODEL = "fraud-scorer"

TARGET = "isFraud"
ID_COL = "TransactionID"
TIME_COL = "TransactionDT"  # seconds from an anonymised reference point

# ---- Raw request fields -------------------------------------------------------
# A curated subset of the 434 IEEE-CIS columns. Everything here can be known at
# authorisation time from the transaction itself, so the API stays stateless
# (no feature store needed). Aggregates like "card1 txn count in last 24h" would
# need one; see README "What I'd do next".
CATEGORICAL_FEATURES = [
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "M4",
    "M6",
    "DeviceType",
    "id_31",  # browser
]

NUMERIC_FEATURES = [
    "TransactionAmt",
    "card1", "card2", "card3", "card5",
    "addr1", "addr2",
    "dist1",
    "C1", "C2", "C5", "C6", "C9", "C11", "C13", "C14",
    "D1", "D2", "D3", "D4", "D10", "D15",
    "V12", "V13", "V45", "V87", "V258", "V294", "V307", "V310",
    "id_01", "id_02", "id_05", "id_06",
]

RAW_FEATURES = [TIME_COL] + NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ---- Engineered features (computed in fraud.features from raw fields) ---------
ENGINEERED_FEATURES = [
    "amt_log",
    "amt_cents",
    "hour_of_day",
    "day_of_week",
    "d1_norm",          # day index minus D1: approximate "card first seen" date
    "email_match",      # purchaser and recipient email domains equal
]

MODEL_FEATURES = NUMERIC_FEATURES + ENGINEERED_FEATURES + CATEGORICAL_FEATURES

# ---- Time-based split (days since reference) ---------------------------------
# IEEE-CIS train covers ~182 days. Train on the first ~4 months, tune on month 5,
# and hold month 6 back as "future traffic" that gets replayed through the live
# API for drift monitoring and the champion/challenger comparison.
TRAIN_END_DAY = 120
VALID_END_DAY = 150

# Alerting threshold is chosen on validation to hit this false positive rate.
TARGET_FPR = 0.02
