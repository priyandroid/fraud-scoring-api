"""Data loading: the real IEEE-CIS files, or a schema-identical synthetic stand-in.

Real data:  put train_transaction.csv and train_identity.csv (and optionally
            test_transaction.csv / test_identity.csv) in data/raw/.
Synthetic:  used by CI and for a dry run before downloading the 1.3 GB Kaggle
            files. It has the same columns, a ~3.5% fraud rate, and drift
            injected into the last month so the monitoring has something to find.
            Never report metrics from it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fraud.config import (
    DATA_DIR,
    ID_COL,
    RAW_FEATURES,
    TARGET,
    TIME_COL,
    TRAIN_END_DAY,
    VALID_END_DAY,
)

RAW_DIR = DATA_DIR / "raw"
SECONDS_PER_DAY = 86_400


def _read_kaggle(split: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    txn_path = raw_dir / f"{split}_transaction.csv"
    idn_path = raw_dir / f"{split}_identity.csv"
    wanted = set(RAW_FEATURES) | {ID_COL, TARGET}

    txn_cols = pd.read_csv(txn_path, nrows=0).columns
    txn = pd.read_csv(txn_path, usecols=[c for c in txn_cols if c in wanted])

    idn = pd.read_csv(idn_path)
    # Kaggle quirk: test_identity uses "id-01" while train uses "id_01".
    idn.columns = [c.replace("-", "_") for c in idn.columns]
    idn = idn[[c for c in idn.columns if c in wanted]]

    return txn.merge(idn, on=ID_COL, how="left").sort_values(TIME_COL).reset_index(drop=True)


def load_kaggle_train(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    return _read_kaggle("train", raw_dir)


def load_kaggle_test(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Unlabelled, and later in time than train. Useful for a drift-only replay."""
    return _read_kaggle("test", raw_dir)


def kaggle_available(raw_dir: Path = RAW_DIR) -> bool:
    return (raw_dir / "train_transaction.csv").exists() and (raw_dir / "train_identity.csv").exists()


def make_synthetic(n: int = 120_000, seed: int = 7) -> pd.DataFrame:
    """Synthetic transactions with the IEEE-CIS schema used by this project."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(86_400, 86_400 + 182 * SECONDS_PER_DAY, n))
    day = t / SECONDS_PER_DAY
    late = day > VALID_END_DAY + 1  # the drifted "future" month

    def missing(values: np.ndarray, p) -> np.ndarray:
        out = np.asarray(values, dtype=object).copy()
        out[rng.random(n) < p] = None
        return out

    product = rng.choice(list("WCRHS"), n, p=[0.74, 0.12, 0.06, 0.05, 0.03])
    device = np.where(rng.random(n) < np.where(late, 0.55, 0.35), "mobile", "desktop")
    device = missing(device, 0.75)
    domains = ["gmail.com", "yahoo.com", "hotmail.com", "anonymous.com", "aol.com", "outlook.com"]
    p_email = rng.choice(domains, n, p=[0.45, 0.2, 0.12, 0.1, 0.07, 0.06]).astype(object)
    p_email[late & (rng.random(n) < 0.08)] = "protonmail.com"  # new domain appears
    r_email = missing(np.where(rng.random(n) < 0.6, p_email, rng.choice(domains, n)), 0.7)

    # latent risk drives the label and leaks into several features
    risk = rng.normal(0, 1, n) + 1.2 * (product == "C") + 0.6 * (p_email == "anonymous.com")
    fraud = (risk + rng.normal(0, 1.6, n) > 3.6).astype(int)

    amt = np.round(np.exp(rng.normal(4.0 + 0.25 * late, 1.0, n)) * (1 + 0.15 * fraud), 3)
    c1 = rng.poisson(1.5 + 1.2 * fraud + 0.8 * late, n).astype(float)

    df = pd.DataFrame({
        ID_COL: np.arange(2_987_000, 2_987_000 + n),
        TIME_COL: t.round(),
        TARGET: fraud,
        "TransactionAmt": amt,
        "ProductCD": product,
        "card1": rng.integers(1000, 18400, n).astype(float),
        "card2": np.where(rng.random(n) < 0.02, np.nan, rng.integers(100, 600, n)),
        "card3": rng.choice([150.0, 185.0, 106.0], n, p=[0.88, 0.1, 0.02]),
        "card4": rng.choice(["visa", "mastercard", "american express", "discover"], n, p=[0.65, 0.32, 0.02, 0.01]),
        "card5": rng.choice([226.0, 224.0, 166.0, 102.0, 117.0], n),
        "card6": np.where(rng.random(n) < 0.25 + 0.1 * fraud, "credit", "debit"),
        "addr1": np.where(rng.random(n) < 0.11 + 0.1 * fraud, np.nan, rng.integers(100, 540, n)),
        "addr2": np.where(rng.random(n) < 0.11, np.nan, 87.0),
        "dist1": np.where(rng.random(n) < 0.6, np.nan, rng.exponential(30 + 30 * fraud, n)),
        "P_emaildomain": missing(p_email, 0.15),
        "R_emaildomain": r_email,
        "M4": missing(rng.choice(["M0", "M1", "M2"], n, p=[0.67, 0.2, 0.13]), 0.48),
        "M6": missing(rng.choice(["T", "F"], n, p=[0.43, 0.57]), 0.3),
        "DeviceType": device,
        "id_31": np.where(pd.isna(device), None,
                          rng.choice(["chrome 63.0", "mobile safari 11.0", "edge 16.0"], n).astype(object)),
    })
    for i, col in enumerate(["C2", "C5", "C6", "C9", "C11", "C13", "C14"]):
        df[col] = rng.poisson(1 + (i % 3) + 0.6 * fraud * (i % 2), n).astype(float)
    df["C1"] = c1
    for col, scale in [("D1", 80), ("D2", 90), ("D3", 15), ("D4", 100), ("D10", 110), ("D15", 140)]:
        vals = rng.exponential(scale * (1 - 0.3 * fraud), n).round()
        df[col] = np.where(rng.random(n) < 0.3, np.nan, vals)
    for col in ["V12", "V13", "V45", "V87", "V258", "V294", "V307", "V310"]:
        df[col] = np.where(rng.random(n) < 0.4, np.nan, rng.gamma(1 + 0.3 * fraud, 1.0, n).round(2))
    for col in ["id_01", "id_02", "id_05", "id_06"]:
        df[col] = np.where(pd.isna(device), np.nan, rng.normal(fraud * 1.5, 10, n).round())
    df["id_02"] = np.abs(df["id_02"]) * 10_000
    return df


def time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Out-of-time split: train | validation | future (replayed through the API)."""
    day = df[TIME_COL] / SECONDS_PER_DAY
    return (
        df[day < TRAIN_END_DAY].reset_index(drop=True),
        df[(day >= TRAIN_END_DAY) & (day < VALID_END_DAY)].reset_index(drop=True),
        df[day >= VALID_END_DAY].reset_index(drop=True),
    )


def load_dataset(synthetic: bool | None = None) -> tuple[pd.DataFrame, str]:
    """Return (frame, source_name). Prefers real data when it is present."""
    if synthetic is None:
        synthetic = not kaggle_available()
    if synthetic:
        return make_synthetic(), "synthetic"
    return load_kaggle_train(), "ieee-cis"
