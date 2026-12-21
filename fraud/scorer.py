"""A thin, framework-agnostic wrapper around a trained model.

Each exported model lives in its own folder:

    models/<slot>/
        metadata.json   flavor, registry version, threshold, metrics
        model.txt       LightGBM booster   (flavor == "lightgbm")
        model.cbm       CatBoost model     (flavor == "catboost")
        encoder.json    category mapping   (LightGBM only)

The API only ever talks to `Scorer`, so swapping LightGBM for CatBoost (or
promoting the challenger) is a file change, not a code change.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fraud.config import CATEGORICAL_FEATURES, MODEL_FEATURES
from fraud.features import CategoryEncoder, add_engineered, engineer_record

_CAT_POS = [(MODEL_FEATURES.index(c), c) for c in CATEGORICAL_FEATURES]


@dataclass
class Scorer:
    flavor: str
    model: object
    metadata: dict
    encoder: CategoryEncoder | None = None

    @property
    def threshold(self) -> float:
        return float(self.metadata["threshold"])

    @property
    def version(self) -> str:
        return f"{self.metadata['name']}:v{self.metadata['version']}"

    def prepare(self, features: pd.DataFrame) -> pd.DataFrame:
        """features: output of add_engineered()."""
        if self.flavor == "lightgbm":
            return self.encoder.transform(features)
        return features  # CatBoost takes raw strings for categoricals

    def predict_proba(self, raw: pd.DataFrame) -> np.ndarray:
        return self.predict_proba_features(add_engineered(raw))

    def predict_record(self, record: dict) -> float:
        """Low-latency path for a single API request (no pandas)."""
        row = engineer_record(record)
        if self.flavor == "lightgbm":
            x = np.array([self.encoder.encode_row(row, _CAT_POS)], dtype=np.float64)
            return float(self.model.predict(x, num_threads=1)[0])
        return float(self.model.predict([row], prediction_type="Probability", thread_count=1)[0][1])

    def predict_proba_features(self, features: pd.DataFrame) -> np.ndarray:
        x = self.prepare(features)
        if self.flavor == "lightgbm":
            return self.model.predict(x, num_threads=1)
        return self.model.predict(x, prediction_type="Probability", thread_count=1)[:, 1]

    # ---- persistence -----------------------------------------------------------
    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        if self.flavor == "lightgbm":
            self.model.save_model(str(folder / "model.txt"))
            self.encoder.save(folder / "encoder.json")
        else:
            self.model.save_model(str(folder / "model.cbm"))
        (folder / "metadata.json").write_text(json.dumps(self.metadata, indent=2))

    @classmethod
    def load(cls, folder: Path) -> "Scorer":
        folder = Path(folder)
        meta = json.loads((folder / "metadata.json").read_text())
        flavor = meta["flavor"]
        if flavor == "lightgbm":
            import lightgbm as lgb

            model = lgb.Booster(model_file=str(folder / "model.txt"))
            return cls(flavor, model, meta, CategoryEncoder.load(folder / "encoder.json"))
        if flavor == "catboost":
            from catboost import CatBoostClassifier

            model = CatBoostClassifier()
            model.load_model(str(folder / "model.cbm"))
            return cls(flavor, model, meta)
        raise ValueError(f"unknown flavor {flavor!r}")


def categorical_indices() -> list[int]:
    return [MODEL_FEATURES.index(c) for c in CATEGORICAL_FEATURES]
