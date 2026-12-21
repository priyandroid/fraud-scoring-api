"""Train the champion (LightGBM) and challenger (CatBoost), log both to MLflow,
register them, and set the `champion` / `challenger` aliases.

    python -m training.train              # real IEEE-CIS data if data/raw has it
    python -m training.train --synthetic  # schema-identical synthetic data (CI / dry run)

Then `python -m training.export` pulls the aliased versions into models/ for the
Docker image.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from mlflow.tracking import MlflowClient

from fraud.config import (
    CATEGORICAL_FEATURES,
    DATA_DIR,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    MODEL_FEATURES,
    REGISTERED_MODEL,
    TARGET,
    TARGET_FPR,
)
from fraud.data import load_dataset, time_split
from fraud.features import CategoryEncoder, add_engineered
from fraud.metrics import classification_report, threshold_at_fpr
from fraud.pyfunc import ScorerPyfunc
from fraud.scorer import Scorer

LGB_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_child_samples": 100,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "cat_smooth": 20,
    "verbose": -1,
    "seed": 42,
}
CB_PARAMS = {
    "iterations": 2000,
    "learning_rate": 0.08,
    "depth": 8,
    "l2_leaf_reg": 3,
    "eval_metric": "AUC",
    "random_seed": 42,
    "od_type": "Iter",
    "od_wait": 100,
    "verbose": 200,
}


def train_lightgbm(xtr, ytr, xva, yva):
    enc = CategoryEncoder().fit(xtr)
    dtr = lgb.Dataset(enc.transform(xtr), ytr, categorical_feature=CATEGORICAL_FEATURES, free_raw_data=False)
    dva = lgb.Dataset(enc.transform(xva), yva, reference=dtr)
    booster = lgb.train(
        {**LGB_PARAMS, "metric": "auc"},
        dtr,
        num_boost_round=3000,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(200)],
    )
    return booster, enc, {"best_iteration": booster.best_iteration, **LGB_PARAMS}


def train_catboost(xtr, ytr, xva, yva):
    model = CatBoostClassifier(**CB_PARAMS, cat_features=CATEGORICAL_FEATURES)
    model.fit(xtr, ytr, eval_set=(xva, yva), use_best_model=True)
    return model, {"best_iteration": model.get_best_iteration(), **CB_PARAMS}


def log_model_version(scorer: Scorer, params: dict, metrics: dict, sample: pd.DataFrame, tags: dict) -> str:
    """Log params/metrics/artifacts in the active run and register a version."""
    mlflow.log_params({k: v for k, v in params.items() if not isinstance(v, (list, dict))})
    mlflow.log_metrics(metrics)
    mlflow.set_tags(tags)

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "scorer"
        scorer.save(folder)
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=ScorerPyfunc(),
            artifacts={"scorer": str(folder)},
            code_paths=["fraud"],
            input_example=sample,
            registered_model_name=REGISTERED_MODEL,
        )
    return str(info.registered_model_version)


def main(synthetic: bool | None = None) -> dict:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    client = MlflowClient()

    raw, source = load_dataset(synthetic)
    train, valid, future = time_split(raw)
    print(f"[{source}] train={len(train):,} valid={len(valid):,} future={len(future):,} "
          f"fraud_rate={raw[TARGET].mean():.3%}")

    # Save the future month so replay/drift/load tests use the exact same rows.
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    future.to_parquet(DATA_DIR / "future.parquet", index=False)
    train.sample(min(len(train), 50_000), random_state=0).to_parquet(DATA_DIR / "reference.parquet", index=False)

    xtr, xva = add_engineered(train), add_engineered(valid)
    ytr, yva = train[TARGET].to_numpy(), valid[TARGET].to_numpy()
    sample = valid.drop(columns=[TARGET]).head(3)
    common_tags = {"data_source": source, "split": "time-based (days<120 | 120-150 | >=150)"}
    results = {}

    candidates = {
        "lightgbm": lambda: train_lightgbm(xtr, ytr, xva, yva),
        "catboost": lambda: train_catboost(xtr, ytr, xva, yva),
    }
    for flavor, fit in candidates.items():
        with mlflow.start_run(run_name=f"{flavor}-{source}") as run:
            t0 = time.time()
            if flavor == "lightgbm":
                model, enc, params = fit()
            else:
                (model, params), enc = fit(), None
            train_secs = time.time() - t0

            meta = {"name": REGISTERED_MODEL, "flavor": flavor, "version": "pending",
                    "threshold": 0.5, "features": MODEL_FEATURES, "data_source": source}
            scorer = Scorer(flavor, model, meta, enc)

            val_scores = scorer.predict_proba_features(xva)
            thr = threshold_at_fpr(yva, val_scores, TARGET_FPR)
            metrics = {f"val_{k}": v for k, v in classification_report(yva, val_scores, thr).items()}
            metrics.update(threshold=thr, train_seconds=train_secs)

            # single-row latency: what the API actually pays per request
            one = valid.drop(columns=[TARGET]).head(1)
            scorer.predict_proba(one)
            t0 = time.perf_counter()
            for _ in range(200):
                scorer.predict_proba(one)
            metrics["single_row_ms"] = (time.perf_counter() - t0) / 200 * 1000

            meta.update(threshold=thr, mlflow_run_id=run.info.run_id,
                        val_metrics={k: round(v, 5) for k, v in metrics.items()})
            version = log_model_version(scorer, params, metrics, sample, {**common_tags, "flavor": flavor})
            print(f"{flavor}: v{version} AUC={metrics['val_roc_auc']:.4f} PR-AUC={metrics['val_pr_auc']:.4f} "
                  f"recall@{TARGET_FPR:.0%}FPR={metrics['val_recall']:.3f} {metrics['single_row_ms']:.2f}ms/row")
            results[flavor] = {"version": version, **metrics}

    # First deployment: LightGBM serves, CatBoost shadows. The shadow comparison
    # on replayed traffic decides whether to swap (see training/promote.py).
    client.set_registered_model_alias(REGISTERED_MODEL, "champion", results["lightgbm"]["version"])
    client.set_registered_model_alias(REGISTERED_MODEL, "challenger", results["catboost"]["version"])
    print(f"aliases: champion=v{results['lightgbm']['version']} challenger=v{results['catboost']['version']}")

    out = Path("reports")
    out.mkdir(exist_ok=True)
    (out / "training_results.json").write_text(json.dumps({"source": source, **results}, indent=2))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="use synthetic data even if Kaggle files exist")
    args = ap.parse_args()
    main(synthetic=True if args.synthetic else None)
