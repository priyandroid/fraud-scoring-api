"""Pull the `champion` and `challenger` aliases out of the MLflow registry into
models/<slot>/ so the Docker image ships exactly the registered versions.

    python -m training.export
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from fraud.config import MLFLOW_TRACKING_URI, MODELS_DIR, REGISTERED_MODEL


def export_alias(client: MlflowClient, alias: str, dest_root: Path = MODELS_DIR) -> dict:
    mv = client.get_model_version_by_alias(REGISTERED_MODEL, alias)
    local = Path(mlflow.artifacts.download_artifacts(f"models:/{REGISTERED_MODEL}@{alias}"))
    src = next(local.rglob("metadata.json")).parent  # .../artifacts/scorer

    dest = dest_root / alias
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(src, dest)

    meta_path = dest / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta.update(version=mv.version, alias=alias, mlflow_run_id=mv.run_id)
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"{alias}: {REGISTERED_MODEL} v{mv.version} ({meta['flavor']}) -> {dest}")
    return meta


def main() -> None:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    for alias in ("champion", "challenger"):
        export_alias(client, alias)


if __name__ == "__main__":
    main()
