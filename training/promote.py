"""Swap champion and challenger in the registry after a shadow comparison
says the challenger wins, then re-export. Commit models/ and push: CI redeploys.

    python -m training.promote          # swap
    python -m training.promote --dry-run
"""
from __future__ import annotations

import argparse

import mlflow
from mlflow.tracking import MlflowClient

from fraud.config import MLFLOW_TRACKING_URI, REGISTERED_MODEL
from training.export import main as export


def main(dry_run: bool = False) -> None:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    champ = client.get_model_version_by_alias(REGISTERED_MODEL, "champion")
    chall = client.get_model_version_by_alias(REGISTERED_MODEL, "challenger")
    print(f"current: champion=v{champ.version} challenger=v{chall.version}")
    if dry_run:
        return
    client.set_registered_model_alias(REGISTERED_MODEL, "champion", chall.version)
    client.set_registered_model_alias(REGISTERED_MODEL, "challenger", champ.version)
    client.set_model_version_tag(REGISTERED_MODEL, chall.version, "promoted_from", "challenger")
    print(f"promoted: champion=v{chall.version} challenger=v{champ.version}")
    export()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args().dry_run)
