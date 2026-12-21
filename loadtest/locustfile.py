"""Load test for the fraud scoring API.

Each simulated client posts real held-out transactions (not one repeated
payload), so the test exercises realistic missing-value patterns.

    # headless, 50 users, 2 minutes, CSV + HTML report
    locust -f loadtest/locustfile.py --host http://<api-host> \
        --headless -u 50 -r 10 -t 2m --csv reports/locust --html reports/locust_report.html
    python -m loadtest.summarize reports/locust_stats.csv
"""
from __future__ import annotations

import random

import pandas as pd
from locust import FastHttpUser, between, task

from fraud.config import DATA_DIR
from monitoring.replay import to_payloads

try:
    _df = pd.read_parquet(DATA_DIR / "future.parquet").sample(5000, random_state=1, replace=True)
    PAYLOADS = to_payloads(_df)
except FileNotFoundError:  # running without training data: fall back to the schema example
    from app.schemas import EXAMPLE

    PAYLOADS = [EXAMPLE]


class FraudClient(FastHttpUser):
    # Payment authorisations arrive continuously; a short think time keeps
    # each user close to closed-loop pressure.
    wait_time = between(0.0, 0.05)

    @task(50)
    def predict(self):
        with self.client.post("/predict", json=random.choice(PAYLOADS), name="/predict", catch_response=True) as r:
            if r.status_code != 200 or "fraud_probability" not in r.text:
                r.failure(f"bad response {r.status_code}")

    @task(1)
    def health(self):
        self.client.get("/health", name="/health")
