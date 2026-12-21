"""Replay "future" transactions through the live API, in time order, and collect
what the API saw and scored (including the shadow challenger) for drift and
champion/challenger analysis.

    python -m monitoring.replay --api-url http://<host> --sample 30000
    python -m monitoring.replay --api-url http://localhost:8080          # all rows

Output: reports/replay_log.parquet  (one row per transaction: request features,
        champion/challenger scores, server-side model latency, client latency,
        and the true label joined back from the dataset)
"""
from __future__ import annotations

import argparse
import asyncio
import math
import os
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from fraud.config import DATA_DIR, ID_COL, RAW_FEATURES, REPORTS_DIR, TARGET, TIME_COL

PULL_EVERY = 5_000  # pull the server log this often so its ring buffer never overflows


def to_payloads(df: pd.DataFrame) -> list[dict]:
    cols = [ID_COL] + RAW_FEATURES
    out = []
    for rec in df[cols].to_dict("records"):
        p = {}
        for k, v in rec.items():
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            p[k] = v.item() if hasattr(v, "item") else v
        p[ID_COL] = int(p[ID_COL])
        out.append(p)
    return out


async def pull_log(client: httpx.AsyncClient, since: int, headers: dict) -> tuple[list[dict], int]:
    events = []
    while True:
        r = await client.get("/monitoring/predictions", params={"since": since, "limit": 20000}, headers=headers)
        r.raise_for_status()
        body = r.json()
        events += body["events"]
        if body["count"] == 0:
            return events, since
        since = body["next_since"]


async def replay(api_url: str, payloads: list[dict], concurrency: int, admin_token: str | None):
    headers = {"X-Admin-Token": admin_token} if admin_token else {}
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=api_url, timeout=30, limits=limits) as client:
        (await client.post("/monitoring/reset", headers=headers)).raise_for_status()
        sem = asyncio.Semaphore(concurrency)
        client_ms: dict[int, float] = {}
        errors = 0

        async def send(p: dict):
            nonlocal errors
            async with sem:
                t0 = time.perf_counter()
                try:
                    r = await client.post("/predict", json=p)
                    r.raise_for_status()
                    client_ms[p[ID_COL]] = (time.perf_counter() - t0) * 1000
                except httpx.HTTPError:
                    errors += 1

        events, since = [], 0
        t_start = time.perf_counter()
        for i in range(0, len(payloads), PULL_EVERY):
            await asyncio.gather(*(send(p) for p in payloads[i:i + PULL_EVERY]))
            await asyncio.sleep(0.5)  # let background shadow tasks finish
            new, since = await pull_log(client, since, headers)
            events += new
            done = min(i + PULL_EVERY, len(payloads))
            print(f"  sent {done:,}/{len(payloads):,}  logged {len(events):,}  "
                  f"{done / (time.perf_counter() - t_start):,.0f} req/s  errors={errors}")
        await asyncio.sleep(1)
        new, since = await pull_log(client, since, headers)
        events += new
    return events, client_ms, errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-url", default=os.getenv("API_URL", "http://localhost:8080"))
    ap.add_argument("--source", default=str(DATA_DIR / "future.parquet"),
                    help="parquet of transactions to replay (default: held-out final month)")
    ap.add_argument("--sample", type=int, default=None, help="replay a random subset, kept in time order")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--admin-token", default=os.getenv("ADMIN_TOKEN"))
    ap.add_argument("--out", default=str(REPORTS_DIR / "replay_log.parquet"))
    args = ap.parse_args()

    df = pd.read_parquet(args.source)
    if args.sample and args.sample < len(df):
        df = df.sample(args.sample, random_state=0)
    df = df.sort_values(TIME_COL).reset_index(drop=True)
    print(f"replaying {len(df):,} transactions to {args.api_url} (concurrency={args.concurrency})")

    t0 = time.perf_counter()
    events, client_ms, errors = asyncio.run(replay(args.api_url, to_payloads(df), args.concurrency, args.admin_token))
    secs = time.perf_counter() - t0

    log = pd.DataFrame([{**e["features"], **{k: v for k, v in e.items() if k != "features"}} for e in events])
    log = log.drop_duplicates(subset=[ID_COL], keep="last")
    log["client_ms"] = log[ID_COL].map(client_ms)
    if TARGET in df:
        log = log.merge(df[[ID_COL, TARGET]], on=ID_COL, how="left")
    log = log.sort_values(TIME_COL).reset_index(drop=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    log.to_parquet(args.out, index=False)
    lat = log["client_ms"].dropna()
    print(f"done in {secs:,.1f}s  logged={len(log):,}  errors={errors}  "
          f"client p50={np.percentile(lat, 50):.1f}ms p95={np.percentile(lat, 95):.1f}ms -> {args.out}")


if __name__ == "__main__":
    main()
