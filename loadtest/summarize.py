"""Turn Locust's CSV output into the numbers that go in the README.

    python -m loadtest.summarize reports/locust_stats.csv [--label "EC2 t3.small, 50 users"]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stats_csv")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    df = pd.read_csv(args.stats_csv)
    row = df[df["Name"] == "/predict"].iloc[0]
    out = {
        "label": args.label,
        "requests": int(row["Request Count"]),
        "failures": int(row["Failure Count"]),
        "rps": round(float(row["Requests/s"]), 1),
        "p50_ms": float(row["50%"]),
        "p95_ms": float(row["95%"]),
        "p99_ms": float(row["99%"]),
        "max_ms": float(row["Max Response Time"]),
    }
    Path(args.stats_csv).with_name("locust_summary.json").write_text(json.dumps(out, indent=2))
    print(f"| Setup | Requests | Failures | RPS | p50 | p95 | p99 |\n|---|---|---|---|---|---|---|\n"
          f"| {out['label']} | {out['requests']:,} | {out['failures']} | {out['rps']} | "
          f"{out['p50_ms']:.0f} ms | {out['p95_ms']:.0f} ms | {out['p99_ms']:.0f} ms |")


if __name__ == "__main__":
    main()
