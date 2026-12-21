"""Feature and prediction drift on replayed traffic, with Evidently.

Reference = a sample of the training window, scored offline by the champion.
Current   = what the live API actually received and scored, cut into weekly
            windows. Each window becomes an Evidently snapshot in a local
            workspace, so `evidently ui` shows drift over time as a dashboard.

    python -m monitoring.drift                       # after monitoring.replay
    evidently ui --workspace ./workspace --port 8000  # open the dashboard

Outputs:
    workspace/                         Evidently workspace (dashboard)
    reports/drift_latest_week.html     full Evidently report for the last window
    reports/drift_summary.csv|json     per-window drift share and flagged features
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from evidently.sdk.models import PanelMetric
from evidently.sdk.panels import counter_panel, line_plot_panel, text_panel
from evidently.ui.workspace import Workspace

from fraud.config import (
    CATEGORICAL_FEATURES,
    DATA_DIR,
    MODELS_DIR,
    NUMERIC_FEATURES,
    REPORTS_DIR,
    ROOT,
    TIME_COL,
)
from fraud.features import add_engineered
from fraud.scorer import Scorer

# IEEE-CIS TransactionDT is seconds from an undisclosed start; the community
# consensus is 2017-11-30. Only used to put real dates on the dashboard axis.
DATASET_START = datetime(2017, 11, 30)
SECONDS_PER_DAY = 86_400

# Time-derived features drift by construction (d1_norm grows with the calendar),
# so they are excluded; everything else the model sees is monitored.
NUM_COLS = NUMERIC_FEATURES + ["amt_log", "amt_cents", "email_match"]
CAT_COLS = CATEGORICAL_FEATURES
SCORE_COL = "champion_score"
WATCH = ["TransactionAmt", "C1", "P_emaildomain", "DeviceType", "D15", SCORE_COL]


def _frame(raw: pd.DataFrame, scores) -> pd.DataFrame:
    f = add_engineered(raw)[NUM_COLS + CAT_COLS].copy()
    f[SCORE_COL] = list(scores)
    return f


def _drift_values(snapshot) -> tuple[float, int, dict[str, float], set[str]]:
    """Parse Evidently output. Returns overall share/count, the per-column drift
    score, and the set of columns Evidently judged drifted. Distance methods
    (Wasserstein, Jensen-Shannon) drift when score >= threshold; p-value tests
    (used on small windows) drift when p < threshold."""
    share, count, per_col, drifted = 0.0, 0, {}, set()
    for m in snapshot.dict()["metrics"]:
        cfg = m["config"]
        kind = cfg["type"].rsplit(":", 1)[-1]
        if kind == "DriftedColumnsCount":
            share, count = float(m["value"]["share"]), int(m["value"]["count"])
        elif kind == "ValueDrift":
            col, method, thr = cfg["column"], str(cfg.get("method", "")), float(cfg["threshold"])
            v = float(m["value"])
            per_col[col] = v
            if (v < thr) if "p_value" in method else (v >= thr):
                drifted.add(col)
    return share, count, per_col, drifted


def setup_dashboard(ws: Workspace, name: str):
    for p in ws.list_projects():
        if p.name == name:
            ws.delete_project(p.id)
    project = ws.create_project(name, description="Weekly drift of live API traffic vs the training window")
    d = project.dashboard
    d.add_panel(text_panel("Fraud scoring API: drift monitoring",
                           "Each point is one week of replayed traffic compared with the training window."))
    d.add_panel(counter_panel("Drifted features (latest week)",
                              [PanelMetric(legend="count", metric="DriftedColumnsCount", metric_labels={"value_type": "count"})],
                              size="half"))
    d.add_panel(counter_panel("Share of features drifted (latest week)",
                              [PanelMetric(legend="share", metric="DriftedColumnsCount", metric_labels={"value_type": "share"})],
                              size="half"))
    d.add_panel(line_plot_panel("Share of drifted features",
                                [PanelMetric(legend="share", metric="DriftedColumnsCount", metric_labels={"value_type": "share"})]))
    d.add_panel(line_plot_panel("Drift score: model output and key features",
                                [PanelMetric(legend=c, metric="ValueDrift", metric_labels={"column": c}) for c in WATCH]))
    return project


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(REPORTS_DIR / "replay_log.parquet"))
    ap.add_argument("--reference", default=str(DATA_DIR / "reference.parquet"))
    ap.add_argument("--workspace", default=str(ROOT / "workspace"))
    ap.add_argument("--window-days", type=int, default=7)
    ap.add_argument("--alert-share", type=float, default=0.3,
                    help="flag a window when more than this share of features drift "
                         "(a window is also flagged whenever the model's score distribution drifts)")
    args = ap.parse_args()

    champion = Scorer.load(MODELS_DIR / "champion")
    ref_raw = pd.read_parquet(args.reference)
    reference = _frame(ref_raw, champion.predict_proba(ref_raw))

    log = pd.read_parquet(args.log)
    log["window"] = (log[TIME_COL] // (args.window_days * SECONDS_PER_DAY)).astype(int)

    definition = DataDefinition(numerical_columns=NUM_COLS + [SCORE_COL], categorical_columns=CAT_COLS)
    ref_ds = Dataset.from_pandas(reference, data_definition=definition)

    ws = Workspace.create(args.workspace)
    project = setup_dashboard(ws, "fraud-scoring-api")

    rows, last_snapshot = [], None
    for w, chunk in log.groupby("window"):
        if len(chunk) < 500:  # too few rows for a stable test (usually a partial edge week)
            continue
        current = _frame(chunk, chunk[SCORE_COL])
        start = DATASET_START + timedelta(seconds=float(chunk[TIME_COL].min()))
        report = Report([DataDriftPreset()], include_tests=False)
        snap = report.run(Dataset.from_pandas(current, data_definition=definition), ref_ds,
                          timestamp=start, tags=["replay"], metadata={"window": str(w)})
        ws.add_run(project.id, snap)
        share, count, per_col, drifted_set = _drift_values(snap)
        drifted = sorted(drifted_set, key=lambda c: -per_col[c])
        rows.append({
            "week_start": start.date().isoformat(),
            "rows": len(chunk),
            "fraud_rate": float(chunk["isFraud"].mean()) if "isFraud" in chunk else None,
            "mean_score": float(chunk[SCORE_COL].mean()),
            "drift_share": share,
            "drifted_count": count,
            "alert": share > args.alert_share or SCORE_COL in drifted_set,
            "top_drifted": drifted[:6],
            "score_drift": per_col.get(SCORE_COL),
        })
        last_snapshot = snap
        flag = "ALERT" if rows[-1]["alert"] else "ok"
        print(f"{start.date()}  n={len(chunk):>6,}  drifted={count:>2} ({share:.0%})  {flag:5}  {', '.join(drifted[:4])}")

    REPORTS_DIR.mkdir(exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(REPORTS_DIR / "drift_summary.csv", index=False)
    (REPORTS_DIR / "drift_summary.json").write_text(json.dumps(rows, indent=2))
    if last_snapshot is not None:
        last_snapshot.save_html(str(REPORTS_DIR / "drift_latest_week.html"))
    print(f"\n{int(summary['alert'].sum())}/{len(summary)} windows flagged. "
          f"Dashboard: evidently ui --workspace {Path(args.workspace).name} --port 8000")


if __name__ == "__main__":
    main()
