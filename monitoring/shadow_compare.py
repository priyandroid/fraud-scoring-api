"""Champion vs challenger on replayed live traffic (shadow mode).

Both models scored every replayed request; only the champion's score was used.
Here we join the true labels back and decide, with uncertainty, whether the
challenger should be promoted.

Promotion rule (all must hold):
  1. challenger PR-AUC beats champion and the paired-bootstrap 95% CI of the
     difference excludes zero (PR-AUC is the metric that matters at ~3.5% fraud);
  2. recall at each model's own production threshold does not drop;
  3. challenger p95 model latency stays under the budget.

    python -m monitoring.shadow_compare
Outputs: reports/shadow_comparison.md, reports/shadow_comparison.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from fraud.config import MODELS_DIR, REPORTS_DIR, TARGET, TIME_COL
from fraud.metrics import classification_report
from fraud.scorer import Scorer

SECONDS_PER_WEEK = 7 * 86_400


def paired_bootstrap(y, a, b, metric, n_boot=1000, seed=0) -> tuple[float, float, float]:
    """Mean and 95% CI of metric(b) - metric(a), resampling transactions jointly."""
    rng = np.random.default_rng(seed)
    n, diffs = len(y), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].sum() == 0:
            continue
        diffs.append(metric(y[idx], b[idx]) - metric(y[idx], a[idx]))
    diffs = np.array(diffs)
    return float(diffs.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(REPORTS_DIR / "replay_log.parquet"))
    ap.add_argument("--latency-budget-ms", type=float, default=5.0)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    log = pd.read_parquet(args.log)
    log = log.dropna(subset=["champion_score", "challenger_score", TARGET])
    y = log[TARGET].to_numpy().astype(int)
    a = log["champion_score"].to_numpy()
    b = log["challenger_score"].to_numpy()

    champ = Scorer.load(MODELS_DIR / "champion")
    chall = Scorer.load(MODELS_DIR / "challenger")

    res = {
        "n_transactions": int(len(log)),
        "n_fraud": int(y.sum()),
        "champion": {"version": log["champion_version"].iloc[0], **classification_report(y, a, champ.threshold),
                     "p50_ms": float(log["champion_ms"].quantile(0.5)), "p95_ms": float(log["champion_ms"].quantile(0.95))},
        "challenger": {"version": log["challenger_version"].iloc[0], **classification_report(y, b, chall.threshold),
                       "p50_ms": float(log["challenger_ms"].quantile(0.5)), "p95_ms": float(log["challenger_ms"].quantile(0.95))},
    }
    pa, pb = a >= champ.threshold, b >= chall.threshold
    res["decision_agreement"] = float((pa == pb).mean())
    res["only_challenger_flags"] = {"count": int((pb & ~pa).sum()), "fraud": int((pb & ~pa & (y == 1)).sum())}
    res["only_champion_flags"] = {"count": int((pa & ~pb).sum()), "fraud": int((pa & ~pb & (y == 1)).sum())}
    res["score_spearman"] = float(pd.Series(a).corr(pd.Series(b), method="spearman"))

    m, lo, hi = paired_bootstrap(y, a, b, average_precision_score, args.n_boot)
    res["pr_auc_diff"] = {"mean": m, "ci95": [lo, hi]}
    m2, lo2, hi2 = paired_bootstrap(y, a, b, roc_auc_score, args.n_boot, seed=1)
    res["roc_auc_diff"] = {"mean": m2, "ci95": [lo2, hi2]}

    weekly = []
    for w, g in log.groupby(log[TIME_COL] // SECONDS_PER_WEEK):
        if g[TARGET].nunique() < 2 or len(g) < 500:
            continue
        weekly.append({"week": int(w), "n": len(g),
                       "champion_pr_auc": float(average_precision_score(g[TARGET], g["champion_score"])),
                       "challenger_pr_auc": float(average_precision_score(g[TARGET], g["challenger_score"]))})
    res["weekly"] = weekly

    checks = {
        "pr_auc_better_and_significant": lo > 0,
        "recall_not_worse": res["challenger"]["recall"] >= res["champion"]["recall"],
        "latency_within_budget": res["challenger"]["p95_ms"] <= args.latency_budget_ms,
    }
    res["checks"] = checks
    res["recommendation"] = "PROMOTE challenger" if all(checks.values()) else "KEEP champion"

    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "shadow_comparison.json").write_text(json.dumps(res, indent=2))

    c, s = res["champion"], res["challenger"]
    md = [
        "# Champion vs challenger (shadow mode, replayed traffic)",
        "",
        f"{res['n_transactions']:,} transactions, {res['n_fraud']:,} fraud. Both models scored every request; "
        "only the champion's decision was returned.",
        "",
        f"| | Champion ({c['version']}) | Challenger ({s['version']}) |",
        "|---|---|---|",
        f"| ROC-AUC | {c['roc_auc']:.4f} | {s['roc_auc']:.4f} |",
        f"| PR-AUC | {c['pr_auc']:.4f} | {s['pr_auc']:.4f} |",
        f"| Recall at production threshold | {c['recall']:.3f} | {s['recall']:.3f} |",
        f"| Precision at production threshold | {c['precision']:.3f} | {s['precision']:.3f} |",
        f"| False positive rate | {c['fpr']:.3%} | {s['fpr']:.3%} |",
        f"| Model latency p50 / p95 (ms) | {c['p50_ms']:.3f} / {c['p95_ms']:.3f} | {s['p50_ms']:.3f} / {s['p95_ms']:.3f} |",
        "",
        f"- PR-AUC difference (challenger − champion): {m:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}]",
        f"- ROC-AUC difference: {m2:+.4f}, 95% CI [{lo2:+.4f}, {hi2:+.4f}]",
        f"- Decisions agree on {res['decision_agreement']:.2%} of transactions; score Spearman ρ = {res['score_spearman']:.3f}",
        f"- Flagged only by challenger: {res['only_challenger_flags']['count']:,} "
        f"({res['only_challenger_flags']['fraud']:,} actually fraud); only by champion: "
        f"{res['only_champion_flags']['count']:,} ({res['only_champion_flags']['fraud']:,} fraud)",
        "",
        "Checks: " + ", ".join(f"{k} = {'pass' if v else 'fail'}" for k, v in checks.items()),
        "",
        f"**Recommendation: {res['recommendation']}**",
    ]
    (REPORTS_DIR / "shadow_comparison.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
