# Fraud Scoring API: real-time scoring, shadow deployment and drift monitoring on AWS

A fraud model trained on IEEE-CIS (590k card transactions), served as a FastAPI service on AWS EC2.
CI/CD ships every push, and the monitoring loop replays later traffic to catch feature drift
and to test a challenger model in shadow mode before promoting it.

```mermaid
flowchart LR
    subgraph Train["Training (local)"]
        D[IEEE-CIS<br/>time-based split] --> T[LightGBM champion<br/>CatBoost challenger]
        T --> R[(MLflow tracking<br/>+ model registry)]
        R -- "aliases: champion / challenger" --> E[models/]
    end
    subgraph CI["GitHub Actions"]
        P[push to main] --> Te[pytest + docker smoke test] --> B[build image -> ECR] --> S[SSM deploy + health check<br/>auto-rollback]
    end
    subgraph AWS["AWS EC2 (Docker)"]
        API["FastAPI /predict<br/>champion decides"] -. background task .-> SH[challenger scores<br/>in shadow]
        API --> L[(prediction log<br/>buffer + CloudWatch)]
        SH --> L
    end
    E --> P
    S --> API
    subgraph Mon["Monitoring"]
        RP[replay later month<br/>through live API] --> API
        L --> DR[Evidently drift<br/>weekly dashboard]
        L --> CC[champion vs challenger<br/>paired bootstrap]
        LO[Locust load test] --> API
    end
```

## Results

> Fill this table from your own run on the real Kaggle data (`make train`, then deploy, then
> `make loadtest monitor API_URL=http://<ec2-ip>`). The committed `models/` were trained on
> **synthetic** data so CI works before you download Kaggle; `GET /models` reports `data_source`
> so nobody is misled.

| | Value |
|---|---|
| Out-of-time validation ROC-AUC / PR-AUC (champion) | _from `reports/training_results.json`_ |
| Recall at 2% FPR | _" "_ |
| Model latency per request (p50 / p95) | _from `reports/shadow_comparison.md`_ |
| Load test on EC2 t3.small, 50 users: RPS / p95 | _from `reports/locust_summary.json`_ |
| Weeks flagged for drift / top drifting features | _from `reports/drift_summary.csv`_ |
| Champion vs challenger PR-AUC difference (95% CI) and decision | _from `reports/shadow_comparison.md`_ |

Dry run on synthetic data, all local (2 vCPU shared by API and Locust): 0.06 ms LightGBM and
0.14 ms CatBoost per request; about 650 RPS with p95 76 ms at 50 concurrent users with zero
failures; the injected drift in the final month was flagged in every week; and the challenger
was correctly **not** promoted (PR-AUC −0.018, 95% CI excluded zero).

## What is in here

| Path | What it does |
|---|---|
| `fraud/config.py` | One feature list shared by training, serving and monitoring |
| `fraud/features.py` | Feature engineering: a pandas path for training, a pure-Python path for single requests, tested for exact parity |
| `training/train.py` | Out-of-time split, LightGBM + CatBoost, threshold chosen at 2% FPR on validation, MLflow runs + registry + aliases |
| `training/export.py`, `promote.py` | Pull `@champion` / `@challenger` from the registry into `models/`; swap aliases after a winning shadow test |
| `app/main.py` | FastAPI `/predict`, `/health`, `/models`, shadow scoring in a background task, prediction log |
| `Dockerfile` | Slim, non-root image with a health check |
| `.github/workflows/ci-cd.yml` | Tests and a Docker smoke test on every PR; on main, build, push to ECR, deploy via SSM, public smoke test |
| `deploy/` | One-shot AWS bootstrap (ECR, EC2, IAM, GitHub OIDC), the on-instance deploy script with rollback, and teardown |
| `loadtest/` | Locust with real held-out transactions; summary to p50/p95/p99 and RPS |
| `monitoring/replay.py` | Sends the held-out final month through the live API in time order and collects the log |
| `monitoring/drift.py` | Weekly Evidently drift reports into a workspace with a dashboard; flags feature and prediction drift |
| `monitoring/shadow_compare.py` | Champion vs challenger on the replayed traffic with a paired bootstrap and an explicit promotion rule |

## Run it

```bash
make install
make data              # Kaggle CLI; accept the competition rules on kaggle.com first
make train             # or: make train-synthetic for a dry run without Kaggle
make mlflow-ui         # http://localhost:5000: runs, metrics, registry with aliases
make test
make serve             # http://localhost:8080/docs
make monitor           # replay -> drift -> shadow comparison (API must be running)
make dashboard         # Evidently UI at http://localhost:8000
make loadtest API_URL=http://localhost:8080
```

### Deploy to AWS

1. `GITHUB_REPO=<you>/fraud-scoring-api ./deploy/bootstrap_aws.sh` (defaults to `ap-south-1`, `t3.small`).
2. Paste the printed variables into GitHub → Settings → Secrets and variables → Actions → **Variables**.
3. Push to `main`. The workflow tests, builds, pushes to ECR and deploys; a failed health check rolls back to the previous image.
4. Run the load test and monitoring against the public URL:
   `make loadtest monitor API_URL=http://<ip>` (set `ADMIN_TOKEN` from SSM for the monitoring endpoints).
5. `./deploy/teardown_aws.sh` when you're done, to stop spending credits.

Cost: t3.micro and t3.small are free-tier eligible for accounts created on or after 15 July 2025,
which run on credits. Public IPv4 and ECR storage are billed against those credits too. Run the
teardown script when you finish.

## Design decisions

- **Out-of-time split, not random.** Train on days < 120, tune on days 120–150, and hold back the final month as "future traffic". A random split leaks future fraud patterns and inflates AUC.
- **Threshold set by false positive rate.** The operating point is the highest-recall threshold at ≤ 2% FPR on validation. In practice the alert budget, not AUC, decides how a fraud model is used.
- **Stateless features only.** Everything the model sees comes in the request, so the API needs no feature store. Velocity features (such as card transactions in the last hour) usually help most on this data; they would need Redis or DynamoDB and are the first item below.
- **Train/serve parity is tested.** Training uses pandas and serving uses a pure-Python path (about 100× faster for one row). `tests/test_features.py` checks the two give identical features, and `test_api_matches_offline_scoring` checks the API returns the offline score.
- **Shadow mode adds no latency.** The challenger runs in a FastAPI background task after the response is sent, inside a try/except, so a broken challenger can never affect a live decision.
- **Promotion is a statistical decision.** The challenger replaces the champion only if its PR-AUC gain has a 95% paired-bootstrap CI above zero, recall at the operating point does not drop, and p95 latency stays under budget.
- **Drift alerts watch the model's output as well as its inputs.** Drift in raw features is common and often harmless (IEEE-CIS `D*` columns are time deltas that grow with the calendar). Drift in the score distribution is what changes alert volumes, so it raises an alert on its own.
- **EC2, not App Runner.** App Runner [stopped accepting new customers on 30 April 2026](https://docs.aws.amazon.com/apprunner/latest/dg/apprunner-availability-change.html). ECS Express Mode is the managed replacement but adds a load balancer cost. One EC2 instance with SSM deploys (no SSH port, no stored AWS keys thanks to GitHub OIDC) is the cheapest honest "deployed on AWS".
- **One uvicorn worker.** The shadow log buffer is per-process. You scale by adding instances behind a load balancer and moving the log to Kinesis Firehose → S3, not by adding workers.

## What I'd do next

1. Velocity features from a low-latency store (DynamoDB or ElastiCache), with point-in-time correct training data.
2. Stream the prediction log to S3 with Firehose and run drift as a scheduled job, alerting through CloudWatch alarms.
3. ECS Express Mode or ECS on Fargate behind an ALB for blue/green deploys and autoscaling; Terraform for infrastructure.
4. Label-delay-aware monitoring: chargebacks arrive weeks later, so track proxy metrics (alert rate, score drift) until labels mature.
