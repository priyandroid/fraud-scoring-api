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

Measured on the IEEE-CIS data with an out-of-time split: the final month was held out and
replayed through the API deployed on AWS EC2 (t3.small, ap-south-1).

| | Value |
|---|---|
| Validation ROC-AUC / PR-AUC (champion, out-of-time) | 0.93 / 0.61 |
| Recall at 2% false positive rate | 0.61 (precision 0.53, 4% of transactions flagged) |
| Model inference per request, server-side (p50 / p95) | 0.36 ms / 1.5 ms |
| Load test, 50 concurrent users on one t3.small | 492 requests/s, p95 88 ms |
| Drift on replayed traffic | 1 of 6 weeks flagged; top features V307, V294, V310, id_31 |
| Champion vs challenger (shadow mode) | PR-AUC −0.022 (95% CI −0.029 to −0.015) → kept champion |

CI runs the full test suite on schema-identical synthetic data, so it never needs the Kaggle files.

### Screenshots

| API docs | Drift dashboard | CI/CD run |
|---|---|---|
| ![API docs](docs/api-docs.png) | ![Evidently drift dashboard](docs/evidently.png) | ![GitHub Actions run](docs/actions.png) |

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

GitHub now issues OIDC tokens whose subject includes numeric owner and repo IDs
(`repo:<owner>@<id>/<repo>@<id>:ref:refs/heads/main`). If the deploy fails with
"Not authorized to perform sts:AssumeRoleWithWebIdentity", set the role's trust-policy `sub`
to the exact value your workflow receives.

Cost: t3.micro and t3.small are free-tier eligible for accounts created on or after 15 July 2025,
which run on credits. Public IPv4 and ECR storage are billed against those credits too. The
deployment was torn down after the run; `bootstrap_aws.sh` brings it back in about 5 minutes.

## Design decisions

- **Out-of-time split, not random.** Train on days < 120, tune on days 120–150, and hold back the final month as "future traffic". A random split leaks future fraud patterns and inflates AUC.
- **Threshold set by false positive rate.** The operating point is the highest-recall threshold at ≤ 2% FPR on validation. In practice the alert budget, not AUC, decides how a fraud model is used.
- **Stateless features only.** Everything the model sees comes in the request, so the API needs no feature store. Velocity features (such as card transactions in the last hour) are the biggest known gain on this data; they would need Redis or DynamoDB and are the first item below.
- **Train/serve parity is tested.** Training uses pandas and serving uses a pure-Python path (about 100× faster for one row). `tests/test_features.py` checks the two give identical features, and `test_api_matches_offline_scoring` checks the API returns the offline score.
- **Shadow mode adds no latency.** The challenger runs in a FastAPI background task after the response is sent, inside a try/except, so a broken challenger can never affect a live decision.
- **Promotion is a statistical decision.** The challenger replaces the champion only if its PR-AUC gain has a 95% paired-bootstrap CI above zero, recall at the operating point does not drop, and p95 latency stays under budget. On the replayed month, CatBoost lost on PR-AUC with the whole interval below zero, so LightGBM stayed live.
- **Drift alerts watch the model's output as well as its inputs.** Drift in raw features is common and often harmless, while drift in the score distribution changes alert volumes, so it raises an alert on its own. In the replay, the anonymised V-features V307, V294 and V310 and the browser version (id_31) drifted most, and one of six weeks crossed the alert rule.
- **EC2, not App Runner.** App Runner [stopped accepting new customers on 30 April 2026](https://docs.aws.amazon.com/apprunner/latest/dg/apprunner-availability-change.html). ECS Express Mode is the managed replacement but adds a load balancer cost. One EC2 instance with SSM deploys (no SSH port, no stored AWS keys thanks to GitHub OIDC) is the cheapest honest "deployed on AWS".
- **One uvicorn worker.** The shadow log buffer is per-process. You scale by adding instances behind a load balancer and moving the log to Kinesis Firehose → S3, not by adding workers.

## What I'd do next

1. Velocity features from a low-latency store (DynamoDB or ElastiCache), with point-in-time correct training data.
2. Stream the prediction log to S3 with Firehose and run drift as a scheduled job, alerting through CloudWatch alarms.
3. ECS Express Mode or ECS on Fargate behind an ALB for blue/green deploys and autoscaling; Terraform for infrastructure.
4. Label-delay-aware monitoring: chargebacks arrive weeks later, so track proxy metrics (alert rate, score drift) until labels mature.
