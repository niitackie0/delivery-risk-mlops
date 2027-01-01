# Delivery Risk MLOps

**Predicts whether an e-commerce order will arrive late, served as a monitored, automatically deployed API.**

[Live API docs](https://<your-domain>/docs) · [2-minute demo](<loom-link>) · [Drift report](https://<your-domain>/reports/drift)

> **Status: work in progress.** Built so far: the data pipeline, the leak-free feature module and the leakage tests.
> Everything else below describes the planned design. `<...>` and `[X]` mark links and results that do not exist yet.

---

## What it does

`POST /predict` takes an order (seller and customer zip prefixes, items, price, freight, weight, dimensions, category, purchase time, promised delivery date) and returns:

```json
{
  "late_probability": 0.71,
  "risk_band": "high",
  "top_reasons": ["long seller-to-customer distance", "short promised delivery window", "seller's past late rate"],
  "model_version": "3"
}
```

The response above is illustrative; replace it with a real one from your API.

## Architecture

<!-- Add the architecture diagram image here: docs/architecture.png -->

- **Training** runs locally and logs experiments and models to MLflow on the server.
- **Serving**: FastAPI in Docker, behind Caddy (HTTPS, basic auth), on one DigitalOcean Droplet run with Docker Compose.
- **Infrastructure**: Terraform creates the Droplet, firewall, SSH key, container registry and DNS record.
- **CI/CD**: GitHub Actions tests, builds, pushes to the registry and deploys on every push to `main`.
- **Monitoring**: Prometheus and Grafana for latency and errors; an hourly Evidently job compares live predictions with training data and publishes a drift report and a `drift_share` metric.

## Results (test period, never seen in training)

| Model | PR-AUC | Recall @ precision [P] |
| --- | --- | --- |
| Logistic regression baseline | [Y] | [ ] |
| LightGBM | [X] | [ ] |

| Service metric | Value |
| --- | --- |
| p50 latency | [ ] ms |
| p95 latency | [Z] ms |
| Throughput | [ ] requests/s |

Load test: Locust, [N] users, [duration], from [location].

## Design decisions

- **Time-based split**: train on 2017-01 to 2018-03, validate on 2018-04 to 2018-05, test on 2018-06 to 2018-08. No shuffling, so the test set behaves like the future.
- **Leakage guard**: only data known at purchase time is used. A test fails if delivery dates, carrier hand-off dates or review scores reach the feature builder.
- **Seller history without leakage**: a seller's past late rate uses only orders delivered before the current purchase.
- **One feature module** shared by training and the API, so features are computed the same way in both.
- **Champion alias**: the API loads `models:/delivery-risk@champion`; promoting a model means moving the alias.
- **One Droplet**: cheap and simple for a portfolio service; see the AWS mapping for the production version.

## Drift monitoring

`monitoring/replay.py` sends later orders to the live API in date order, producing real temporal drift. `--shift` exaggerates freight and distance to trigger the alert.

<!-- Add screenshots: Evidently report and Grafana drift panel -->

## Run it

```bash
# local
uv sync
make train                      # trains and logs to MLflow
docker compose -f deploy/docker-compose.yml up

# cloud
cd infra && terraform init && terraform apply
git push origin main            # GitHub Actions deploys
```

## Production on AWS

| This project | AWS equivalent |
| --- | --- |
| Droplet + Docker Compose | ECS on Fargate, or EC2 |
| DigitalOcean Container Registry | ECR |
| MLflow model registry | SageMaker Model Registry |
| Postgres prediction log | RDS, or S3 + Athena |
| Cron drift job | EventBridge Scheduler + Lambda, or SageMaker Model Monitor |
| Prometheus + Grafana | CloudWatch metrics and alarms |
| Caddy HTTPS | Application Load Balancer + ACM certificate |

## Repo structure

```
delivery-risk-mlops/
├── src/delivery_risk/
│   ├── data.py          # load and join the Olist tables, build the target
│   ├── features.py      # feature builder shared by training and the API
│   ├── train.py         # baseline, LightGBM, MLflow logging, registry alias
│   └── evaluate.py      # PR-AUC, calibration, threshold choice
├── api/
│   ├── main.py          # FastAPI: /predict, /health, /metrics
│   ├── schemas.py       # Pydantic request and response models
│   ├── explain.py       # SHAP top-3 reasons
│   └── Dockerfile
├── monitoring/
│   ├── drift_job.py     # Evidently report and drift_share metric
│   ├── replay.py        # sends later orders to the API to simulate traffic
│   ├── prometheus.yml
│   └── grafana/         # dashboard JSON and datasource
├── infra/
│   ├── main.tf          # Droplet, firewall, SSH key, registry, DNS
│   ├── variables.tf
│   ├── outputs.tf
│   └── cloud-init.yaml  # installs Docker, adds swap
├── deploy/
│   ├── docker-compose.yml
│   └── Caddyfile
├── .github/workflows/
│   ├── ci.yml           # lint and tests on every pull request
│   └── deploy.yml       # build, push, deploy on main
├── notebooks/01_eda.ipynb
├── tests/
├── pyproject.toml
└── README.md
```

## Limits and next steps

- Terraform state is local; next step is a remote backend.
- Retraining is triggered manually; next step is automatic retraining when drift persists.
- Single server, no high availability.
- Phase 2: semantic complaint search over customer reviews with multilingual embeddings and pgvector.

## Data

[Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Kaggle, CC BY-NC-SA 4.0). Raw data is not committed.
