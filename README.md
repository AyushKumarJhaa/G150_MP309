# SCSE3040 MLOps Mini Project — Group G150 (MP309)

- **Group ID:** `G150`
- **Problem ID:** `MP309` — Helpline Call Length (Dehradun Citizen Helpline)
- **Faculty:** Dr. Ravi Pratap (Batch 45)

## Team Members

| Enrolment No. | Name | GitHub Handle |
|---|---|---|
| `S24CSEU1748` | Ayush Jha Kumar | `AyushKumarJhaa` |
| `S24CSEU1751` | Nimish Jain | `nimishhh25` |
| `S24CSEU1754` | Anika Nigam | `AnikaNigam` |

## Contribution Split

- **Ayush Jha Kumar (`AyushKumarJhaa`, `S24CSEU1748`):** Repository setup, DVC versioning (`data/raw/*.dvc`, `.dvc/config`), 7-issue data diagnostics (`src/mp309/diagnostics.py`), data cleaning (`src/mp309/cleaning.py`), MLflow tracking & model registry (`src/mp309/train.py`, `mlflow.db`, `models/model.joblib`), and holdout predictions (`predictions/holdout_predictions.csv`).
- **Nimish Jain (`nimishhh25`, `S24CSEU1751`):** FastAPI service & JSON logging (`app/main.py`), pytest + TestClient suite (`tests/test_pipeline.py`), containerization (`Dockerfile`, `.dockerignore`), GitHub Actions CI (`.github/workflows/ci.yml`), Kubernetes manifests (`k8s/deployment.yaml`, `k8s/service.yaml`), and drift monitoring / 70-30 retraining (`src/mp309/monitoring.py`, `src/mp309/run_pipeline.py`, `reports/findings.yaml`).

## Project Overview

This repository implements the end-to-end MLOps pipeline to predict helpline call duration (`handle_min`, in minutes) evaluated by **MAE**:

1. **Data Versioning (DVC):** Raw datasets (`data/raw/train.csv`, `data/raw/later.csv`) tracked with DVC (`.dvc` pointers committed, raw CSVs gitignored).
2. **Automated Data Diagnostics & Cleaning (`src/mp309/`):** Programmatic detection of the seven data quality checks (`leaking_column`, `unit_mixup`, `sentinel_value`, `duplicate_rows`, `stuck_sensor`, `target_typos`, `spelling_variants`) and reproducible cleaning pipeline configured via `params.yaml`.
3. **Experiment Tracking & Model Registry (MLflow):** Logged to `sqlite:///mlflow.db` with `data_sha256` verification, MAE metrics across 3+ candidate models, and `@champion` alias registration.
4. **Serving & Containerization (`app/main.py`, `Dockerfile`):** FastAPI service exposing `GET /health` and `POST /predict` with Pydantic schema validation (`agent_exp_months <= 150`, `previous_calls >= 0`) and structured JSON stdout logging.
5. **CI & Kubernetes (`.github/workflows/ci.yml`, `k8s/`):** Automated `pytest` CI pipeline (including `TestClient` API tests) and Kubernetes `Deployment` (`mp309-api`, 2 replicas) + `Service` (`mp309-svc`, port 80 -> 8000).
6. **Drift Monitoring, Retraining & Holdout Prediction:** 10-bin PSI drift analysis between cleaned `train.csv` and `later.csv`, per-team MAE breakdown, chronological 70/30 retrain evaluation (`v2` vs `v1` with 10% MAE improvement promotion rule), `reports/findings.yaml`, and `predictions/holdout_predictions.csv`.

## Quickstart

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m src.mp309.run_pipeline
.venv\Scripts\python -m pytest -v
.venv\Scripts\uvicorn app.main:app --host 0.0.0.0 --port 8000
```
