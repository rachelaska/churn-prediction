# Churn Prediction

A local machine learning pipeline that estimates subscription churn risk and applies a cost-based retention threshold. Built with Python, PostgreSQL, scikit-learn, MLflow, FastAPI, Airflow and Docker Compose.

## Architecture

```text
KKBox CSVs → PostgreSQL → SQL features → Training + calibration
                                              │
                                              ▼
                                       MLflow registry
                                              │ champion
                                              ▼
                                         FastAPI /predict

Airflow → Monthly check for new labeled snapshots → Train if needed
```

The training job registers candidates in MLflow. A model is promoted manually by assigning the `champion` alias. FastAPI loads that version at startup.

## Results

The February 2017 KKBox cohort contained 992,931 labeled customers, with 6.39% churn. The following results are from the recorded held-out test run.

| Metric | Result |
|---|---:|
| ROC AUC | 0.957 |
| Average precision | 0.630 |
| Brier score | 0.0317 |
| Log loss | 0.1083 |
| Estimated decision cost per customer | 2.327 |
| Estimated cost with no action | 3.196 |

The example action threshold is 20%, based on an action cost of 5, churn loss of 50 and assumed intervention effectiveness of 50%. The estimated cost reduction is about 27% under those assumptions. Actual intervention effectiveness requires an experiment.

**Evaluation limitation** — The benchmark uses a random customer split and February-end features. Some customers had already expired by the snapshot date. Results may overstate performance for a pre-expiration intervention. Future work includes decision-time features and chronological validation.

## Run locally

Requirements include Python 3.11, Docker Desktop with Compose, and the KKBox `train.csv` and `transactions.csv` files in `churn-pipeline/data/`. Review the [competition rules](https://www.kaggle.com/c/kkbox-churn-prediction-challenge/rules) before using the dataset. Raw data is excluded from Git.

From the repository root:

```bash
cd churn-pipeline
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export DATABASE_URL="postgresql://churn:churn@127.0.0.1:5432/churn"
export MLFLOW_TRACKING_URI="http://127.0.0.1:5000"
docker compose up -d --build postgres mlflow
```

For a **fresh database only**, import the CSVs and train:

```bash
python -m churn.load --transactions data/transactions.csv --labels data/train.csv
python -m churn.train --snapshot 2017-02-28
```

The import and feature query can take a while and require several GB of disk space. Open [MLflow](http://127.0.0.1:5000), note the registered model version, and promote it with `python -m churn.registry VERSION` using the actual version number.

For local API development, start `python -m uvicorn churn.api:app` and open [FastAPI docs](http://127.0.0.1:8000/docs). The local API and rollback flow were exercised successfully. The Docker-hosted API still needs its MLflow connection resolved.

## Project guide

- [Detailed setup, Airflow and rollback instructions](churn-pipeline/README.md)
- [SQL feature engineering](churn-pipeline/sql/features.sql)
- [Training and calibration](churn-pipeline/churn/train.py)
- [Airflow workflow](churn-pipeline/dags/churn_training.py)
- [Prediction service](churn-pipeline/churn/api.py)

Run unit tests from `churn-pipeline/` with `python -m pytest -q`. The scheduled workflow skips snapshots already registered. Retraining on a genuinely new labeled cohort remains to be tested.

## Contract summary LLM

[Project guide](contract-summary/README.md) — Compare prompting, ChromaDB retrieval and PEFT/LoRA using CUAD, with an offline demonstration and evaluation metrics.
