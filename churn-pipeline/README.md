# Automated churn prediction

A hands-on, local learning project using Python, PostgreSQL, Airflow, MLflow and FastAPI.

## 1. Understand the target

Use the [KKBox competition data](https://www.kaggle.com/c/kkbox-churn-prediction-challenge/data).
Download and extract **train.csv** and **transactions.csv** into `data/` after accepting
the competition rules. These are the v1 files. The loader assumes their original column order.
The competition predicts failure to renew within 30 days of expiration. Its training cohort
expires in February 2017. Features use transactions through February 28. Some customers
may already have expired by that date, so this is an end-of-month competition benchmark.
For a real pre-expiry intervention, define a per-customer decision date and rebuild
both features and labels around that date. The 90-day transaction window is a baseline.

The full import can require substantial disk space and time. Listening logs and member
attributes are deliberately omitted from this first baseline.

## 2. Start local services

From this directory, with Python 3.11 and Docker Compose installed, run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
set -a
source .env
set +a
docker compose up -d --build postgres mlflow
docker compose ps
```

Wait for PostgreSQL and the MLflow UI at http://localhost:5000 to be ready.
The local credentials are for this isolated exercise only. Do not expose these services
publicly. On a fresh database, load the files

```bash
python -m churn.load --transactions data/transactions.csv --labels data/train.csv
```

The import is transactional and refuses to overwrite existing rows. The schema is
initialized only when the PostgreSQL volume is first created. Inspect rows with

```bash
docker compose exec postgres psql -U churn -d churn -c 'SELECT count(*), avg(is_churn) FROM churn_labels'
```

## 3. Train and inspect

```bash
python -m churn.train --snapshot 2017-02-28
```

Read `sql/features.sql` and `churn/train.py`. SQL limits transactions to the snapshot
and produces one row per labeled customer. The model uses median imputation,
standardization and logistic regression. A separate holdout fits sigmoid calibration.
A third holdout measures ROC AUC, average precision, Brier score and log loss.
The MLflow artifact `evaluation/calibration.csv` contains a reliability table.
The split is stratified by customer because this initial dataset has one cohort.
It cannot establish performance on future months. With additional cohorts, use
chronological train/calibration/test splits and keep customers from crossing splits
where appropriate before relying on results.

Open MLflow at http://localhost:5000. Inspect the run, parameters, metrics and registered
model version. Record the version number. The logged decision cost is an estimate
under the assumed intervention effectiveness, without causal validation.

## 4. Choose an action threshold

If an action costs C, churn costs L, and the action prevents fraction e of otherwise
occurring churn, act when p × L × e ≥ C. The example uses C=5, L=50 and e=0.5,
giving a threshold of 0.20. Change the environment variables for your own assumptions.
A threshold above 1 means no customer should be selected. Estimate effectiveness
from a randomized retention experiment before using this in production. Compare
calibration and estimated cost against no action and other policies on held-out data.

## 5. Promote and serve

Replace 1 with the registered version shown in MLflow

```bash
python -m churn.registry 1
docker compose --profile serving up -d --build api
docker compose logs api
```

After startup, open http://localhost:8000/docs or call

```bash
curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"transactions_90d":3,"paid_90d":450,"cancellations_90d":0,"days_since_transaction":12,"latest_auto_renew":1,"latest_plan_days":30,"days_to_expiry":18}'
```

The endpoint expects the same engineered features as SQL. It returns calibrated risk,
the action decision and threshold. Set serving economics in `compose.yaml` to match
training if you change the defaults. The API loads the champion at startup.

## 6. Practice retraining and rollback

The scheduled job checks monthly for a newer fully labeled snapshot and skips one
already registered. The KKBox v1 files contain only one labeled cohort. For real
retraining, ingest a new cohort into `churn_labels` with its snapshot date and the
date its outcome is fully observable, and append its historical transactions to
`transactions`. Avoid duplicate transaction imports. Do not invent labels from
unmatured outcomes. The current training script trains on the latest cohort only.

Run the trigger manually first

```bash
python -m churn.retrain
```

For local Airflow, use a separate environment. If using the `churn-env` Conda
environment, activate it first. From the project directory run

```bash
conda activate churn-env
export CHURN_PROJECT_DIR="$PWD"
export CHURN_PYTHON="$(python -c 'import sys; print(sys.executable)')"
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export DATABASE_URL="postgresql://churn:churn@127.0.0.1:5432/churn"
export MLFLOW_TRACKING_URI="http://127.0.0.1:5000"
python -m venv .airflow-venv
.airflow-venv/bin/python -m pip install 'apache-airflow==2.10.5' --constraint 'https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.11.txt'
source .airflow-venv/bin/activate
airflow standalone
```

For a regular project venv, activate it in place of the Conda environment before
setting `CHURN_PYTHON`. Open http://127.0.0.1:8080 using the credentials printed
by standalone. Enable the `churn_training` DAG and trigger it manually.
The task invokes `CHURN_PYTHON` in a separate process. It should skip the
already registered February snapshot. Export the same variables when restarting
Airflow in a new terminal. The current schedule is monthly at 06:00 UTC.
This is a learning setup, not a production deployment.

For a rollback rehearsal with only one cohort, run `python -m churn.train --snapshot 2017-02-28`
a second time to register another version. This repeats the same data and settings,
so predictions may be identical. The health endpoint still identifies the loaded version.

Training registers candidates without changing the champion. Review the new version's
metrics, then promote it and restart the API. To test rollback, record the old version,
set the alias back to it and restart

```bash
python -m churn.registry 2
docker compose --profile serving restart api
# Verify /predict, then restore the previous version (example 1)
python -m churn.registry 1
docker compose --profile serving restart api
```

Use actual registered version numbers. Check the alias in MLflow and call `curl http://localhost:8000/health` after each restart
to verify the loaded version. Compare predictions before and after. Automatic promotion is intentionally absent so you can review each
candidate. Production work includes monitoring drift, feature parity, data validation,
access controls, backups and a safe deployment process.

## Local checks

With the project virtual environment active, run `python -m pytest -q`.
These tests cover threshold validation and feature names. The database, registry,
API and rollback require the integration steps above.
