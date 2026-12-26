"""Set CHURN_PROJECT_DIR and CHURN_PYTHON before starting Airflow."""
import os
from datetime import datetime, timezone

from airflow import DAG
from airflow.operators.bash import BashOperator

project = os.environ["CHURN_PROJECT_DIR"]
project_python = os.environ.get("CHURN_PYTHON", os.path.join(project, ".venv", "bin", "python"))
with DAG(
    dag_id="churn_training",
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    schedule="0 6 1 * *",
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1},
    tags=["churn"],
) as dag:
    train = BashOperator(
        task_id="train_if_new_snapshot",
        bash_command='cd "$CHURN_PROJECT_DIR" && "$CHURN_PYTHON" -m churn.retrain',
        env={"CHURN_PROJECT_DIR": project, "CHURN_PYTHON": project_python},
        append_env=True,
    )
