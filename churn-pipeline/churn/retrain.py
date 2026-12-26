"""Train only when a newer fully labeled snapshot is available."""
import os

import psycopg
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from churn.common import model_name
from churn.train import train


def main():
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        snapshot = conn.execute("""
            SELECT max(snapshot_date) FROM (
                SELECT snapshot_date FROM churn_labels GROUP BY snapshot_date
                HAVING max(label_ready_at) <= CURRENT_DATE
            ) ready
        """).fetchone()[0]
    if snapshot is None:
        print("No mature snapshot")
        return
    client = MlflowClient()
    try:
        versions = client.search_model_versions(f"name='{model_name()}'")
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        versions = []
    for version in versions:
        if version.run_id:
            run = client.get_run(version.run_id)
            if run.data.params.get("snapshot") == str(snapshot):
                print("Snapshot already registered:", snapshot)
                return
    train(str(snapshot))


if __name__ == "__main__":
    main()
