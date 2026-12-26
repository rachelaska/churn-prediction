import argparse
import os

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import psycopg
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from churn.common import FEATURES, economics, feature_sql, model_name


def train(snapshot):
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        with conn.cursor() as cur:
            cur.execute(feature_sql(), {"snapshot": snapshot})
            columns = [col.name for col in cur.description]
            frame = pd.DataFrame(cur.fetchall(), columns=columns)
    if frame.empty:
        raise ValueError("No mature labels for snapshot")
    X = frame[FEATURES].astype(float)
    y = frame["is_churn"].astype(int)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42
    )
    cost, loss, effectiveness, threshold = economics()
    with mlflow.start_run():
        base = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(max_iter=1000),
        )
        base.fit(X_train, y_train)
        model = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
        model.fit(X_cal, y_cal)
        p = model.predict_proba(X_test)[:, 1]
        action = p >= threshold
        actual = y_test.to_numpy()
        # Expected loss under the assumed action effectiveness, using observed outcomes.
        decision_cost = np.mean(action * cost + actual * loss * (1 - action * effectiveness))
        mlflow.log_params({
            "snapshot": str(snapshot), "estimator": "logistic_regression",
            "calibration": "sigmoid_holdout", "random_state": 42,
            "action_cost": cost, "churn_loss": loss, "effectiveness": effectiveness,
            "threshold": threshold, "features": ",".join(FEATURES),
        })
        mlflow.log_metrics({
            "roc_auc": roc_auc_score(actual, p),
            "average_precision": average_precision_score(actual, p),
            "brier": brier_score_loss(actual, p),
            "log_loss": log_loss(actual, p),
            "decision_cost_per_customer": decision_cost,
            "no_action_cost_per_customer": np.mean(actual * loss),
            "action_rate": np.mean(action),
        })
        observed, predicted = calibration_curve(actual, p, n_bins=10, strategy="quantile")
        reliability = pd.DataFrame({"mean_predicted": predicted, "observed_churn": observed})
        mlflow.log_text(reliability.to_csv(index=False), "evaluation/calibration.csv")
        example = X_train.head(5)
        info = mlflow.sklearn.log_model(
            model, name="model", input_example=example, serialization_format="cloudpickle",
            registered_model_name=model_name(),
            metadata={"snapshot": str(snapshot)},
        )
        print("Registered model:", info.model_uri)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True)
    train(parser.parse_args().snapshot)
