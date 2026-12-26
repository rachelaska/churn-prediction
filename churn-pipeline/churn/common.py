import os
from pathlib import Path

FEATURES = [
    "transactions_90d", "paid_90d", "cancellations_90d",
    "days_since_transaction", "latest_auto_renew", "latest_plan_days", "days_to_expiry",
]


def model_name():
    return os.getenv("MODEL_NAME", "kkbox-churn")


def economics():
    cost = float(os.getenv("ACTION_COST", "5"))
    loss = float(os.getenv("CHURN_LOSS", "50"))
    effectiveness = float(os.getenv("ACTION_EFFECTIVENESS", "0.5"))
    if cost < 0 or loss <= 0 or not 0 < effectiveness <= 1:
        raise ValueError("Invalid action cost, churn loss, or effectiveness")
    return cost, loss, effectiveness, cost / (loss * effectiveness)


def feature_sql():
    return (Path(__file__).resolve().parent.parent / "sql" / "features.sql").read_text()
