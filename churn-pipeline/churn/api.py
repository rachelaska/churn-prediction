from contextlib import asynccontextmanager

import mlflow.sklearn
from mlflow import MlflowClient
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from churn.common import FEATURES, economics, model_name


@asynccontextmanager
async def lifespan(app):
    version = MlflowClient().get_model_version_by_alias(model_name(), "champion").version
    app.state.model = mlflow.sklearn.load_model(f"models:/{model_name()}/{version}")
    app.state.version = version
    _, _, _, app.state.threshold = economics()
    yield


app = FastAPI(title="Churn prediction", lifespan=lifespan)


class CustomerFeatures(BaseModel):
    transactions_90d: float = Field(ge=0)
    paid_90d: float
    cancellations_90d: float = Field(ge=0)
    days_since_transaction: float | None = Field(default=None, ge=0)
    latest_auto_renew: float | None = Field(default=None, ge=0, le=1)
    latest_plan_days: float | None = None
    days_to_expiry: float | None = None


@app.get("/health")
def health():
    return {"status": "ready", "model_version": app.state.version}


@app.post("/predict")
def predict(customer: CustomerFeatures):
    row = pd.DataFrame([customer.model_dump()], columns=FEATURES).astype(float)
    risk = float(app.state.model.predict_proba(row)[0, 1])
    return {"churn_probability": risk, "take_action": risk >= app.state.threshold,
            "threshold": app.state.threshold, "model_version": app.state.version}
