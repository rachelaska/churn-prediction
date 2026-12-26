import argparse

from mlflow import MlflowClient

from churn.common import model_name

parser = argparse.ArgumentParser()
parser.add_argument("version", type=int)
args = parser.parse_args()
client = MlflowClient()
version = client.get_model_version(model_name(), str(args.version))
if version.status != "READY":
    raise SystemExit("Model version is not ready")
registered = client.get_registered_model(model_name())
previous = registered.aliases.get("champion")
client.set_registered_model_alias(model_name(), "champion", str(args.version))
print(f"Champion: {previous} -> {args.version}")
