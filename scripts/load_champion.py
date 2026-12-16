"""Load the registered model by its alias and predict on a few sample rows.

    python scripts/load_champion.py

The serving code asks for the alias `champion` and never needs to know the version number.
"""

import os

import mlflow
import pandas as pd

# MLflow 3 refuses to deserialize any model unless this opt-in flag is set, because loading
# a model can run code from the artifact. We only load from our own local registry, which we
# trust, so we opt in here for this script only.
os.environ.setdefault("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "true")

# The tracking URI must be set before the model is loaded.
mlflow.set_tracking_uri("http://localhost:5000")
model = mlflow.pyfunc.load_model("models:/credit-default@champion")

rows = pd.read_csv("data/sample/credit_sample.csv").drop(columns=["default"]).head(5)
print("Predictions:", model.predict(rows))
