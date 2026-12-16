"""Feature engineering and the full model pipeline.

All preprocessing lives inside the pipeline, so it is fitted on training data only
(no leakage) and the same steps run at prediction time (no training-serving skew).
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from mlproject.data import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features without modifying the input."""
    out = df.copy()
    out["loan_to_income"] = out["loan_amount"] / out["income"]
    return out


def build_classifier(model_cfg, seed: int):
    """The classifier named by the `model` config group (configs/model/*.yaml).

    A config without `name` is a random forest, the model of Session 1.
    """
    name = model_cfg.get("name", "random_forest")
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=model_cfg["n_estimators"],
            max_depth=model_cfg["max_depth"],
            random_state=seed,
            n_jobs=1,
        )
    if name == "logistic_regression":
        return LogisticRegression(
            C=model_cfg["C"], max_iter=model_cfg["max_iter"], random_state=seed
        )
    raise ValueError(f"unknown model: {name}")


def build_pipeline(model_cfg, seed: int) -> Pipeline:
    numeric = [*NUMERIC_COLUMNS, "loan_to_income"]
    preprocess = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                ),
                numeric,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
        ]
    )
    return Pipeline(
        [
            ("features", FunctionTransformer(add_features)),
            ("prep", preprocess),
            ("model", build_classifier(model_cfg, seed)),
        ]
    )
