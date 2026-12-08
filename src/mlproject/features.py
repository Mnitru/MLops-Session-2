"""Feature engineering and the full model pipeline.

All preprocessing lives inside the pipeline, so it is fitted on training data only
(no leakage) and the same steps run at prediction time (no training-serving skew).
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from mlproject.data import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features without modifying the input."""
    out = df.copy()
    out["loan_to_income"] = out["loan_amount"] / out["income"]
    return out


def build_pipeline(n_estimators: int, max_depth: int, seed: int) -> Pipeline:
    numeric = [*NUMERIC_COLUMNS, "loan_to_income"]
    preprocess = ColumnTransformer(
        [
            (
                "num",
                Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                numeric,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
        ]
    )
    return Pipeline(
        [
            ("features", FunctionTransformer(add_features)),
            ("prep", preprocess),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=n_estimators, max_depth=max_depth, random_state=seed, n_jobs=1
                ),
            ),
        ]
    )
