"""Data loading and validation."""

from __future__ import annotations

import pandas as pd

TARGET = "default"
NUMERIC_COLUMNS = ["age", "income", "employment_years", "loan_amount", "credit_score", "late_payments"]
CATEGORICAL_COLUMNS = ["region"]
REQUIRED_COLUMNS = [*NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS, TARGET]


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Raise ValueError if the dataframe does not have the expected schema or valid ranges."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if (df["income"] <= 0).any():
        raise ValueError("income must be strictly positive")
    if not df[TARGET].isin([0, 1]).all():
        raise ValueError("target must be 0 or 1")
    return df


def load_data(path: str, target: str = TARGET) -> tuple[pd.DataFrame, pd.Series]:
    """Read the CSV, validate it and split it into features and target."""
    df = validate(pd.read_csv(path))
    return df.drop(columns=[target]), df[target]
