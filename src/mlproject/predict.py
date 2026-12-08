"""Inference helpers."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd


def load_model(path: str = "models/model.joblib"):
    return joblib.load(path)


def predict_proba(model, df: pd.DataFrame) -> np.ndarray:
    """Probability of default for each row."""
    return model.predict_proba(df)[:, 1]
