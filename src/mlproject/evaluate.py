"""Metrics."""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score


def evaluate(model, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    proba = model.predict_proba(X)[:, 1]
    return {
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "accuracy": float(accuracy_score(y, model.predict(X))),
    }


def majority_baseline(y: pd.Series) -> float:
    """Accuracy of a model that always predicts the majority class."""
    share = float(y.mean())
    return max(share, 1 - share)
