"""Training logic, free of any framework glue so it is easy to test."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from mlproject.data import load_data
from mlproject.evaluate import evaluate
from mlproject.features import build_pipeline


@dataclass
class TrainResult:
    model: Any
    metrics: dict[str, float]
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_test: pd.Series


def fit_and_evaluate(cfg, data_path: str | None = None) -> TrainResult:
    """Train on the configured data and evaluate on a held-out split.

    `cfg` can be a dict or an OmegaConf object: only indexing is used.
    """
    X, y = load_data(data_path or cfg["data"]["raw_path"], cfg["data"]["target"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["data"]["test_size"], random_state=cfg["seed"], stratify=y
    )
    model = build_pipeline(cfg["model"], cfg["seed"])
    model.fit(X_train, y_train)
    return TrainResult(
        model=model,
        metrics=evaluate(model, X_test, y_test),
        X_train=X_train,
        X_test=X_test,
        y_test=y_test,
    )
