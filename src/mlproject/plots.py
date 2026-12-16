"""Figures logged with every MLflow run: ROC curve and permutation importance.

Both work for any classifier of the `model` config group. Permutation importance is
measured on the raw input columns of the test split, so it is comparable across models
(it shuffles one column and measures how much the ROC-AUC drops).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # no display needed: figures are only saved

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

SERIES = "#257de0"  # one series per figure: the model of the run
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def _style(ax) -> None:
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT)


def roc_figure(y_true, proba, model_name: str):
    """ROC curve of the test split, with the chance diagonal as reference."""
    fpr, tpr, _ = roc_curve(y_true, proba)
    auc = roc_auc_score(y_true, proba)
    fig, ax = plt.subplots(figsize=(5, 5), dpi=120)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
    ax.text(0.62, 0.55, "chance", color=MUTED, rotation=45, fontsize=9)
    ax.plot(fpr, tpr, color=SERIES, linewidth=2)
    ax.set(xlim=(0, 1), ylim=(0, 1.01), aspect="equal")
    ax.set_xlabel("False positive rate", color=TEXT)
    ax.set_ylabel("True positive rate", color=TEXT)
    ax.set_title(f"ROC curve, {model_name} (AUC {auc:.3f})", color=TEXT, loc="left")
    _style(ax)
    fig.tight_layout()
    return fig


def permutation_importances(model, X: pd.DataFrame, y, seed: int, repeats: int = 5) -> pd.DataFrame:
    """Drop in ROC-AUC when each raw column is shuffled, mean and std over `repeats`."""
    res = permutation_importance(
        model, X, y, scoring="roc_auc", n_repeats=repeats, random_state=seed, n_jobs=1
    )
    table = pd.DataFrame(
        {"feature": X.columns, "mean": res.importances_mean, "std": res.importances_std}
    )
    return table.sort_values("mean", ascending=False, ignore_index=True)


def importance_figure(table: pd.DataFrame, model_name: str):
    """Horizontal bars, most important feature on top, with one standard deviation."""
    data = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 0.45 * len(data) + 1.2), dpi=120)
    ax.barh(data["feature"], data["mean"], height=0.6, color=SERIES)
    ax.errorbar(data["mean"], data["feature"], xerr=data["std"], fmt="none", ecolor=TEXT, lw=1)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_xlabel("Drop in test ROC-AUC when the column is shuffled", color=TEXT)
    ax.set_title(f"Permutation importance, {model_name}", color=TEXT, loc="left")
    _style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig
