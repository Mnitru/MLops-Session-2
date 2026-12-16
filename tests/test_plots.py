"""Figures logged with each run (needs matplotlib, installed with .[tracking])."""

import pytest

pytest.importorskip("matplotlib")

from mlproject.plots import importance_figure, permutation_importances, roc_figure  # noqa: E402
from mlproject.training import fit_and_evaluate  # noqa: E402


@pytest.fixture
def result(cfg, sample_path):
    return fit_and_evaluate(cfg, sample_path)


def test_roc_figure_shows_the_auc(result):
    proba = result.model.predict_proba(result.X_test)[:, 1]
    fig = roc_figure(result.y_test, proba, "random_forest")
    title = fig.axes[0].get_title(loc="left")
    assert f"AUC {result.metrics['roc_auc']:.3f}" in title


def test_permutation_importance_covers_every_raw_column(result):
    table = permutation_importances(result.model, result.X_test, result.y_test, seed=42)
    assert set(table["feature"]) == set(result.X_test.columns)
    assert table["mean"].is_monotonic_decreasing
    fig = importance_figure(table, "random_forest")
    assert len(fig.axes[0].patches) == len(table)
