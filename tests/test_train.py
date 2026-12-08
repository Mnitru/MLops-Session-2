import numpy as np

from mlproject.evaluate import majority_baseline
from mlproject.predict import predict_proba
from mlproject.training import fit_and_evaluate


def test_training_is_reproducible(cfg, sample_path, sample_df):
    r1 = fit_and_evaluate(cfg, sample_path)
    r2 = fit_and_evaluate(cfg, sample_path)
    features = sample_df.drop(columns=["default"]).head(20)
    np.testing.assert_allclose(r1.model.predict_proba(features), r2.model.predict_proba(features))
    assert r1.metrics == r2.metrics


def test_model_beats_a_naive_ranking(cfg, sample_path):
    """A random ranking has ROC-AUC 0.5; the model must do clearly better."""
    result = fit_and_evaluate(cfg, sample_path)
    assert result.metrics["roc_auc"] > 0.60


def test_predictions_are_probabilities(cfg, sample_path, sample_df):
    result = fit_and_evaluate(cfg, sample_path)
    proba = predict_proba(result.model, sample_df.drop(columns=["default"]).head(10))
    assert proba.shape == (10,)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_majority_baseline(sample_df):
    assert 0.5 <= majority_baseline(sample_df["default"]) <= 1.0
