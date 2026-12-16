"""The `model` config group: both models compose, build and train."""

from pathlib import Path

import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from mlproject.features import build_classifier
from mlproject.training import fit_and_evaluate

try:
    from hydra import compose, initialize_config_dir
except ImportError:  # CI installs only .[dev]; Hydra comes with .[tracking]
    compose = None

needs_hydra = pytest.mark.skipif(
    compose is None, reason="needs hydra-core: pip install -e .[tracking]"
)

CONFIGS = str(Path(__file__).resolve().parents[1] / "configs")


def compose_config(*overrides: str):
    with initialize_config_dir(config_dir=CONFIGS, version_base=None):
        return compose(config_name="default", overrides=list(overrides))


@needs_hydra
def test_random_forest_is_the_default():
    cfg = compose_config()
    assert cfg.model.name == "random_forest"
    assert isinstance(build_classifier(cfg.model, 42), RandomForestClassifier)


@needs_hydra
def test_old_overrides_still_work():
    cfg = compose_config("model.max_depth=12")
    assert cfg.model.max_depth == 12


@needs_hydra
def test_logistic_regression_from_the_command_line():
    cfg = compose_config("model=logistic_regression", "model.C=0.1")
    clf = build_classifier(cfg.model, 42)
    assert isinstance(clf, LogisticRegression)
    assert clf.C == 0.1


def test_logistic_regression_trains(cfg, sample_path):
    cfg["model"] = {"name": "logistic_regression", "C": 1.0, "max_iter": 1000}
    result = fit_and_evaluate(cfg, sample_path)
    assert result.metrics["roc_auc"] > 0.60


def test_unknown_model_is_refused():
    with pytest.raises(ValueError, match="unknown model"):
        build_classifier({"name": "xgboost"}, 42)
