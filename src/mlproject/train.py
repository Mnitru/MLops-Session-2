"""Training entry point, configured by Hydra (configs/default.yaml) and tracked with MLflow.

    python -m mlproject.train
    python -m mlproject.train model.max_depth=12
    python -m mlproject.train -m model.max_depth=4,8,12 model.n_estimators=100,300
    python -m mlproject.train model.max_depth=8 model.n_estimators=300 mlflow.register=true
    python -m mlproject.train model=logistic_regression model.C=0.1   # the second model
    python -m mlproject.train -m model=random_forest,logistic_regression
    python -m mlproject.train data.raw_path=data/sample/credit_sample.csv   # quick smoke run

Every run logs its parameters, metrics, model, two figures (ROC curve, permutation importance)
and two tags (git_sha, data_hash) to the MLflow server given by mlflow.tracking_uri.
"""

import hydra
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from omegaconf import DictConfig, OmegaConf

from mlproject.plots import importance_figure, permutation_importances, roc_figure
from mlproject.tracking import data_hash, flatten, git_sha
from mlproject.training import fit_and_evaluate

# MLflow 3 saves scikit-learn models with skops, which refuses any type that is not on an
# allow-list. These are the only extra types our pipeline needs: our own feature function,
# numpy dtypes and the tree structure of the random forest. All are created by this project.
SKOPS_TRUSTED_TYPES = ["mlproject.features.add_features", "numpy.dtype", "sklearn.tree._tree.Tree"]


@hydra.main(version_base=None, config_path="../../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    config = OmegaConf.to_container(cfg, resolve=True)

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)

    with mlflow.start_run():
        mlflow.log_params(flatten(config))
        mlflow.set_tags({"git_sha": git_sha(), "data_hash": data_hash(cfg.data.raw_path)})

        result = fit_and_evaluate(config)
        mlflow.log_metrics(result.metrics)

        # Figures of the test split, stored with the run (Artifacts > plots/)
        proba = result.model.predict_proba(result.X_test)[:, 1]
        mlflow.log_figure(roc_figure(result.y_test, proba, cfg.model.name), "plots/roc_curve.png")
        importances = permutation_importances(result.model, result.X_test, result.y_test, cfg.seed)
        mlflow.log_figure(
            importance_figure(importances, cfg.model.name), "plots/permutation_importance.png"
        )
        mlflow.log_table(importances, "plots/permutation_importance.json")

        # MLflow 3 renamed `artifact_path` to `name`.
        mlflow.sklearn.log_model(
            result.model,
            name="model",
            signature=infer_signature(result.X_train, result.model.predict(result.X_train)),
            input_example=result.X_train.head(3),
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
            registered_model_name=(
                cfg.mlflow.registered_model_name if cfg.mlflow.register else None
            ),
        )

    print({k: round(v, 4) for k, v in result.metrics.items()})


if __name__ == "__main__":
    main()
