"""Training entry point, configured by Hydra (configs/default.yaml).

    python -m mlproject.train
    python -m mlproject.train model.max_depth=12
    python -m mlproject.train data.raw_path=data/sample/credit_sample.csv   # quick smoke run
"""

import hydra
from omegaconf import DictConfig, OmegaConf

from mlproject.training import fit_and_evaluate


@hydra.main(version_base=None, config_path="../../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    config = OmegaConf.to_container(cfg, resolve=True)
    result = fit_and_evaluate(config)
    print({k: round(v, 4) for k, v in result.metrics.items()})


if __name__ == "__main__":
    main()
