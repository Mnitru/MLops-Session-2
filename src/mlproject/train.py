"""Command-line training entry point (Session 1).

    python -m mlproject.train            # full dataset (data/raw/credit.csv)
    python -m mlproject.train --smoke    # tiny sample, a few seconds
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import yaml

from mlproject.training import fit_and_evaluate


def load_config(path: str = "configs/default.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--smoke", action="store_true", help="train on data/sample only")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_path = cfg["data"]["sample_path"] if args.smoke else cfg["data"]["raw_path"]
    result = fit_and_evaluate(cfg, data_path)

    Path("models").mkdir(exist_ok=True)
    joblib.dump(result.model, "models/model.joblib")
    print({k: round(v, 4) for k, v in result.metrics.items()})


if __name__ == "__main__":
    main()
