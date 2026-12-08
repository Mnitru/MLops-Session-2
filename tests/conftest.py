from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def sample_path() -> str:
    return str(ROOT / "data" / "sample" / "credit_sample.csv")


@pytest.fixture(scope="session")
def sample_df(sample_path) -> pd.DataFrame:
    return pd.read_csv(sample_path)


@pytest.fixture
def cfg() -> dict:
    return {
        "seed": 42,
        "data": {"target": "default", "test_size": 0.2, "raw_path": None},
        "model": {"n_estimators": 20, "max_depth": 4},
    }
