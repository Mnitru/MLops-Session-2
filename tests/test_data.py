import pandas as pd
import pytest

from mlproject.data import REQUIRED_COLUMNS, load_data, validate


def test_sample_has_expected_columns(sample_df):
    assert set(REQUIRED_COLUMNS) <= set(sample_df.columns)


def test_income_is_positive_and_target_binary(sample_df):
    assert (sample_df["income"] > 0).all()
    assert set(sample_df["default"].unique()) <= {0, 1}


def test_missing_values_are_limited(sample_df):
    assert sample_df["employment_years"].isna().mean() < 0.10


def test_validate_rejects_missing_column(sample_df):
    with pytest.raises(ValueError, match="Missing columns"):
        validate(sample_df.drop(columns=["income"]))


def test_validate_rejects_non_positive_income(sample_df):
    bad = sample_df.copy()
    bad.loc[0, "income"] = 0
    with pytest.raises(ValueError, match="income"):
        validate(bad)


def test_load_data_splits_features_and_target(sample_path):
    X, y = load_data(sample_path)
    assert "default" not in X.columns
    assert len(X) == len(y)
    assert isinstance(y, pd.Series)
