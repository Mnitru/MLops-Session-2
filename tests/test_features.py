import pandas as pd

from mlproject.features import add_features


def test_loan_to_income_is_computed():
    df = pd.DataFrame({"loan_amount": [1000.0, 500.0], "income": [2000.0, 500.0]})
    out = add_features(df)
    assert out["loan_to_income"].tolist() == [0.5, 1.0]


def test_add_features_does_not_modify_input():
    df = pd.DataFrame({"loan_amount": [1000.0], "income": [2000.0]})
    add_features(df)
    assert "loan_to_income" not in df.columns
