"""Generate a synthetic credit default dataset.

Usage:
    python scripts/make_dataset.py --rows 10000 --out data/raw/credit.csv
    python scripts/make_dataset.py --rows 1000 --seed 123 --out data/sample/credit_sample.csv
    python scripts/make_dataset.py --rows 5000 --income-shift -0.4 --out data/raw/credit_drifted.csv

--income-shift moves the log-income distribution, which is used in Session 5 to simulate drift.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_dataset(rows: int, seed: int, income_shift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(21, 70, rows)
    income = rng.lognormal(10.5 + income_shift, 0.45, rows).round(0)
    employment_years = np.clip(age - 21 - rng.integers(0, 15, rows), 0, None).astype(float)
    loan_amount = (income * rng.uniform(0.1, 1.2, rows)).round(0)
    credit_score = np.clip(rng.normal(650, 70, rows), 300, 850).round()
    late_payments = rng.poisson(0.6, rows)
    region = rng.choice(["north", "south", "east", "west"], rows, p=[0.3, 0.25, 0.25, 0.2])

    logit = (
        -2.6
        + 2.2 * (loan_amount / income)
        - 0.012 * (credit_score - 650)
        + 0.35 * late_payments
        - 0.03 * employment_years
        + np.where(region == "south", 0.2, 0.0)
    )
    prob = 1 / (1 + np.exp(-logit))
    default = rng.binomial(1, prob)

    df = pd.DataFrame(
        {
            "age": age,
            "income": income,
            "employment_years": employment_years,
            "loan_amount": loan_amount,
            "credit_score": credit_score,
            "late_payments": late_payments,
            "region": region,
            "default": default,
        }
    )
    # A few missing values, on purpose (useful for data tests)
    missing = rng.random(rows) < 0.03
    df.loc[missing, "employment_years"] = np.nan
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--rows", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--income-shift", type=float, default=0.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    df = make_dataset(args.rows, args.seed, args.income_shift)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out} (default rate: {df['default'].mean():.1%})")


if __name__ == "__main__":
    main()
