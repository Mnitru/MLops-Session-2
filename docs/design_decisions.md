# Design decisions

## Session 1: project structure and tests

- **Context:** the starter notebook mixes loading, preprocessing, training and saving, and leaks test data into training.
- **Options considered:** keep a notebook with better comments; or a package with a pipeline.
- **Decision:** `src` layout package. All preprocessing (feature engineering, imputation, scaling, encoding) lives in one scikit-learn pipeline, so it is fitted on training data only and reused at prediction time. Training logic is in `training.py`, free of framework code, so it is easy to test.
- **Consequences:** tests run in a few seconds on `data/sample`; the same pipeline can be served later without re-implementing preprocessing.

## Session 2: reproducibility and tracking

_To be completed._

## Session 3: pipeline and quality gates

_To be completed._

## Session 4: deployment

_To be completed._

## Session 5: monitoring and retraining

_To be completed._
