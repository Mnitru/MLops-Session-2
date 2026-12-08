# Notebook audit

Problems found in `notebooks/starter_notebook.ipynb`.

| # | Problem | Where (cell) | Category | Proposed fix |
|---|---|---|---|---|
| 1 | Data path hard-coded in the notebook | `DATA_PATH` cell | Reproducibility | Read the path from `configs/default.yaml` |
| 2 | Missing values filled with the mean of the **whole** dataset (test data influences training) | fillna cell | Correctness | Impute inside the pipeline, fitted on the training split only |
| 3 | Scaler fitted on all rows before the split (**data leakage**) | scaling cell | Correctness | Put the scaler in a pipeline fitted on the training split |
| 4 | No random seed in the split or in the model | split and model cells | Reproducibility | Seed from the configuration, stratified split |
| 5 | Region one-hot encoding copy-pasted four times, not reusable at prediction time | encoding cell | Structure | `OneHotEncoder(handle_unknown="ignore")` in the pipeline |
| 6 | State shared through global variables, cells must run in a given order | whole notebook | Structure | Small functions in a package |
| 7 | Only accuracy is reported (a majority-class model already scores about 75 %) | model cell | Correctness | Report ROC-AUC and PR-AUC, compare with a baseline |
| 8 | Model saved to a hard-coded `/tmp` path with pickle, no preprocessing included | last code cell | Reproducibility | Save the whole pipeline with joblib to `models/` |
| 9 | No tests | whole notebook | Testability | pytest on data, features, training |
