# Session 2 report: reproducibility and experiment tracking

Branch: `feat/session2-tracking`. Data for Parts 1–6: `data/raw/credit.csv` v1 (tag `data-v1`), 10,000 rows, default rate 24.9 %, DVC md5 `d9db8a3c621811dc0c13b8cedf50076c`. The branch now tracks v2 (tag `data-v2`, 20,000 rows), see "Going further".

## Checkpoints

| Part | Checkpoint | Result |
|---|---|---|
| Setup | tests pass, smoke training prints metrics | 18 tests pass (13 from the kit + 5 for `tracking.py`); smoke ROC-AUC 0.7765 |
| 1 | MLflow page opens, `credit.csv` has 10,000 rows | done (MLflow on http://localhost:5000, see "Environment" below) |
| 2 | CSV restored from the DVC remote, `git status` clean, no machine path in Git | done: CSV and `.dvc/cache` deleted, `dvc pull` restored the same md5; the remote path is only in `.dvc/config.local` |
| 3 | `model.max_depth=12` override visible in `.hydra/config.yaml`, `outputs/` not listed by Git | done |
| 4 | six runs with `git_sha` and `data_hash` tags | done (table below) |
| 5 | `scripts/load_champion.py` prints 5 predictions | done: `Predictions: [0 0 0 0 0]` |
| 6 | same metrics on a fresh clone | done: identical to the last decimal (below) |

## Runs in the `credit-default` experiment (sorted by ROC-AUC)

All runs: seed 42, `test_size=0.2`, same stratified split, same `data_hash`.

| max_depth | n_estimators | ROC-AUC | PR-AUC | Accuracy | Origin |
|---|---|---|---|---|---|
| **8** | **300** | **0.7741** | 0.5380 | 0.7850 | multirun, then registered as version 1 |
| 8 | 100 | 0.7738 | **0.5418** | 0.7850 | multirun |
| 8 | 200 | 0.7737 | 0.5375 | **0.7860** | default config |
| 4 | 100 | 0.7687 | 0.5377 | 0.7700 | multirun |
| 4 | 300 | 0.7687 | 0.5371 | 0.7710 | multirun |
| 12 | 300 | 0.7673 | 0.5212 | 0.7820 | multirun |
| 12 | 100 | 0.7650 | 0.5173 | 0.7805 | multirun |

**Best run:** `max_depth=8, n_estimators=300`, chosen on ROC-AUC (the metric that does not depend on a threshold; accuracy is misleading with 25 % positives: always predicting "no default" gives 75 %). Depth 8 is clearly better than 4 (underfits) and 12 (overfits: higher accuracy but lower ROC-AUC and PR-AUC). The three depth-8 runs are within 0.0004 ROC-AUC of each other, which is within noise for a 2,000-row test set, so the number of trees matters much less than the depth here.

**Registry:** `credit-default` version 1 (run with `git_sha` `0a590ad`), alias `champion`.

## Replay on a fresh clone (Part 6)

`git clone` → `git switch feat/session2-tracking` → `dvc remote add -d --local storage ~/dvc-storage` → `dvc pull` → `git checkout 0a590ad` → `python -m mlproject.train model.max_depth=8 model.n_estimators=300`.

| | Original (champion) | Replay |
|---|---|---|
| ROC-AUC | 0.774050432644102 | 0.774050432644102 |
| PR-AUC | 0.538031313668161 | 0.538031313668161 |
| Accuracy | 0.785 | 0.785 |
| `git_sha` | 0a590ad | 0a590ad |
| `data_hash` | d9db8a3c… | d9db8a3c… |

The only parameter that differs is `mlflow.register` (true for the original), which does not change the model. Code, data, parameters and randomness (seed) are pinned; the environment was the same Python 3.12 virtual environment (both clones on the same laptop), with the clone's own `src/` put first on `PYTHONPATH`.

## Going further (tutorial 7.4)

All runs below are in the `credit-default` experiment, made from clean commits (`git_sha` tag), seed 42, `test_size=0.2`. The test suite now has 25 tests (7 new: the model config group and the figures).

### A second model as a Hydra config group

The model is now a config group, `configs/model/random_forest.yaml` (default, so every Session 2 command and the champion are unchanged) and `configs/model/logistic_regression.yaml`. `build_classifier()` in `features.py` picks the estimator from `model.name`; preprocessing is shared.

```bash
python -m mlproject.train -m model=logistic_regression model.C=0.01,0.1,1,10
python -m mlproject.train model.n_estimators=300          # the champion configuration, same commit
```

Data v1 (10,000 rows, test split of 2,000), commit `99e88ec`:

| Model | Hyperparameters | ROC-AUC | PR-AUC | Accuracy |
|---|---|---|---|---|
| Logistic regression | C = 1 (and C = 10: identical) | **0.7805** | **0.5589** | **0.7905** |
| Logistic regression | C = 0.1 | 0.7804 | 0.5587 | 0.7885 |
| Logistic regression | C = 0.01 | 0.7804 | 0.5588 | 0.7890 |
| Random forest | max_depth 8, 300 trees | 0.7741 | 0.5380 | 0.7850 |

The random forest reproduces the champion to the last decimal (0.774050432644102), so the refactoring did not change it. The logistic regression is better on all three metrics, by 0.006 ROC-AUC, and insensitive to C over three orders of magnitude: with 8,000 training rows and 11 features after encoding, regularisation has almost nothing to correct. This is expected here: `make_dataset.py` draws the default from a logistic function of the features, so a linear model on the same features has exactly the right shape, and the trees can only approximate it. The gap is small (one standard error of a ROC-AUC on 2,000 rows is about 0.013, Hanley and McNeil), but it has the same sign and size on data v2 below. The `champion` alias was left on the random forest (version 1): promoting a model changes what `load_champion.py` serves, a decision for the serving session.

### A second data version

Data v2 is the same generator with twice the observations (`make_dataset.py --rows 20000`), tracked with `dvc add` and pushed. Both versions are tagged: `data-v1` (commit `0876b33`, md5 `d9db8a3c`, 10,000 rows) and `data-v2` (commit `5fc5c0e`, md5 `093add1f`, 20,000 rows). Moving between them only takes the pointer file and `dvc checkout`:

```text
$ git checkout data-v1 -- data/raw/credit.csv.dvc && dvc checkout data/raw/credit.csv.dvc
M       data\raw\credit.csv
$ md5sum data/raw/credit.csv          -> d9db8a3c621811dc0c13b8cedf50076c   (10000 rows)
$ git checkout data-v2 -- data/raw/credit.csv.dvc && dvc checkout data/raw/credit.csv.dvc
M       data\raw\credit.csv
$ md5sum data/raw/credit.csv          -> 093add1f4605a72b3067877d5003c719   (20000 rows)
$ git status --short && dvc status
Data and pipelines are up to date.
```

Data v2 (test split of 4,000), commit `5fc5c0e`:

| Model | ROC-AUC v1 → v2 | PR-AUC v1 → v2 | Accuracy v1 → v2 |
|---|---|---|---|
| Logistic regression, C = 1 | 0.7805 → 0.7741 | 0.5589 → 0.5613 | 0.7905 → 0.7900 |
| Random forest, depth 8, 300 trees | 0.7741 → 0.7682 | 0.5380 → 0.5523 | 0.7850 → 0.7907 |

The lower ROC-AUC on v2 does not mean that more data hurt: the two test sets are different random draws (2,000 and 4,000 rows), so this is not a paired comparison, and the v1 numbers carry about ±0.03 of sampling noise at 95 %. What holds on both versions is the ranking: the logistic regression leads by 0.006. In MLflow the two versions are told apart by the `data_hash` tag (filter `tags.data_hash = '093add1f4605a72b3067877d5003c719'`).

### Plots logged as artifacts

Every run now stores, under `plots/` in its artifacts, the ROC curve of the test split (`roc_curve.png`), the permutation importance of each raw input column (`permutation_importance.png`) and the same numbers as a table (`permutation_importance.json`). Permutation importance shuffles one column of the test split and measures the drop in ROC-AUC, so it works for both models and compares them on the same scale. On data v1:

| Column | Random forest | Logistic regression |
|---|---|---|
| loan_amount | 0.156 | 0.162 |
| credit_score | 0.104 | 0.117 |
| income | 0.059 | 0.072 |
| employment_years | 0.008 | 0.009 |
| late_payments | 0.007 | 0.013 |
| age | 0.005 | 0.004 |
| region | 0.003 | 0.002 |

Both models rely on the loan-to-income ratio (through `loan_amount` and `income`) and the credit score, the three strongest terms of the generator. `age` has no direct effect in the generator (only through `employment_years`) and comes out near zero, which is a useful sanity check of the method.

## Environment and deviations from the tutorial

- **Windows 11, no Docker, no `make`.** The MLflow server was started directly from the virtual environment instead of `make up`, with the same storage layout as `docker-compose.yml` (outside the repository):

  ```powershell
  mlflow server --host 127.0.0.1 --port 5000 --workers 1 `
    --backend-store-uri sqlite:///C:/Users/<you>/mlflow-server/mlflow.db `
    --artifacts-destination C:/Users/<you>/mlflow-server/artifacts --serve-artifacts
  ```

  `make test` → `python -m pytest`, `make data` → `python scripts/make_dataset.py --rows 10000 --out data/raw/credit.csv`.
- **One server worker.** With the default 4 workers on one SQLite file, some requests waited more than 120 s (client read timeouts during the 7.4 runs); with `--workers 1` none did.
- **Windows console encoding.** MLflow prints emoji at the end of a run, which crashes on the default cp1252 console. Set `$env:PYTHONUTF8 = "1"` before training.
- **DVC ignored the pointer** with the kit's `data/raw/*` rule (see `design_decisions.md`); fixed in `.gitignore`. Because the CSV was already ignored, `dvc add` did not create `data/raw/.gitignore`, so only the `.dvc` file was committed.
- **MLflow 3.18:** `log_model(name="model")` instead of `artifact_path`; skops serialization needs `skops_trusted_types`; loading a model needs `MLFLOW_ALLOW_MODEL_CODE_EXECUTION=true`.
- **Branch name:** the tutorial uses both `feat/session-tracking` and `feat/session2-tracking`; this work uses `feat/session2-tracking`.
- **GitHub:** pushed to `github.com/Mnitru/MLops-Session-2`, branch `feat/session2-tracking`.
