# Session 2 report: reproducibility and experiment tracking

Branch: `feat/session2-tracking`. Data: `data/raw/credit.csv`, 10,000 rows, default rate 24.9 %, DVC md5 `d9db8a3c621811dc0c13b8cedf50076c`.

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

## Environment and deviations from the tutorial

- **Windows 11, no Docker, no `make`.** The MLflow server was started directly from the virtual environment instead of `make up`, with the same storage layout as `docker-compose.yml` (outside the repository):

  ```powershell
  mlflow server --host 127.0.0.1 --port 5000 `
    --backend-store-uri sqlite:///C:/Users/<you>/mlflow-server/mlflow.db `
    --artifacts-destination C:/Users/<you>/mlflow-server/artifacts --serve-artifacts
  ```

  `make test` → `python -m pytest`, `make data` → `python scripts/make_dataset.py --rows 10000 --out data/raw/credit.csv`.
- **Windows console encoding.** MLflow prints emoji at the end of a run, which crashes on the default cp1252 console. Set `$env:PYTHONUTF8 = "1"` before training.
- **DVC ignored the pointer** with the kit's `data/raw/*` rule (see `design_decisions.md`); fixed in `.gitignore`. Because the CSV was already ignored, `dvc add` did not create `data/raw/.gitignore`, so only the `.dvc` file was committed.
- **MLflow 3.18:** `log_model(name="model")` instead of `artifact_path`; skops serialization needs `skops_trusted_types`; loading a model needs `MLFLOW_ALLOW_MODEL_CODE_EXECUTION=true`.
- **Branch name:** the tutorial uses both `feat/session-tracking` and `feat/session2-tracking`; this work uses `feat/session2-tracking`.
- **GitHub:** the repository is local only; it has not been pushed yet.
