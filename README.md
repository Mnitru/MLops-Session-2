# MLOps course: project template

Template repository for the MLOps course (Master 2). Each pair of students gets
their own copy through GitHub Classroom and builds a complete ML system on top of it,
one block per session.

## Quick start

```bash
git clone <your-classroom-repo-url>
cd <repo>
# Option A (recommended): open the folder in VS Code and "Reopen in Container"
# Option B: local virtual environment
python -m venv .venv && source .venv/bin/activate      # Windows: use WSL2
make install
make check-env        # verifies Python, Git, Docker, RAM and disk space
make test             # should pass on the untouched template
make data             # generates data/raw/credit.csv (not committed)
```

The day before each session, run `make pull` so that Docker images are already on your laptop.

## Repository map

| Path | Purpose | Session |
|---|---|---|
| `notebooks/starter_notebook.ipynb` | The notebook you start from (works, but is not production-ready) | 1 |
| `src/mlproject/` | Your Python package (empty at the start) | 1 |
| `tests/` | Your tests (`pytest`) | 1 |
| `configs/default.yaml` | Parameters and paths, kept out of the code | 1, 2 |
| `data/sample/` | Tiny dataset, committed, used by tests and CI | 1, 3 |
| `data/raw/` | Full dataset, **not** committed (versioned with DVC) | 2 |
| `docs/audit.md` | Problems found in the starter notebook | 1 |
| `docs/design_decisions.md` | Justification of your engineering choices (graded) | all |
| `.pre-commit-config.yaml` | Local quality checks (you complete it) | 1 |
| `docker-compose.yml` | MLflow, API, monitoring (started by profile) | 2, 4, 5 |
| `docker/` | Dockerfiles and tool configuration | 2, 4, 5 |
| `.github/workflows/ci.yml` | Continuous integration (you complete it) | 3 |
| `scripts/` | Environment check and dataset generator | 0, 1 |

## What you add in each session

| Session | You add |
|---|---|
| 0 | A working environment (`make check-env` passes) |
| 1 | Package in `src/mlproject/`, tests, ruff and pre-commit, first pull request |
| 2 | DVC (local remote storage), MLflow tracking, Hydra configuration, model registry |
| 3 | Orchestrated pipeline, Pandera data tests, CI workflow with quality gates |
| 4 | FastAPI service, Docker image, Compose deployment, load test |
| 5 | Evidently reports, Prometheus and Grafana, drift simulation, retraining trigger |
| 6 | Final polish, documentation, demo |

## Docker Compose profiles

Services are grouped by profile so that you only start what the current session needs.

| Profile | Services | Command |
|---|---|---|
| `tracking` | MLflow (runs, models and artifacts stored in a Docker volume) | `make up` |
| `serving` | Your prediction API | `docker compose --profile serving up -d --build` |
| `monitoring` | Prometheus, Grafana | `docker compose --profile monitoring up -d` |

| Service | URL | Default credentials |
|---|---|---|
| MLflow | http://localhost:5000 | none |
| API | http://localhost:8000 | none |
| Prometheus | http://localhost:9090 | none |
| Grafana | http://localhost:3000 | `admin` / `admin` |

The Grafana credentials are for local use only. Never reuse them anywhere else.

## Where does the data live? (DVC remote)

DVC needs a *remote*: a place where the data itself is stored while Git keeps only the small `.dvc` pointer.
In this course the remote is **a folder on your own machine**, outside the repository:

```bash
mkdir -p ~/dvc-storage
dvc remote add -d --local storage ~/dvc-storage
```

`--local` writes the setting to `.dvc/config.local`, which Git ignores: the path is specific to your machine,
so it must not be committed (the same rule applies to cloud credentials). Anyone who clones the repository
runs the same two commands before `dvc pull`. Switching to a cloud bucket later only changes the remote URL
(for example `s3://my-bucket`) and adds credentials in the same ignored file.

## Session 2: train, track and register

With the MLflow server running and the data restored (`dvc pull`). The server is `make up`, or,
without Docker (Windows PowerShell; one worker, because the store is a single SQLite file):

```powershell
mlflow server --host 127.0.0.1 --port 5000 --workers 1 `
  --backend-store-uri sqlite:///$HOME/mlflow-server/mlflow.db `
  --artifacts-destination $HOME/mlflow-server/artifacts --serve-artifacts
```

Then:

```bash
python -m mlproject.train                                    # one run, configs/default.yaml
python -m mlproject.train model.max_depth=12                 # override any value
python -m mlproject.train -m model.max_depth=4,8,12 model.n_estimators=100,300   # 6 runs
python -m mlproject.train model.max_depth=8 model.n_estimators=300 mlflow.register=true
python scripts/load_champion.py                              # loads models:/credit-default@champion
python -m mlproject.train model=logistic_regression model.C=0.1   # second model (config group)
git checkout data-v1 -- data/raw/credit.csv.dvc && dvc checkout   # data v1 (data-v2: back to v2)
```

Each run also logs a ROC curve and a permutation-importance plot under `plots/` in its artifacts.

On Windows, set `$env:PYTHONUTF8 = "1"` first (MLflow prints emoji). Choices and results are
in `docs/design_decisions.md`.

## Git workflow

1. Create a short-lived branch for each task: `git switch -c feat/short-description`.
2. Commit small and often, with clear messages (`feat:`, `fix:`, `test:`, `docs:`).
3. Push and open a pull request using the template. Your partner reviews it.
4. Merge only when checks pass. `main` must always work. Never push directly to `main`.

## Troubleshooting

| Problem | What to try |
|---|---|
| `make` not found on Windows | Work inside WSL2 or the Dev Container |
| Docker not running | Start Docker Desktop (or Colima, Rancher Desktop, Podman) |
| Port already in use | Stop the other service or change the port mapping in `docker-compose.yml` |
| Out of memory | Close other apps; use only the `tracking` profile |
| Apple Silicon image problems | Make sure images are `arm64` compatible; ask the instructor |

Run `make help` to list all commands.
