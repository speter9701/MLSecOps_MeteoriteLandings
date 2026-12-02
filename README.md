# MLSecOps_MeteoriteLandings

Regression model predicting the mass of a meteorite from the NASA
[Meteorite Landings](https://www.kaggle.com/datasets/nasa/meteorite-landings) dataset,
wrapped in an MLOps toolchain (DVC, MLflow, REST API, Docker, Evidently, Streamlit, Airflow).

## Local development

Requirements: Python 3.13, Git.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -e .
pre-commit install --hook-type pre-commit --hook-type commit-msg --hook-type pre-push
```

### Quality checks

| Check | Command | Rule |
|-------|---------|------|
| PEP8 | `flake8 src tests dags dashboards` | max line length 120 |
| Types | `pyright` | strict mode, `src/` only, 0 errors |
| Tests + coverage | `pytest` | coverage >= 95% over `src/` and `tests/` |
| All hooks | `pre-commit run --all-files` | runs on every commit / push |

## Team conventions

- **Commits:** [Conventional Commits](https://www.conventionalcommits.org/)
  (`feat:`, `fix:`, `test:`, `docs:`, `chore:`, `build:`, `ci:`, `refactor:`, `style:`),
  enforced by the `commit-msg` hook.
- **Branches:** `feature/<topic>`, `fix/<topic>`, `docs/<topic>`; `main` only changes through
  reviewed pull requests merged with a merge commit (history of feature branches is kept).
- **Code layout:** all business logic lives in `src/meteorite/`; Streamlit and Airflow code is a thin layer.
- **Dependencies:** exact `==` versions in `requirements.txt` (runtime) and `requirements-dev.txt` (tooling).

## Interface contract (ML core -> REST API / monitoring)

The REST API (`src/meteorite/api/`) and the monitoring layer only use these public objects:

| Module | Object | Used by |
|--------|--------|---------|
| `meteorite.schemas` | `MeteoriteFeatures` (pydantic input model), `FEATURE_COLUMNS`, `TARGET_COLUMN` | API request validation, Evidently column mapping |
| `meteorite.config` | `Settings.from_env()` | everything that needs paths / MLflow URI |
| `meteorite.training` | `train_and_register(settings=None, candidates=None) -> TrainResult` | `/train` endpoint, Airflow DAG |
| `meteorite.inference` | `load_champion(tracking_uri=None)`, `predict(model, records) -> list[float]` | `/predict` endpoint |

Environment variables: `DATA_PATH`, `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_NAME`, `MIN_IMPROVEMENT`.

## Data versioning (DVC)

- Raw data: `data/raw/Meteorite_Landings.csv` - the NASA Meteorite Landings export (45,716 rows,
  the same file that is mirrored on Kaggle), tracked by DVC (`.dvc` pointer file in git, content in the remote).
- Sample: `data/processed/meteorites_sample.csv` - 5,000 rows drawn by the DVC `sample` stage
  (`dvc.yaml`), size and seed live in `params.yaml`.
- Remote: DagsHub (`https://dagshub.com/speter9701/MLSecOps_MeteoriteLandings.dvc`).

```powershell
# one-time: credentials stay local (.dvc/config.local is git-ignored)
dvc remote modify origin --local user <dagshub-username>
dvc remote modify origin --local password <dagshub-token>

dvc pull      # download the data
dvc repro     # re-run the sample stage after changing params.yaml or src/meteorite/data.py
dvc push      # upload new data versions
```

## Preprocessing

Implemented in `src/meteorite/preprocessing.py` (`clean_data`, `add_geo_features`, `build_preprocessor`).

| Problem in the raw data | Handling |
|-------------------------|----------|
| Target column called `mass (g)` | renamed to `mass` |
| Missing (131) or zero mass (19) | row dropped - the target must be known and positive |
| Year as number or date string, impossible values (e.g. 2101) | parsed to a number, outside 800-2016 set to missing, later median-imputed |
| `(0, 0)` coordinates (6,214 rows) mean "unknown location" | set to missing, later median-imputed |
| Longitude outside +-180 (e.g. 354) | set to missing |
| `name`, `id`, `GeoLocation` | dropped (identifiers / redundant with `reclat`, `reclong`) |
| 466 meteorite classes, many rare | one-hot encoding, classes seen fewer than 10 times grouped as "infrequent" |
| Hypothesis: Antarctica matters | engineered features `is_antarctica` (latitude < -60) and `abs_lat` |

The sklearn preprocessor (feature engineering, imputation, scaling, encoding) is part of the model pipeline,
so training and the `/predict` endpoint always apply exactly the same transformation.

## Model

- Task: regression of `mass` (grams) from `recclass`, `nametype`, `fall`, `year`, `reclat`, `reclong`.
- The target spans 0.01 g - 60 t, so every model is a `TransformedTargetRegressor`: it is trained on
  `log1p(mass)` and predicts grams through `expm1`.
- Candidates (`src/meteorite/model.py`): `Ridge`, `RandomForestRegressor`, `HistGradientBoostingRegressor`,
  each behind the same preprocessing pipeline.
- Metrics (`src/meteorite/evaluation.py`): `rmse_log` (model selection and promotion metric), `mae_log`,
  `r2_log`, `median_ae_g`. Model quality itself is not a goal of the project; keeping it from degrading
  automatically is (see *Automatic promotion*).

## Experiment tracking (MLflow)

`meteorite.training.train_and_register()` (`src/meteorite/training.py`) creates one parent run per training:

- **nested runs** `cv-<model>`: one per candidate, with its hyperparameters and the K-fold `cv_rmse_log`;
- **parent run** `train`: dataset input (`mlflow.log_input`), split / CV parameters, holdout metrics,
  `best_model` tag and the fitted pipeline as an MLflow model with signature and input example.

The model is serialized with **skops** instead of pickle, so loading a model cannot execute arbitrary code.
Only the types listed in `SKOPS_TRUSTED_TYPES` are allowed; a test checks that every candidate model
serializes with allow-listed types only.

```powershell
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
mlflow run . -e train --env-manager local --experiment-name meteorite-mass   # or: python -m meteorite.training
mlflow ui --backend-store-uri sqlite:///mlflow.db                             # http://127.0.0.1:5000
```

## Automatic promotion (champion / challenger)

Model quality is protected automatically by the MLflow Model Registry (`src/meteorite/registry.py`):

```mermaid
flowchart LR
    A[train_and_register] --> B[register new version<br/>= challenger]
    B --> C{champion exists?}
    C -- no --> E[set alias @champion]
    C -- yes --> D[score champion on the<br/>same holdout set]
    D --> F{challenger rmse_log <=<br/>champion rmse_log x 1 - MIN_IMPROVEMENT?}
    F -- yes --> E
    F -- no --> G[keep old champion<br/>tag promoted=False]
```

- Every training registers a new version of `meteorite-mass-regressor`.
- The challenger gets the `@champion` alias only if it is **not worse** than the current champion
  on the same holdout data (`MIN_IMPROVEMENT` env var = required relative gain, default 0).
- The REST API always serves `models:/meteorite-mass-regressor@champion` (`meteorite.inference.load_champion`),
  so a worse model never reaches production; retraining (API `/train` or the Airflow DAG) can only keep
  or improve the served model quality.
- The champion's holdout metrics are logged next to the challenger's as `champion_*` metrics, with
  `promoted` and `model_version` tags, so every decision is traceable in the MLflow UI.

### Screenshots (ML core)

Three real trainings on the 5,000-row sample: version 1 became champion, version 2 (equal score) was
promoted, version 3 was trained with `MIN_IMPROVEMENT=0.5` and therefore **not** promoted.

| View | Screenshot |
|------|-----------|
| Experiment: parent `train` runs (nested `cv-*` runs collapsed) | ![runs](docs/screenshots/mlflow_experiment_runs.png) |
| Parent run: metrics incl. `champion_*`, params, dataset, tags `promoted=False`, registered `v3` | ![run](docs/screenshots/mlflow_run_detail.png) |
| Candidate comparison (nested CV runs, `cv_rmse_log`) | ![compare](docs/screenshots/mlflow_cv_compare.png) |
| Model registry: 3 versions, `@champion` on version 2 | ![registry](docs/screenshots/mlflow_model_registry.png) |
| Logged model artifacts (`model.skops`, signature, input example) | ![artifacts](docs/screenshots/mlflow_model_artifacts.png) |

## REST API

FastAPI application in `src/meteorite/api/` (thin layer: business logic stays in `src/meteorite/`):

| Module | Role |
|--------|------|
| `api/app.py` | creates the app, configures logging, JSON error handler, includes the router |
| `api/routes.py` | the endpoints (`APIRouter`) |
| `api/dependencies.py` | `Depends` providers: model store, settings, trainer, CSV loggers, MLflow tracker (replaced in tests) |
| `api/schemas.py` | pydantic request / response models |

### Run locally

With the full stack (see *Running the system*): `docker compose up` starts the API in the `api` service at
http://localhost:8000/docs after the `trainer` service has registered the first champion. The API container gets
`MLFLOW_TRACKING_URI=http://mlflow:5000`, `DATA_PATH`, `PREDICTION_LOG_PATH` and `TRAINING_LOG_PATH` from
`docker-compose.yml`; its logs are in `docker compose logs api`, its CSV logs in the `prediction-logs` volume.

Without Docker (development, after `dvc pull`):

```powershell
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
python -m meteorite.training                          # first champion, or call POST /train later
python -m uvicorn meteorite.api.app:app --reload     # http://127.0.0.1:8000/docs (Swagger UI)
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://127.0.0.1:5000, in a second terminal
```

| Environment variable | Default | Used for |
|----------------------|---------|----------|
| `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` | registry of the champion, training runs, predict runs |
| `DATA_PATH` | `data/processed/meteorites_sample.csv` | training data of `/train` |
| `MLFLOW_EXPERIMENT_NAME` | `meteorite-mass` | experiment of the training runs |
| `MIN_IMPROVEMENT` | `0.0` | promotion margin, can be overridden per `/train` call |
| `PREDICTION_LOG_PATH` | `logs/predictions.csv` | CSV log of the predictions (Evidently input) |
| `TRAINING_LOG_PATH` | `logs/training.csv` | CSV log of the `/train` calls |
| `LOG_LEVEL` | `INFO` | level of the API log lines |

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | liveness probe: `{"status": "ok", "champion": true, "model_version": "2"}`, `champion: false` until the first training |
| `POST` | `/predict` | predicted mass (grams) for 1-1000 records with the `@champion` model |
| `POST` | `/train` | retrain + register a new version, promote it only if it is not worse than the champion |

### `POST /predict`

The API serves the model version that holds the `@champion` alias. `meteorite.model_store.ModelStore` loads it
lazily on the first request and keeps it in memory; the response tells which registry version answered.
Each record uses the `MeteoriteFeatures` schema of the ML core (only `recclass` is required).

```powershell
$body = @{ records = @(
    @{ recclass = "L6"; nametype = "Valid"; fall = "Found"; year = 1998; reclat = -76.7; reclong = 159.4 },
    @{ recclass = "H5" }
) } | ConvertTo-Json -Depth 3
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body $body
```

```sh
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"records": [{"recclass": "L6", "fall": "Found", "year": 1998, "reclat": -76.7, "reclong": 159.4},
                   {"recclass": "H5"}]}'
```

Example response (the values depend on the current champion):

```json
{"request_id": "0b6f3c1e-8a52-4a1e-9d55-5f1f2e0c7a10", "model_version": "2", "predictions": [37.9, 214.6]}
```

| Status | When |
|--------|------|
| 200 | predictions returned, in the order of `records` |
| 422 | invalid input: no / more than 1000 records, missing `recclass`, unknown field, value out of range |
| 503 | no champion model in the registry yet (`"No champion model yet, call /train first"`) |

Error bodies (same shape for every status code):

```json
{"detail": "No champion model yet, call /train first"}
{"detail": [{"type": "missing", "loc": ["body", "records", 0, "recclass"], "msg": "Field required", "input": {"fall": "Found"}}]}
```

### `POST /train`

Calls `meteorite.training.train_and_register()` with `Settings.from_env()` (`DATA_PATH`, `MLFLOW_TRACKING_URI`,
`MLFLOW_EXPERIMENT_NAME`, `MIN_IMPROVEMENT`), so the API, the CLI and the Airflow DAG train exactly the same way.
If the new version was promoted, the API reloads the `@champion` model, and the next `/predict` already uses it.

- The body is optional: `{"min_improvement": 0.02}` overrides `MIN_IMPROVEMENT` for this run only
  (`0 <= min_improvement < 1`, relative RMSE gain the challenger needs).
- The call is **synchronous** and takes about 45 s on the 5,000-row sample: the client gets the final result
  (no job id to poll). FastAPI runs it in its thread pool, so `/predict` keeps answering in the meantime with the
  previous champion. Use a client timeout of at least 2 minutes.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/train -Method Post -TimeoutSec 300
Invoke-RestMethod http://127.0.0.1:8000/train -Method Post -TimeoutSec 300 -ContentType "application/json" `
    -Body '{"min_improvement": 0.5}'
```

```sh
curl -s -X POST --max-time 300 http://localhost:8000/train
curl -s -X POST --max-time 300 http://localhost:8000/train -H "Content-Type: application/json" \
  -d '{"min_improvement": 0.5}'
```

Example response (`dataclasses.asdict` of `TrainResult`; values depend on the data and the current champion):

```json
{
  "run_id": "5f0c3d...",
  "best_model": "random_forest",
  "model_version": "4",
  "metrics": {"rmse_log": 1.71, "mae_log": 1.22, "r2_log": 0.43, "median_ae_g": 61.0},
  "champion_metrics": {"rmse_log": 1.71, "mae_log": 1.22, "r2_log": 0.43, "median_ae_g": 61.0},
  "promoted": true
}
```

| Status | When |
|--------|------|
| 200 | training finished; `promoted` tells whether the new version became `@champion` |
| 422 | invalid body: `min_improvement` outside `[0, 1)` or unknown field |

### Request logs (input of the Evidently drift report)

`src/meteorite/prediction_log.py` appends every successful API call to a CSV file (`logs/` is git-ignored).
The header is written once when the file is created, missing folders are created, and a process-wide lock keeps
the lines of concurrent requests together. Rejected requests (422, 503) are not logged.

| File (env var, default) | One row per | Columns |
|-------------------------|-------------|---------|
| `PREDICTION_LOG_PATH`, `logs/predictions.csv` | predicted record | `timestamp`, `request_id`, `recclass`, `nametype`, `fall`, `year`, `reclat`, `reclong`, `prediction`, `model_version` |
| `TRAINING_LOG_PATH`, `logs/training.csv` | `/train` call | `timestamp`, `run_id`, `model_version`, `promoted` |

- `timestamp`: UTC, ISO 8601 (`2026-11-24T08:39:48.530492+00:00`).
- `request_id`: uuid4 per `/predict` call, shared by all records of the request and returned in the response.
- Missing optional features (`year`, `reclat`, `reclong`) are empty cells, i.e. `NaN` in `pandas.read_csv`.
- The feature columns have the same names as `FEATURE_COLUMNS` in the training data, so the monitoring code can
  compare `logs/predictions.csv` (current) with `data/processed/meteorites_sample.csv` (reference) directly.

```csv
timestamp,request_id,recclass,nametype,fall,year,reclat,reclong,prediction,model_version
2026-11-24T08:39:48.530492+00:00,5b66ef31-222b-4111-ab89-85654b38141f,L6,Valid,Found,1998.0,-76.7,159.4,37.9,2
2026-11-24T08:39:48.530492+00:00,5b66ef31-222b-4111-ab89-85654b38141f,H5,Valid,Found,,,,214.6,2
```

### MLflow artifacts of the endpoints

Both endpoints leave a trace in MLflow (`src/meteorite/api_tracking.py`, `ApiTracker`):

| Endpoint | Experiment | What is stored |
|----------|------------|----------------|
| `POST /train` | `meteorite-mass` (`MLFLOW_EXPERIMENT_NAME`) | the `train` run of `train_and_register()` (model, metrics, dataset, nested CV runs, registered version) + tag `source=api` |
| `POST /predict` | `meteorite-predictions` | one run per request (`predict-<request_id[:8]>`): artifacts `request.json` and `response.json`, metric `n_records`, tags `request_id`, `model_version`, `source=api` |

- The `request_id` connects the response, the rows of `logs/predictions.csv` and the MLflow run
  (MLflow UI search: `tags.request_id = '<id>'`).
- The predict run is written in a FastAPI background task, after the response has been sent, so MLflow round
  trips do not add to the latency of `/predict`.
- `ApiTracker` uses `MlflowClient` instead of the fluent `mlflow.*` API: the fluent API keeps one active
  experiment per process, and a concurrent `/train` would switch it.
- Trainings started outside the API (`python -m meteorite.training`, `mlflow run`) have no `source=api` tag,
  so the MLflow UI filter `tags.source = 'api'` lists the API-triggered ones.

### Errors and logging

- Every error body has the same shape, `{"detail": ...}`: 422 (validation, list of field errors from FastAPI),
  503 (no champion) and 500 (any unexpected exception: `{"detail": "Internal server error"}`, the stack trace goes
  to the log only, never to the client).
- `/health` answers 200 even without a champion, and the `champion` field tells whether `/predict` can serve yet.
- If MLflow is unreachable while a predict run is written, the response is not affected: the error is logged and
  the request is still in `logs/predictions.csv`.
- `src/meteorite/logging_config.py` sends the `meteorite.*` loggers (no `print`) to stderr in key=value format,
  so `docker compose logs api` is easy to grep. Level: `LOG_LEVEL` env var (`DEBUG`, `INFO` default, `WARNING`,
  `ERROR`); an unknown value stops the API at start-up.

```text
2026-11-25 09:12:03,417 level=INFO logger=meteorite.api.routes predict request_id=5b66ef31-... records=2 model_version=2
2026-11-25 09:13:10,022 level=INFO logger=meteorite.api.routes train finished run_id=9c1d... best_model=random_forest model_version=3 promoted=True seconds=44.8
```

### Screenshots (REST API)

Taken on a local run without Docker (`uvicorn` + `mlflow ui` on a sqlite store) with the real 5,000-row DVC
sample: `python -m meteorite.training` registered version 1 as champion, then the requests below were sent from
the Swagger UI (http://127.0.0.1:8000/docs).

| View | Screenshot |
|------|-----------|
| Swagger UI: the three endpoints, `GET /health` with `champion: true` | ![swagger](docs/screenshots/api_swagger_overview.png) |
| `POST /predict` with three records (one with only `recclass`): `request_id`, `model_version`, grams | ![predict](docs/screenshots/api_predict_swagger.png) |
| `POST /train` with `min_improvement: 0.0`: version 2, same holdout score as the champion, so `promoted: true` | ![train](docs/screenshots/api_train_swagger.png) |
| MLflow `meteorite-predictions` experiment: the run of the `/predict` call above with `request.json` / `response.json` | ![mlflow predict run](docs/screenshots/mlflow_predict_artifacts.png) |
| `pytest` with coverage: 149 tests, 100 % over `src/` and `tests/` (terminal output rendered as an image, warnings summary left out) | ![pytest](docs/screenshots/api_tests_pytest.png) |

## Running the system

Install Docker with the Compose v2 plugin and configure the DagsHub remote as described in the DVC setup.
From the repository root, fetch the versioned data and start the stack:

```sh
dvc pull
docker compose up
```

| Service | Local address | Role |
| --- | --- | --- |
| MLflow | http://localhost:5000 | Tracks experiments and serves registered model artifacts. |
| Trainer | `docker compose logs trainer` | Runs initial training after MLflow is healthy, then exits. |
| REST API | http://localhost:8000/docs | Starts after the trainer succeeds. `/health` reports champion readiness. |
| Streamlit | http://localhost:8501 | Shows prediction activity and the Evidently drift report. |
| Airflow | http://localhost:8080 | Schedules daily retraining once the API is healthy. |

`docker compose ps --all` shows the long-running services and the trainer's expected `Exited (0)` state.
Compose mounts `data/` read-only and persists the MLflow store, API logs and Airflow state in named volumes.
Streamlit mounts the prediction-log volume read-only. Export the CSVs after making the corresponding API calls:

```sh
docker compose cp api:/app/logs/predictions.csv ./predictions.csv
docker compose cp api:/app/logs/training.csv ./training.csv
```

The prediction CSV contains a row per record. The training CSV contains one row per completed `/train` call.

If a host port is busy, set `METEORITE_MLFLOW_PORT`, `METEORITE_API_PORT`, `METEORITE_STREAMLIT_PORT` or
`METEORITE_AIRFLOW_PORT` before starting. For example, put `METEORITE_API_PORT=18000` in a local `.env` file
beside `docker-compose.yml` to open Swagger at http://localhost:18000/docs. Other services still reach the API at
`http://api:8000` inside the Compose network.
After changing application code, run `docker compose up --build` to rebuild.
If the API fails to start on a fresh checkout, use `docker compose logs trainer` to check whether the sample
was readable and the initial champion was registered. Once the API is listening, check `GET /health` at
http://localhost:8000/health. A response with `champion: true` confirms readiness for predictions.
Use `docker compose down` to stop the stack and
keep its named volumes for the next run.

## Continuous integration

[![CI](https://github.com/speter9701/MLSecOps_MeteoriteLandings/actions/workflows/ci.yml/badge.svg)](https://github.com/speter9701/MLSecOps_MeteoriteLandings/actions/workflows/ci.yml)

Pull requests and pushes to `main` run the Python 3.13 quality job and the Docker image build.
The quality job runs pre-commit and pytest, enforces 95% coverage across `src/` and `tests/`,
and uploads `coverage.xml` as the **coverage** artifact. Open the corresponding run in GitHub Actions to
download it. Tests use synthetic fixtures and need no DagsHub credentials. The Docker job validates the
Compose configuration before building the application image.

## Monitoring

In Swagger, send a `POST /predict` request with a few records:

```json
{
  "records": [
    {"recclass": "L6", "fall": "Found", "year": 1998, "reclat": -76.7, "reclong": 159.4},
    {"recclass": "H5", "fall": "Fell", "year": 2001, "reclat": 46.0, "reclong": 19.0}
  ]
}
```

Open Streamlit and select **Refresh data** after the API responds. The dashboard counts prediction rows by UTC day,
so a request with two records adds two rows. If it still shows no predictions, check that `POST /predict` returned
200 and that the `api` and `streamlit` services mount the same prediction-log volume.
Evidently compares the six model features in those rows with the cleaned DVC sample. The report lists
features where it detected drift and skips features with no comparable observations, such as a coordinate
omitted from every request. Drift measures differences in feature distributions.

## Scheduled retraining

The `retrain_meteorite_model` DAG runs daily in UTC with catch-up disabled and one active run at a time.
Its single task calls `POST /train` and logs the run ID, model version and promotion result. The training
pipeline registers the challenger and keeps serving the existing champion when the challenger fails the
promotion rule. After a successful task, find its `run_id` in the Airflow task log and open the corresponding
run in the `meteorite-mass` MLflow experiment. The `promoted` flag determines whether the version became champion.

On the first start, use `docker compose logs airflow` to locate the generated local administrator credentials.
On later starts, Airflow can report the credentials file path instead. Within the Airflow container the default path
is `/opt/airflow/simple_auth_manager_passwords.json.generated`. After signing in, open the DAG to inspect its
task and run history, or trigger it manually for a demo. The task fails on
unsuccessful HTTP responses. Automatic task retries are disabled because a timed-out request can still be
training on the API server.

## Infrastructure screenshots

The dashboard and registry screenshots are from a local integration run with the versioned training sample.
The Compose status capture reproduces the recorded `docker compose ps --all` output. The CI capture summarizes
the two successful jobs returned by the GitHub Actions API.

| Evidence | Screenshot |
| --- | --- |
| Prediction activity and data drift | [Streamlit and Evidently](docs/screenshots/streamlit_evidently_report.png) |
| Successful retraining task | [Airflow DAG](docs/screenshots/airflow_dag.png) |
| Model registry and champion alias | [MLflow model registry](docs/screenshots/mlflow_infra_registry.png) |
| Local pre-commit checks | [Pre-commit output](docs/screenshots/precommit_hooks.png) |
| Complete Docker Compose stack | [Container status](docs/screenshots/docker_compose_ps.png) |
| Successful CI on `main` | [CI job results](docs/screenshots/github_actions_green.png) |

- [End-to-end Compose run](https://github.com/speter9701/MLSecOps_MeteoriteLandings/actions/runs/46146664060)
  and [recorded results](https://github.com/speter9701/MLSecOps_MeteoriteLandings/actions/runs/46146664060/artifacts/15264371347).
- [Passing CI run on `main`](https://github.com/speter9701/MLSecOps_MeteoriteLandings/actions/runs/46145173514).

## AI assistance

OpenAI Codex assisted with the infrastructure and monitoring implementation, tests, troubleshooting,
documentation, and the subsequent infrastructure cleanup.

REST API part: GitHub Copilot (agent mode in VS Code) wrote the code, tests and README sections of the
API branches and took the API screenshots, step by step on the planned feature branches; every change was
reviewed, run locally and merged through reviewed pull requests.
