# Delivery Time Prediction System (DTPS)

A web-based data-analytics project that predicts **delivery time in minutes**
from a single independent variable, **delivery distance in kilometres**, using
simple linear regression.

```
Delivery Distance (km)  ->  Simple Linear Regression  ->  Predicted Delivery Time (min)
```

## 1. Project description

DTPS demonstrates a complete, auditable data-analytics lifecycle: acquire a
public dataset, validate and clean it, derive delivery distance from GPS
coordinates with the Haversine formula, train and evaluate an ordinary
least-squares linear regression model offline, serve that saved model through
a Streamlit website, store prediction history in SQLite, and explain every
number the site displays.

## 2. Academic objective

The model is intentionally limited to one feature so the relationship between
distance and delivery time can be demonstrated, visualised and interpreted
clearly. Traffic, weather, vehicle type, courier rating, order type and city
exist in the raw dataset but are deliberately excluded from version 1.0.

## 3. System architecture summary

| Stage | Where it runs | Output |
| --- | --- | --- |
| Raw acquisition | Developer machine (one-time download) | `data/raw/<source file>` |
| Preprocessing | `python scripts/prepare_data.py` (offline CLI) | `data/processed/deliveries_clean.csv`, `reports/data_quality_report.json` |
| Training + evaluation | `python scripts/train_model.py` (offline CLI) | `models/*.joblib`, `models/model_metadata.json`, `reports/model_metrics.json` |
| Website | `streamlit run app.py` (Python server) | Pages, predictions, charts |
| History | SQLite via `src/database.py` | `data/app/delivery_time.db` |

The browser never trains or executes the model. All validation, analytics,
model loading, prediction and database access happen in the Python server
process.

## 4. Technology stack

| Layer | Component |
| --- | --- |
| Language | Python 3.12 |
| Web UI/server | Streamlit 1.61.1 |
| Data frames | pandas 3.0.5 |
| Numerical | NumPy 2.4.6 |
| Machine learning | scikit-learn 1.9.0 |
| Visualisation | Plotly 6.9.0 |
| Model serialisation | joblib 1.5.3 |
| Database | SQLite (Python standard-library `sqlite3`) |
| Testing | pytest 9.1.1 |
| Hosting target | Streamlit Community Cloud |

> Deviation from the SRS baseline: the SRS names `numpy==2.5.2`. That version
> is not published on PyPI, so the project pins the newest available
> `numpy==2.4.6`, which installs cleanly on Python 3.12 alongside the other
> pinned versions. Every other pin matches the SRS exactly.

## 5. Dataset source and provenance

| Item | Value |
| --- | --- |
| Title | India Food Delivery Time Prediction |
| Source | https://www.kaggle.com/datasets/changlechangsu/india-food-delivery-time-prediction |
| Licence note | The Kaggle listing states an MIT licence |
| File used in this build | `data/raw/archive.zip` - the download as distributed, holding `India-Food-Delivery-Time-Prediction.txt` (JSON array, 41,953 records) |
| Raw SHA-256 (archive) | `4887f65e0c8bd623a151202e96624095cc20579e8d889dd5ca5aa3bccd0e815e` |
| Processed SHA-256 | `7bbad66ea277056c669299dea3e1cab8f3cecad034f5ffe7b53abcc89d0dde23` |

The raw file is treated as immutable and is excluded from Git.
`data/raw/README.md` explains how to re-acquire it. The pipeline reads the
dataset directly from the downloaded `.zip`, or from an extracted `.csv` or
`.json` / `.txt` JSON array - all three carry the same 20-field schema and
produce a byte-identical processed CSV.

## 6. Directory structure

```
delivery-time-prediction/
├── app.py                     # Streamlit entrypoint: page config, startup checks, navigation
├── setup.bat  run_app.bat  run_tests.bat   # Windows convenience launchers
├── requirements.txt
├── README.md
├── pytest.ini
├── .gitignore
├── .streamlit/config.toml
├── app_pages/                 # One module per website page + shared UI helpers
│   ├── home.py  predict.py  dashboard.py  dataset_explorer.py
│   ├── regression_analysis.py  model_performance.py
│   ├── prediction_history.py  about.py  _ui.py
├── src/
│   ├── config.py              # Paths, constants, canonical messages
│   ├── distance.py            # Haversine + coordinate validation
│   ├── data_processing.py     # Raw -> canonical transformation
│   ├── model_service.py       # Load artifacts, integrity check, predict, range status
│   ├── database.py            # All SQLite DDL and parameterised queries
│   ├── analytics.py           # Descriptive statistics, chart data, diagnostics split
│   └── validators.py          # Input and artifact validation
├── scripts/
│   ├── prepare_data.py  train_model.py  init_db.py  backup_db.py
├── data/
│   ├── raw/archive.zip        # Raw source download (git-ignored, immutable)
│   ├── raw/README.md          # Provenance + re-acquisition instructions
│   ├── processed/deliveries_clean.csv
│   └── app/                   # SQLite database (git-ignored)
├── models/
│   ├── delivery_time_linear_regression.joblib
│   └── model_metadata.json
├── reports/
│   ├── data_quality_report.json
│   └── model_metrics.json
└── tests/
    ├── test_distance.py  test_data_processing.py  test_validation.py
    ├── test_model_service.py  test_database.py
    ├── test_artifact_integrity.py  test_app_runtime.py
```

## 7. Preprocessing explanation

`scripts/prepare_data.py` runs a deterministic sequence:

1. Hash the raw file (SHA-256) **before** any transformation.
2. Load it read-only (a `.zip` is read in memory and never extracted to disk); trim column names; verify all critical columns exist -
   a missing column stops the run with a named error and no output file.
3. Attach `source_row_number` (1-based) for traceability to the raw row.
4. Remove exact duplicate rows, keeping the first occurrence.
5. Trim `ID` and the target text, canonicalise the approved target alias
   (`Time_taken (min)` / `Time_taken(min)`) to `delivery_time_min`, and strip
   the `(min)` unit prefix the source writes into the value.
6. Coerce the four coordinates and the target to numeric; unparsable values
   become missing and are rejected.
7. Reject coordinates that are non-finite, out of global latitude/longitude
   range, **or zero** - a zero coordinate is outside the intended India
   delivery geography and is treated as an invalid location marker.
8. Reject all records of any `delivery_id` whose critical values conflict.
9. Derive `distance_km` by Haversine.
10. Reject non-finite or non-positive `distance_km` and `delivery_time_min`.
    Statistical outliers are **not** removed - only invalid records are.
11. Write exactly the eight canonical columns to
    `data/processed/deliveries_clean.csv` (no index column), then write
    `reports/data_quality_report.json` and the processed SHA-256.

Result for this build: **41,953 raw rows -> 41,953 accepted, 0 rejected.**
This particular Kaggle distribution contains no zero/out-of-range coordinates,
no unparsable targets and no duplicate IDs; the rejection rules are exercised
by the automated tests using synthetic records.

## 8. Haversine distance explanation

`distance_km` is the great-circle distance between the restaurant and the
delivery destination, using Earth mean radius 6371.0088 km:

```
a = sin²((lat2-lat1)/2) + cos(lat1) * cos(lat2) * sin²((lon2-lon1)/2)
c = 2 * atan2(sqrt(a), sqrt(1-a))
distance_km = 6371.0088 * c
```

This is a **straight-line** geographic distance, not a road-routing distance,
so it systematically understates real travel distance.

## 9. Linear-regression methodology

- Estimator: `sklearn.linear_model.LinearRegression(fit_intercept=True)`.
- `X` = `distance_km` only (one column). `y` = `delivery_time_min`.
- Split: 80% train / 20% test, `shuffle=True`, `random_state=42` (mandatory
  for reproducibility).
- The model is fitted on the training subset only; the test subset is used
  exclusively for evaluation.
- The fitted model is serialised with joblib; the website loads that artifact
  and never refits a model at request time.

Fitted equation from the current training run:

```
predicted_delivery_time_min = 21.0617 + 0.5415 x distance_km
```

Interpretation: for each additional kilometre of delivery distance, the model
predicts an average increase of about **0.542 minutes**. The intercept
(21.06 min) is the mathematical value at 0 km; it anchors the line but is not
a realistic standalone delivery estimate.

## 10. Model-evaluation metrics (held-out test set)

| Metric | Value |
| --- | --- |
| R² | 0.098 |
| MAE | 7.17 min |
| MSE | 77.68 min² |
| RMSE | 8.81 min |
| Train rows | 33,562 |
| Test rows | 8,391 |
| Model version | `LR1-7bbad66e-rs42` |

These are the actual values in `models/model_metadata.json` and
`reports/model_metrics.json` from the current run; the website reads them from
those files and never hard-codes metric values. A low R² is the expected,
honest result for a one-feature model of a process driven by many factors.

## 11. SQLite usage

The database stores runtime records only - never the training data:

- `model_runs` - a copy of the current model metadata (primary key
  `model_version`) for traceability.
- `predictions` - one row per successful prediction: unrounded prediction,
  rounded prediction, distance, range status, model version, UTC timestamp.
  `FOREIGN KEY` to `model_runs`, `CHECK (distance_km > 0)`.
- `app_events` - non-sensitive diagnostic events (startup, database or model
  errors).

Every connection sets `PRAGMA foreign_keys = ON`, all statements are
parameterised, and no personal identifiers are collected or stored.

## 12. Local installation

### Windows quick start (Command Prompt)

```
cd /d "C:\Local WorkSpace\1. Code Space\time-prediction-model"
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Three convenience batch files run exactly those commands for you:

| File | Purpose |
| --- | --- |
| `setup.bat` | One-time: creates `.venv` and installs `requirements.txt` |
| `run_app.bat` | Every time: activates `.venv` and starts the website |
| `run_tests.bat` | Runs `pytest -q` |

### macOS / Linux

```
git clone <your-github-repository-url>
cd delivery-time-prediction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Then place the raw dataset in `data/raw/` as described in
`data/raw/README.md`.

## 13. Generate the processed dataset

```
python scripts/prepare_data.py --input data/raw/archive.zip --output data/processed/deliveries_clean.csv
```

Prints source rows, accepted rows, rejected rows with reasons, output paths
and both SHA-256 hashes.

## 14. Train the model

```
python scripts/train_model.py --data data/processed/deliveries_clean.csv
```

Writes the joblib artifact, `models/model_metadata.json` and
`reports/model_metrics.json`, prints the actual fitted equation and test
metrics, and performs a load-back check (the reloaded artifact must reproduce
the in-memory predictions) before reporting success.

## 15. Initialise the database and run the tests

```
python scripts/init_db.py
pytest -q
```

## 16. Run the website locally

```
streamlit run app.py
```

Open the localhost URL Streamlit prints. Local prediction history persists
across restarts until `data/app/delivery_time.db` is deleted.

Optional maintenance: `python scripts/backup_db.py` copies the history file
safely using the SQLite backup API.

## 17. Expected workflow

1. Install dependencies.
2. Download and place the raw dataset.
3. Run preprocessing.
4. Train the model.
5. Run the tests.
6. Run the application locally.
7. Push the deployable artifacts to GitHub.
8. Deploy `app.py` on Streamlit Community Cloud with Python 3.12.
9. Verify every page and record the deployed URL.

Pages: Home, Predict Delivery Time, Data Analysis Dashboard, Dataset Explorer,
Regression Analysis, Model Performance, Prediction History,
Methodology & About.

## 18. Streamlit Community Cloud deployment

1. Push the repository to GitHub. Commit application code,
   `requirements.txt`, `.streamlit/config.toml`, the processed CSV, the model
   `.joblib`, `models/model_metadata.json` and both report JSON files. Do
   **not** commit the SQLite database or the raw dataset.
2. In Streamlit Community Cloud, create a new app from the repository.
3. Branch `main`, entrypoint `app.py`, repository root as the working
   directory.
4. In Advanced settings, select **Python 3.12**.
5. Optionally set `APP_ENV=cloud` so the site shows the cloud-persistence
   notice on the Prediction History page.
6. Deploy, then check the logs for dependency install, artifact hash
   validation, database initialisation and model load.

The cloud app never downloads Kaggle data and never trains a model at startup
- it loads the committed artifacts.

## 19. Cloud SQLite persistence limitation

Streamlit Community Cloud does not guarantee persistence of locally written
files. DTPS creates and uses SQLite normally while the instance is running,
but **prediction history can be lost after a restart or redeployment**. This
is accepted for version 1.0. A production extension would replace runtime
SQLite history with a managed database while keeping the same logical fields.

## 20. Known limitations

- One feature only; traffic, weather, vehicle and preparation time are
  excluded by design, so R² is low and individual predictions vary widely.
- Straight-line Haversine distance, not road distance.
- Predictions outside the training distance range (1.47 - 20.97 km in this
  build) are extrapolations and are flagged as such; the hard input limit is
  100 km.
- The intercept is not a meaningful zero-distance delivery estimate.
- Output is an educational statistical estimate, not a production ETA.
- Cloud prediction history is not durable.
- The raw dataset requires a Kaggle account to re-download.

## 21. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| App shows "The prediction model is unavailable because required artifacts failed an integrity check." | The processed CSV no longer matches the hash recorded at training time, or an artifact is missing | Re-run `prepare_data.py`, then `train_model.py`, then reload the page |
| `SCHEMA ERROR: Raw file is missing required column(s): ...` | Wrong or truncated raw file | Re-download the dataset per `data/raw/README.md` |
| `ERROR: Raw dataset not found` | Wrong `--input` path | Check the filename in `data/raw/` (this build uses `archive.zip`) |
| `SCHEMA ERROR: ... expected exactly one data file inside the archive` | The zip holds more than one dataset file | Extract the delivery dataset and pass that single file to `--input` |
| Prediction shows "Prediction generated, but this session could not save it to history." | SQLite write failed (permissions or read-only filesystem) | Check write access to `data/app/`; the prediction itself is still valid |
| Prediction History is empty after a cloud redeploy | Expected cloud behaviour | See section 19 |
| `pytest` reports skipped model tests | Artifacts not built yet | Run `prepare_data.py` and `train_model.py` first |
| Charts render slowly on first load | Cold start plus 41,953-row dataset | Subsequent reruns use `st.cache_data` / `st.cache_resource` |
