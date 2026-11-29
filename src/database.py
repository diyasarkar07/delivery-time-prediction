"""SQLite access layer for DTPS (SRS Section 9).

All SQL lives here.  Page modules call these helpers rather than embedding
queries, and every statement that touches user input is parameterized.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src import config

LOGGER = logging.getLogger("dtps.database")


class DatabaseError(RuntimeError):
    """Raised when a database operation cannot be completed."""


CREATE_MODEL_RUNS = """
CREATE TABLE IF NOT EXISTS model_runs (
    model_version          TEXT PRIMARY KEY,
    trained_at_utc         TEXT NOT NULL,
    model_type             TEXT NOT NULL,
    feature_name           TEXT NOT NULL,
    target_name            TEXT NOT NULL,
    processed_sha256       TEXT NOT NULL,
    source_sha256          TEXT NOT NULL,
    processed_rows         INTEGER NOT NULL,
    train_rows             INTEGER NOT NULL,
    test_rows              INTEGER NOT NULL,
    coefficient            REAL NOT NULL,
    intercept              REAL NOT NULL,
    r2                     REAL NOT NULL,
    mae_min                REAL NOT NULL,
    mse_min2               REAL NOT NULL,
    rmse_min               REAL NOT NULL,
    train_distance_min_km  REAL NOT NULL,
    train_distance_max_km  REAL NOT NULL,
    random_state           INTEGER NOT NULL,
    test_size              REAL NOT NULL
);
"""

CREATE_PREDICTIONS = """
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id              INTEGER PRIMARY KEY AUTOINCREMENT,
    predicted_at_utc           TEXT NOT NULL,
    distance_km                REAL NOT NULL CHECK (distance_km > 0),
    predicted_time_min         REAL NOT NULL,
    predicted_time_rounded_min INTEGER NOT NULL,
    range_status               TEXT NOT NULL,
    model_version              TEXT NOT NULL
        REFERENCES model_runs (model_version)
);
"""

CREATE_APP_EVENTS = """
CREATE TABLE IF NOT EXISTS app_events (
    event_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    occurred_at_utc TEXT NOT NULL,
    event_type      TEXT NOT NULL,
    severity        TEXT NOT NULL,
    message         TEXT NOT NULL,
    context_json    TEXT
);
"""

PREDICTION_EXPORT_COLUMNS = (
    "prediction_id",
    "predicted_at_utc",
    "distance_km",
    "predicted_time_min",
    "predicted_time_rounded_min",
    "range_status",
    "model_version",
)


def utc_now_iso() -> str:
    """Current UTC timestamp in ISO-8601 form (SRS DB-07)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def get_connection(db_path: str | Path | None = None):
    """Yield a SQLite connection with foreign keys enabled and safe cleanup."""
    path = Path(db_path) if db_path is not None else config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON;")
        yield connection
    finally:
        connection.close()


def initialize_database(db_path: str | Path | None = None) -> None:
    """Create the schema if it does not exist (SRS DB-01)."""
    try:
        with get_connection(db_path) as connection:
            with connection:
                connection.execute(CREATE_MODEL_RUNS)
                connection.execute(CREATE_PREDICTIONS)
                connection.execute(CREATE_APP_EVENTS)
    except sqlite3.Error as exc:
        LOGGER.error("Database initialisation failed: %s", exc)
        raise DatabaseError("Database initialisation failed.") from exc


def upsert_model_run(metadata: dict, db_path: str | Path | None = None) -> None:
    """Insert or refresh the current model row from trusted metadata JSON."""
    statement = """
        INSERT INTO model_runs (
            model_version, trained_at_utc, model_type, feature_name, target_name,
            processed_sha256, source_sha256, processed_rows, train_rows, test_rows,
            coefficient, intercept, r2, mae_min, mse_min2, rmse_min,
            train_distance_min_km, train_distance_max_km, random_state, test_size
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(model_version) DO UPDATE SET
            trained_at_utc        = excluded.trained_at_utc,
            model_type            = excluded.model_type,
            feature_name          = excluded.feature_name,
            target_name           = excluded.target_name,
            processed_sha256      = excluded.processed_sha256,
            source_sha256         = excluded.source_sha256,
            processed_rows        = excluded.processed_rows,
            train_rows            = excluded.train_rows,
            test_rows             = excluded.test_rows,
            coefficient           = excluded.coefficient,
            intercept             = excluded.intercept,
            r2                    = excluded.r2,
            mae_min               = excluded.mae_min,
            mse_min2              = excluded.mse_min2,
            rmse_min              = excluded.rmse_min,
            train_distance_min_km = excluded.train_distance_min_km,
            train_distance_max_km = excluded.train_distance_max_km,
            random_state          = excluded.random_state,
            test_size             = excluded.test_size;
    """
    parameters = (
        str(metadata["model_version"]),
        str(metadata.get("trained_at_utc", utc_now_iso())),
        str(metadata["model_type"]),
        str(metadata["feature_name"]),
        str(metadata["target_name"]),
        str(metadata["processed_sha256"]),
        str(metadata.get("source_sha256", "")),
        int(metadata["processed_rows"]),
        int(metadata["train_rows"]),
        int(metadata["test_rows"]),
        float(metadata["coefficient"]),
        float(metadata["intercept"]),
        float(metadata["r2"]),
        float(metadata["mae_min"]),
        float(metadata["mse_min2"]),
        float(metadata["rmse_min"]),
        float(metadata["train_distance_min_km"]),
        float(metadata["train_distance_max_km"]),
        int(metadata["random_state"]),
        float(metadata["test_size"]),
    )
    try:
        with get_connection(db_path) as connection:
            with connection:
                connection.execute(statement, parameters)
    except (sqlite3.Error, KeyError, TypeError, ValueError) as exc:
        LOGGER.error("Model metadata upsert failed: %s", exc)
        raise DatabaseError("Could not store current model metadata.") from exc


def insert_prediction(
    distance_km: float,
    predicted_time_min: float,
    predicted_time_rounded_min: int,
    range_status: str,
    model_version: str,
    db_path: str | Path | None = None,
) -> int:
    """Insert one prediction-history row and return its prediction_id."""
    statement = """
        INSERT INTO predictions (
            predicted_at_utc, distance_km, predicted_time_min,
            predicted_time_rounded_min, range_status, model_version
        ) VALUES (?, ?, ?, ?, ?, ?);
    """
    parameters = (
        utc_now_iso(),
        float(distance_km),
        float(predicted_time_min),
        int(predicted_time_rounded_min),
        str(range_status),
        str(model_version),
    )
    try:
        with get_connection(db_path) as connection:
            with connection:
                cursor = connection.execute(statement, parameters)
                return int(cursor.lastrowid)
    except sqlite3.Error as exc:
        LOGGER.error("Prediction history insert failed: %s", exc)
        raise DatabaseError("Prediction history could not be saved.") from exc


def fetch_predictions(
    limit: int | None = None, db_path: str | Path | None = None
) -> pd.DataFrame:
    """Return prediction history newest first (SRS HIST-01)."""
    columns = ", ".join(PREDICTION_EXPORT_COLUMNS)
    statement = f"SELECT {columns} FROM predictions ORDER BY prediction_id DESC"
    parameters: tuple = ()
    if limit is not None:
        statement += " LIMIT ?"
        parameters = (int(limit),)
    try:
        with get_connection(db_path) as connection:
            rows = connection.execute(statement, parameters).fetchall()
    except sqlite3.Error as exc:
        LOGGER.error("Prediction history read failed: %s", exc)
        raise DatabaseError("Prediction history could not be read.") from exc
    return pd.DataFrame(
        [dict(row) for row in rows], columns=list(PREDICTION_EXPORT_COLUMNS)
    )


def count_predictions(db_path: str | Path | None = None) -> int:
    """Return the number of stored prediction rows."""
    try:
        with get_connection(db_path) as connection:
            row = connection.execute("SELECT COUNT(*) AS n FROM predictions;").fetchone()
            return int(row["n"])
    except sqlite3.Error as exc:
        LOGGER.error("Prediction count failed: %s", exc)
        raise DatabaseError("Prediction history could not be read.") from exc


def insert_event(
    event_type: str,
    severity: str,
    message: str,
    context: dict | None = None,
    db_path: str | Path | None = None,
) -> int | None:
    """Record a non-sensitive application event; never raises to the caller."""
    statement = """
        INSERT INTO app_events (
            occurred_at_utc, event_type, severity, message, context_json
        ) VALUES (?, ?, ?, ?, ?);
    """
    context_json = json.dumps(context) if context else None
    try:
        with get_connection(db_path) as connection:
            with connection:
                cursor = connection.execute(
                    statement,
                    (utc_now_iso(), str(event_type), str(severity), str(message), context_json),
                )
                return int(cursor.lastrowid)
    except sqlite3.Error as exc:
        LOGGER.error("Application event could not be stored: %s", exc)
        return None


def fetch_events(limit: int = 50, db_path: str | Path | None = None) -> pd.DataFrame:
    """Return the most recent application events, newest first."""
    statement = """
        SELECT event_id, occurred_at_utc, event_type, severity, message, context_json
        FROM app_events ORDER BY event_id DESC LIMIT ?;
    """
    try:
        with get_connection(db_path) as connection:
            rows = connection.execute(statement, (int(limit),)).fetchall()
    except sqlite3.Error as exc:
        LOGGER.error("Application event read failed: %s", exc)
        return pd.DataFrame()
    return pd.DataFrame([dict(row) for row in rows])


def model_run_exists(model_version: str, db_path: str | Path | None = None) -> bool:
    """Return True when the given model version is present in model_runs."""
    try:
        with get_connection(db_path) as connection:
            row = connection.execute(
                "SELECT 1 FROM model_runs WHERE model_version = ? LIMIT 1;",
                (str(model_version),),
            ).fetchone()
            return row is not None
    except sqlite3.Error as exc:
        LOGGER.error("model_runs lookup failed: %s", exc)
        return False
