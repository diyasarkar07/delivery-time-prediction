"""Tests for the SQLite layer (SRS Section 9, 17.1)."""

from __future__ import annotations


import pytest

from src import database


def _tables(db_path):
    with database.get_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table';"
        ).fetchall()
    return {row["name"] for row in rows}


def test_initialize_creates_all_three_tables(temp_db):
    database.initialize_database(temp_db)
    assert {"model_runs", "predictions", "app_events"} <= _tables(temp_db)


def test_initialize_is_idempotent(temp_db):
    database.initialize_database(temp_db)
    database.initialize_database(temp_db)
    assert {"model_runs", "predictions", "app_events"} <= _tables(temp_db)


def test_foreign_keys_are_enabled_on_every_connection(temp_db):
    database.initialize_database(temp_db)
    with database.get_connection(temp_db) as connection:
        assert connection.execute("PRAGMA foreign_keys;").fetchone()[0] == 1


def test_model_upsert_inserts_then_updates(temp_db, model_metadata_stub):
    database.initialize_database(temp_db)
    database.upsert_model_run(model_metadata_stub, temp_db)
    assert database.model_run_exists(model_metadata_stub["model_version"], temp_db)

    updated = dict(model_metadata_stub, r2=0.42)
    database.upsert_model_run(updated, temp_db)

    with database.get_connection(temp_db) as connection:
        rows = connection.execute("SELECT model_version, r2 FROM model_runs;").fetchall()
    assert len(rows) == 1
    assert rows[0]["r2"] == pytest.approx(0.42)


def test_prediction_insert_and_read_back(temp_db, model_metadata_stub):
    database.initialize_database(temp_db)
    database.upsert_model_run(model_metadata_stub, temp_db)

    prediction_id = database.insert_prediction(
        distance_km=12.5,
        predicted_time_min=27.830811,
        predicted_time_rounded_min=28,
        range_status="IN_RANGE",
        model_version=model_metadata_stub["model_version"],
        db_path=temp_db,
    )
    assert prediction_id >= 1

    history = database.fetch_predictions(db_path=temp_db)
    assert len(history) == 1
    row = history.iloc[0]
    assert row["distance_km"] == pytest.approx(12.5)
    # The unrounded float is what gets stored (SRS PRD-05).
    assert row["predicted_time_min"] == pytest.approx(27.830811)
    assert row["predicted_time_rounded_min"] == 28
    assert row["range_status"] == "IN_RANGE"


def test_history_is_returned_newest_first(temp_db, model_metadata_stub):
    database.initialize_database(temp_db)
    database.upsert_model_run(model_metadata_stub, temp_db)
    for distance in (1.0, 2.0, 3.0):
        database.insert_prediction(
            distance_km=distance,
            predicted_time_min=20.0 + distance,
            predicted_time_rounded_min=int(20 + distance),
            range_status="IN_RANGE",
            model_version=model_metadata_stub["model_version"],
            db_path=temp_db,
        )
    history = database.fetch_predictions(db_path=temp_db)
    assert history["distance_km"].tolist() == [3.0, 2.0, 1.0]
    assert history["prediction_id"].is_monotonic_decreasing


def test_history_carries_no_personal_identifier_columns(temp_db, model_metadata_stub):
    database.initialize_database(temp_db)
    with database.get_connection(temp_db) as connection:
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(predictions);").fetchall()
        }
    assert columns == {
        "prediction_id",
        "predicted_at_utc",
        "distance_km",
        "predicted_time_min",
        "predicted_time_rounded_min",
        "range_status",
        "model_version",
    }
    for forbidden in ("name", "email", "ip_address", "user_agent", "session_id"):
        assert forbidden not in columns


def test_foreign_key_blocks_an_unknown_model_version(temp_db, model_metadata_stub):
    database.initialize_database(temp_db)
    database.upsert_model_run(model_metadata_stub, temp_db)
    with pytest.raises(database.DatabaseError):
        database.insert_prediction(
            distance_km=5.0,
            predicted_time_min=23.0,
            predicted_time_rounded_min=23,
            range_status="IN_RANGE",
            model_version="LR1-does-not-exist-rs42",
            db_path=temp_db,
        )
    assert database.count_predictions(temp_db) == 0


def test_check_constraint_blocks_a_non_positive_distance(temp_db, model_metadata_stub):
    database.initialize_database(temp_db)
    database.upsert_model_run(model_metadata_stub, temp_db)
    with pytest.raises(database.DatabaseError):
        database.insert_prediction(
            distance_km=0.0,
            predicted_time_min=21.0,
            predicted_time_rounded_min=21,
            range_status="IN_RANGE",
            model_version=model_metadata_stub["model_version"],
            db_path=temp_db,
        )


def test_timestamps_are_stored_in_utc(temp_db, model_metadata_stub):
    database.initialize_database(temp_db)
    database.upsert_model_run(model_metadata_stub, temp_db)
    database.insert_prediction(
        distance_km=4.0,
        predicted_time_min=23.2,
        predicted_time_rounded_min=23,
        range_status="IN_RANGE",
        model_version=model_metadata_stub["model_version"],
        db_path=temp_db,
    )
    stamp = database.fetch_predictions(db_path=temp_db).iloc[0]["predicted_at_utc"]
    assert stamp.endswith("+00:00")


def test_history_survives_reconnecting_to_the_same_file(temp_db, model_metadata_stub):
    database.initialize_database(temp_db)
    database.upsert_model_run(model_metadata_stub, temp_db)
    database.insert_prediction(
        distance_km=9.0,
        predicted_time_min=25.5,
        predicted_time_rounded_min=26,
        range_status="IN_RANGE",
        model_version=model_metadata_stub["model_version"],
        db_path=temp_db,
    )
    # A new connection (simulating an application restart) sees the same row.
    assert database.count_predictions(temp_db) == 1
    assert len(database.fetch_predictions(db_path=temp_db)) == 1


def test_events_are_recorded_and_readable(temp_db):
    database.initialize_database(temp_db)
    event_id = database.insert_event(
        "STARTUP", "INFO", "Test startup event", {"app_env": "test"}, temp_db
    )
    assert event_id is not None
    events = database.fetch_events(db_path=temp_db)
    assert events.iloc[0]["event_type"] == "STARTUP"
    assert events.iloc[0]["severity"] == "INFO"


def test_event_insert_never_raises_on_a_broken_database(tmp_path):
    broken = tmp_path / "broken.db"
    broken.write_bytes(b"this is not a sqlite database")
    assert database.insert_event("DB_WRITE_ERROR", "ERROR", "msg", None, broken) is None


def test_empty_history_returns_canonical_columns(temp_db):
    database.initialize_database(temp_db)
    history = database.fetch_predictions(db_path=temp_db)
    assert history.empty
    assert list(history.columns) == list(database.PREDICTION_EXPORT_COLUMNS)


def test_queries_are_parameterized_against_injection(temp_db, model_metadata_stub):
    database.initialize_database(temp_db)
    database.upsert_model_run(model_metadata_stub, temp_db)
    database.insert_prediction(
        distance_km=3.0,
        predicted_time_min=22.0,
        predicted_time_rounded_min=22,
        range_status="IN_RANGE",
        model_version=model_metadata_stub["model_version"],
        db_path=temp_db,
    )
    # A hostile "model version" string is treated as data, not SQL.
    assert (
        database.model_run_exists("x'; DROP TABLE predictions; --", temp_db) is False
    )
    assert database.count_predictions(temp_db) == 1
    assert {"predictions"} <= _tables(temp_db)
