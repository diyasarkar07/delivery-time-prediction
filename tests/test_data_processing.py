"""Tests for the preprocessing pipeline (SRS Section 5, 17.1)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.config import PROCESSED_COLUMNS
from src.data_processing import (
    SchemaError,
    build_quality_report,
    check_critical_columns,
    load_raw_dataframe,
    normalise_column_names,
    preprocess,
    resolve_target_column,
    sha256_of_file,
    write_processed_csv,
    write_quality_report,
)


def test_valid_frame_produces_canonical_schema(raw_frame):
    result = preprocess(raw_frame)
    assert list(result.processed.columns) == list(PROCESSED_COLUMNS)
    assert result.processed_rows == 2
    assert result.rejected_rows == 0


def test_target_alias_with_space_is_accepted(raw_frame):
    renamed = raw_frame.rename(columns={"Time_taken(min)": "Time_taken (min)"})
    result = preprocess(renamed)
    assert "delivery_time_min" in result.processed.columns
    assert result.processed["delivery_time_min"].tolist() == [33.0, 24.0]


def test_resolve_target_column_rejects_unknown_alias():
    with pytest.raises(SchemaError):
        resolve_target_column(["ID", "Delivery_duration"])


def test_column_names_are_trimmed():
    frame = pd.DataFrame({"  ID  ": ["x"], "Restaurant_latitude ": [1.0]})
    assert list(normalise_column_names(frame).columns) == ["ID", "Restaurant_latitude"]


def test_missing_critical_column_raises_named_error(raw_frame):
    broken = raw_frame.drop(columns=["Restaurant_latitude"])
    with pytest.raises(SchemaError) as excinfo:
        check_critical_columns(normalise_column_names(broken))
    assert "Restaurant_latitude" in str(excinfo.value)


def test_identifier_and_target_text_are_trimmed(raw_frame):
    result = preprocess(raw_frame)
    assert result.processed.loc[0, "delivery_id"] == "0xA001"
    assert result.processed.loc[0, "delivery_time_min"] == 33.0


def test_source_row_number_is_one_based(raw_frame):
    result = preprocess(raw_frame)
    assert result.processed["source_row_number"].tolist() == [1, 2]


def test_zero_coordinates_are_rejected(raw_frame):
    frame = raw_frame.copy()
    frame.loc[0, "Restaurant_latitude"] = 0.0
    result = preprocess(frame)
    assert result.rejection_counts["invalid_gps"] == 1
    assert result.processed_rows == 1


def test_out_of_range_coordinates_are_rejected(raw_frame):
    frame = raw_frame.copy()
    frame.loc[1, "Delivery_location_longitude"] = 999.0
    result = preprocess(frame)
    assert result.rejection_counts["invalid_gps"] == 1
    assert result.processed_rows == 1


def test_unparsable_coordinate_becomes_missing_and_is_rejected(raw_frame):
    frame = raw_frame.copy()
    frame["Restaurant_latitude"] = frame["Restaurant_latitude"].astype(object)
    frame.loc[0, "Restaurant_latitude"] = "not-a-number"
    result = preprocess(frame)
    assert result.rejection_counts["missing_critical_value"] == 1
    assert result.processed_rows == 1


@pytest.mark.parametrize("bad_target", ["(min) 0", "(min) -5", "unknown", None])
def test_invalid_targets_are_rejected(raw_frame, bad_target):
    frame = raw_frame.copy()
    frame["Time_taken(min)"] = frame["Time_taken(min)"].astype(object)
    frame.loc[0, "Time_taken(min)"] = bad_target
    result = preprocess(frame)
    assert result.rejection_counts["invalid_target"] == 1
    assert result.processed_rows == 1


def test_zero_distance_rows_are_rejected(raw_frame):
    frame = raw_frame.copy()
    frame.loc[0, "Delivery_location_latitude"] = frame.loc[0, "Restaurant_latitude"]
    frame.loc[0, "Delivery_location_longitude"] = frame.loc[0, "Restaurant_longitude"]
    result = preprocess(frame)
    assert result.rejection_counts["invalid_distance"] == 1
    assert result.processed_rows == 1


def test_exact_duplicate_rows_keep_the_first_occurrence(raw_frame):
    frame = pd.concat([raw_frame, raw_frame.iloc[[0]]], ignore_index=True)
    result = preprocess(frame)
    assert result.rejection_counts["exact_duplicate_rows"] == 1
    assert result.processed_rows == 2


def test_conflicting_duplicate_ids_are_all_rejected(raw_frame):
    conflicting = raw_frame.iloc[[0]].copy()
    conflicting["Time_taken(min)"] = "(min) 99"
    frame = pd.concat([raw_frame, conflicting], ignore_index=True)
    result = preprocess(frame)
    assert result.rejection_counts["duplicate_id_conflict"] == 2
    assert result.processed_rows == 1
    assert result.processed["delivery_id"].tolist() == ["0xA002"]


def test_distance_matches_a_direct_haversine_computation(raw_frame):
    from src.distance import haversine_km

    result = preprocess(raw_frame)
    expected = haversine_km(12.913041, 77.683237, 13.043041, 77.813237)
    assert result.processed.loc[0, "distance_km"] == pytest.approx(expected, rel=1e-12)


def test_processed_values_are_all_finite_and_positive(raw_frame):
    result = preprocess(raw_frame)
    for column in ("distance_km", "delivery_time_min"):
        values = result.processed[column].to_numpy(dtype="float64")
        assert np.all(np.isfinite(values))
        assert np.all(values > 0)


def test_written_csv_has_no_index_column_and_a_stable_hash(raw_frame, tmp_path):
    result = preprocess(raw_frame)
    path = tmp_path / "processed.csv"
    digest = write_processed_csv(result.processed, path)

    reloaded = pd.read_csv(path)
    assert list(reloaded.columns) == list(PROCESSED_COLUMNS)
    assert digest == sha256_of_file(path)
    assert len(digest) == 64


def test_quality_report_contains_the_required_keys(raw_frame, tmp_path):
    result = preprocess(raw_frame)
    report = build_quality_report(result, "raw.json", "a" * 64, "b" * 64)
    path = tmp_path / "report.json"
    write_quality_report(report, path)

    with open(path, encoding="utf-8") as handle:
        written = json.load(handle)

    for key in (
        "source_url",
        "source_filename",
        "source_sha256",
        "processed_sha256",
        "source_rows",
        "processed_rows",
        "rejected_rows",
        "rejection_counts",
        "created_at_utc",
        "pipeline_version",
    ):
        assert key in written
    assert written["processed_rows"] == 2


def test_load_raw_dataframe_reads_json_and_csv(tmp_path, raw_frame):
    json_path = tmp_path / "raw.json"
    json_path.write_text(raw_frame.to_json(orient="records"), encoding="utf-8")
    assert len(load_raw_dataframe(json_path)) == 2

    csv_path = tmp_path / "raw.csv"
    raw_frame.to_csv(csv_path, index=False)
    assert len(load_raw_dataframe(csv_path)) == 2


def test_load_raw_dataframe_reads_a_zip_archive(tmp_path, raw_frame):
    import zipfile

    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as handle:
        handle.writestr("delivery.json", raw_frame.to_json(orient="records"))

    frame = load_raw_dataframe(archive)
    assert len(frame) == 2
    # The archive itself is unchanged by reading it.
    assert zipfile.ZipFile(archive).namelist() == ["delivery.json"]


def test_zip_and_extracted_file_produce_identical_processed_rows(tmp_path, raw_frame):
    import zipfile

    extracted = tmp_path / "delivery.json"
    extracted.write_text(raw_frame.to_json(orient="records"), encoding="utf-8")
    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as handle:
        handle.write(extracted, arcname="delivery.json")

    from_file = preprocess(load_raw_dataframe(extracted)).processed
    from_zip = preprocess(load_raw_dataframe(archive)).processed
    pd.testing.assert_frame_equal(from_file, from_zip)


def test_zip_with_several_data_files_is_rejected(tmp_path, raw_frame):
    import zipfile

    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("a.json", raw_frame.to_json(orient="records"))
        handle.writestr("b.json", raw_frame.to_json(orient="records"))

    with pytest.raises(SchemaError) as excinfo:
        load_raw_dataframe(archive)
    assert "exactly one data file" in str(excinfo.value)


def test_corrupt_zip_is_reported_clearly(tmp_path):
    archive = tmp_path / "archive.zip"
    archive.write_bytes(b"definitely not a zip archive")
    with pytest.raises(SchemaError):
        load_raw_dataframe(archive)


def test_load_raw_dataframe_rejects_unknown_file_type(tmp_path):
    path = tmp_path / "raw.xlsx"
    path.write_bytes(b"not really a spreadsheet")
    with pytest.raises(SchemaError):
        load_raw_dataframe(path)


def test_load_raw_dataframe_reports_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw_dataframe(tmp_path / "absent.csv")
