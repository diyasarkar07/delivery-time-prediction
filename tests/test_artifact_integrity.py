"""Tests that runtime artifacts agree with one another (SRS AC-05, NFR-03)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src import config
from src.data_processing import sha256_of_file
from src.model_service import ModelService, ModelUnavailableError, verify_processed_hash
from src.validators import validate_required_artifacts


@pytest.fixture(scope="module")
def metadata() -> dict:
    if not config.MODEL_METADATA_PATH.exists():
        pytest.skip("Artifacts not built; run the prepare/train scripts first.")
    with open(config.MODEL_METADATA_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def test_every_required_artifact_is_present_and_valid():
    assert validate_required_artifacts() == []


def test_processed_csv_hash_matches_model_metadata(metadata):
    assert sha256_of_file(config.PROCESSED_DATA_PATH) == metadata["processed_sha256"]
    assert verify_processed_hash(metadata) is True


def test_model_version_is_derived_from_the_processed_hash(metadata):
    assert metadata["model_version"] == f"LR1-{metadata['processed_sha256'][:8]}-rs42"


def test_processed_csv_has_exactly_the_canonical_columns():
    frame = pd.read_csv(config.PROCESSED_DATA_PATH)
    assert list(frame.columns) == list(config.PROCESSED_COLUMNS)


def test_processed_row_count_matches_metadata_and_quality_report(metadata):
    frame = pd.read_csv(config.PROCESSED_DATA_PATH)
    with open(config.DATA_QUALITY_PATH, encoding="utf-8") as handle:
        quality = json.load(handle)
    assert len(frame) == int(metadata["processed_rows"])
    assert len(frame) == int(quality["processed_rows"])
    assert quality["source_rows"] == quality["processed_rows"] + quality["rejected_rows"]


def test_source_hash_is_inherited_from_the_quality_report(metadata):
    with open(config.DATA_QUALITY_PATH, encoding="utf-8") as handle:
        quality = json.load(handle)
    assert metadata["source_sha256"] == quality["source_sha256"]


def test_a_mismatched_processed_file_blocks_the_model_service(tmp_path, metadata):
    tampered = tmp_path / "deliveries_clean.csv"
    frame = pd.read_csv(config.PROCESSED_DATA_PATH).head(10)
    frame.to_csv(tampered, index=False)

    assert verify_processed_hash(metadata, tampered) is False
    with pytest.raises(ModelUnavailableError):
        ModelService.load(processed_path=tampered)


def test_training_range_is_consistent_with_the_processed_data(metadata):
    frame = pd.read_csv(config.PROCESSED_DATA_PATH)
    assert float(metadata["train_distance_min_km"]) >= float(frame["distance_km"].min())
    assert float(metadata["train_distance_max_km"]) <= float(frame["distance_km"].max())
