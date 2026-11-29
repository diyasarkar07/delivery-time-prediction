"""Shared pytest fixtures and path setup for the DTPS test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def raw_frame() -> pd.DataFrame:
    """A small synthetic raw frame using the published source schema."""
    return pd.DataFrame(
        [
            {
                "ID": " 0xA001 ",
                "Restaurant_latitude": 12.913041,
                "Restaurant_longitude": 77.683237,
                "Delivery_location_latitude": 13.043041,
                "Delivery_location_longitude": 77.813237,
                "Time_taken(min)": "(min) 33",
            },
            {
                "ID": "0xA002",
                "Restaurant_latitude": 22.745049,
                "Restaurant_longitude": 75.892471,
                "Delivery_location_latitude": 22.765049,
                "Delivery_location_longitude": 75.912471,
                "Time_taken(min)": "(min) 24",
            },
        ]
    )


@pytest.fixture
def temp_db(tmp_path) -> Path:
    """Path to an isolated SQLite database file for a single test."""
    return tmp_path / "test_delivery_time.db"


@pytest.fixture
def model_metadata_stub() -> dict:
    """Minimal but complete model metadata for database tests."""
    return {
        "model_version": "LR1-testhash-rs42",
        "trained_at_utc": "2026-08-23T00:00:00+00:00",
        "model_type": "LinearRegression",
        "feature_name": "distance_km",
        "target_name": "delivery_time_min",
        "processed_sha256": "a" * 64,
        "source_sha256": "b" * 64,
        "processed_rows": 100,
        "train_rows": 80,
        "test_rows": 20,
        "coefficient": 0.5,
        "intercept": 20.0,
        "r2": 0.1,
        "mae_min": 7.0,
        "mse_min2": 77.0,
        "rmse_min": 8.8,
        "train_distance_min_km": 1.0,
        "train_distance_max_km": 21.0,
        "random_state": 42,
        "test_size": 0.2,
    }
