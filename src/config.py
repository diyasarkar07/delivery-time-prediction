"""Central configuration for the Delivery Time Prediction System (DTPS).

Every path is resolved relative to the repository root so the project keeps
working after it is copied to another machine.  Values may be overridden with
environment variables (SRS Section 11).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]


def _path_from_env(var: str, default_relative: str) -> Path:
    """Return a configured path, resolving relative values against the root."""
    raw = os.environ.get(var, default_relative)
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate)


RAW_DATA_DIR: Path = _path_from_env("RAW_DATA_DIR", "data/raw")
PROCESSED_DATA_PATH: Path = _path_from_env(
    "PROCESSED_DATA_PATH", "data/processed/deliveries_clean.csv"
)
MODEL_PATH: Path = _path_from_env(
    "MODEL_PATH", "models/delivery_time_linear_regression.joblib"
)
MODEL_METADATA_PATH: Path = _path_from_env(
    "MODEL_METADATA_PATH", "models/model_metadata.json"
)
DATA_QUALITY_PATH: Path = _path_from_env(
    "DATA_QUALITY_PATH", "reports/data_quality_report.json"
)
MODEL_METRICS_PATH: Path = _path_from_env(
    "MODEL_METRICS_PATH", "reports/model_metrics.json"
)
DB_PATH: Path = _path_from_env("DB_PATH", "data/app/delivery_time.db")

# --------------------------------------------------------------------------
# Application behaviour
# --------------------------------------------------------------------------
APP_ENV: str = os.environ.get("APP_ENV", "local").strip().lower()
LOG_LEVEL: str = os.environ.get("LOG_LEVEL", "INFO").strip().upper()

HARD_MAX_DISTANCE_KM: float = float(os.environ.get("HARD_MAX_DISTANCE_KM", "100.0"))
HARD_MIN_DISTANCE_KM: float = 0.0  # strictly greater than zero is required

# --------------------------------------------------------------------------
# Analytical constants (SRS Sections 5 and 6)
# --------------------------------------------------------------------------
EARTH_RADIUS_KM: float = 6371.0088
FEATURE_NAME: str = "distance_km"
TARGET_NAME: str = "delivery_time_min"
TEST_SIZE: float = 0.20
RANDOM_STATE: int = 42
PIPELINE_VERSION: str = "prep-v1"

PROCESSED_COLUMNS: tuple[str, ...] = (
    "delivery_id",
    "source_row_number",
    "restaurant_latitude",
    "restaurant_longitude",
    "delivery_latitude",
    "delivery_longitude",
    "distance_km",
    "delivery_time_min",
)

CRITICAL_RAW_COLUMNS: tuple[str, ...] = (
    "ID",
    "Restaurant_latitude",
    "Restaurant_longitude",
    "Delivery_location_latitude",
    "Delivery_location_longitude",
)

TARGET_ALIASES: tuple[str, ...] = ("Time_taken (min)", "Time_taken(min)")

# --------------------------------------------------------------------------
# Dataset provenance (SRS Section 4.1 / Section 20)
# --------------------------------------------------------------------------
DATASET_TITLE: str = "India Food Delivery Time Prediction"
DATASET_SOURCE_URL: str = (
    "https://www.kaggle.com/datasets/changlechangsu/"
    "india-food-delivery-time-prediction"
)
DATASET_LICENSE_NOTE: str = "Kaggle listing states an MIT licence for this dataset."

# Canonical user-facing messages (SRS Section 12.1)
MSG_DISTANCE_NOT_POSITIVE = "Enter a delivery distance greater than 0 km."
MSG_DISTANCE_TOO_LARGE = "Distance must be 100 km or less for this academic model."
MSG_EXTRAPOLATION = (
    "This distance is outside the range seen during training. "
    "The estimate is an extrapolation and may be less reliable."
)
MSG_ARTIFACTS_UNAVAILABLE = (
    "The prediction model is unavailable because required artifacts "
    "failed an integrity check."
)
MSG_HISTORY_NOT_SAVED = "Prediction generated, but this session could not save it to history."


def configure_logging() -> None:
    """Initialise Python logging to stdout (SRS 7.1 step 3)."""
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        force=False,
    )


def ensure_runtime_dirs() -> None:
    """Create directories the runtime writes into (database, reports)."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_QUALITY_PATH.parent.mkdir(parents=True, exist_ok=True)
