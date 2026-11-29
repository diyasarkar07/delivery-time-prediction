"""User-input and artifact validation (SRS Sections 7.2, 12 and PRD-02)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from src import config


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating a user-supplied distance."""

    is_valid: bool
    value: float | None = None
    message: str = ""


def validate_distance(raw_value) -> ValidationResult:
    """Validate a delivery distance in kilometres.

    Accepts a value that is numeric, finite, strictly greater than 0 and no
    greater than ``HARD_MAX_DISTANCE_KM`` (100.0 km).  Blank, non-numeric,
    NaN/Inf, zero, negative and oversized values are rejected with the
    canonical messages from SRS Section 12.1.
    """
    if raw_value is None:
        return ValidationResult(False, None, config.MSG_DISTANCE_NOT_POSITIVE)

    if isinstance(raw_value, bool):
        return ValidationResult(False, None, "Enter a numeric delivery distance in km.")

    if isinstance(raw_value, str):
        text = raw_value.strip()
        if not text:
            return ValidationResult(False, None, config.MSG_DISTANCE_NOT_POSITIVE)
        try:
            value = float(text)
        except ValueError:
            return ValidationResult(
                False, None, "Enter a numeric delivery distance in km."
            )
    else:
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            return ValidationResult(
                False, None, "Enter a numeric delivery distance in km."
            )

    if math.isnan(value) or math.isinf(value):
        return ValidationResult(False, None, "Enter a finite delivery distance in km.")

    if value <= config.HARD_MIN_DISTANCE_KM:
        return ValidationResult(False, None, config.MSG_DISTANCE_NOT_POSITIVE)

    if value > config.HARD_MAX_DISTANCE_KM:
        return ValidationResult(False, None, config.MSG_DISTANCE_TOO_LARGE)

    return ValidationResult(True, value, "")


REQUIRED_METADATA_KEYS = (
    "model_version",
    "model_type",
    "feature_name",
    "target_name",
    "coefficient",
    "intercept",
    "r2",
    "mae_min",
    "mse_min2",
    "rmse_min",
    "processed_sha256",
    "processed_rows",
    "train_rows",
    "test_rows",
    "train_distance_min_km",
    "train_distance_max_km",
    "random_state",
    "test_size",
)


def validate_metadata_dict(metadata: dict) -> list[str]:
    """Return a list of problems found in a model-metadata dictionary."""
    problems: list[str] = []
    for key in REQUIRED_METADATA_KEYS:
        if key not in metadata:
            problems.append(f"model_metadata.json is missing required key '{key}'.")
    if metadata.get("feature_name") not in (None, config.FEATURE_NAME):
        problems.append(
            f"Model feature must be '{config.FEATURE_NAME}', "
            f"found '{metadata.get('feature_name')}'."
        )
    if metadata.get("target_name") not in (None, config.TARGET_NAME):
        problems.append(
            f"Model target must be '{config.TARGET_NAME}', "
            f"found '{metadata.get('target_name')}'."
        )
    return problems


def validate_required_artifacts() -> list[str]:
    """Check that every runtime artifact exists and is readable (SRS 7.1)."""
    problems: list[str] = []
    required: dict[str, Path] = {
        "Processed dataset": config.PROCESSED_DATA_PATH,
        "Model artifact": config.MODEL_PATH,
        "Model metadata": config.MODEL_METADATA_PATH,
        "Data-quality report": config.DATA_QUALITY_PATH,
    }
    for label, path in required.items():
        if not path.exists():
            problems.append(f"{label} is missing: {path.relative_to(config.PROJECT_ROOT) if path.is_relative_to(config.PROJECT_ROOT) else path}")
        elif not path.is_file():
            problems.append(f"{label} is not a readable file.")

    if not problems:
        try:
            with open(config.MODEL_METADATA_PATH, "r", encoding="utf-8") as handle:
                metadata = json.load(handle)
        except (OSError, json.JSONDecodeError):
            problems.append("Model metadata could not be read as JSON.")
        else:
            problems.extend(validate_metadata_dict(metadata))
    return problems
