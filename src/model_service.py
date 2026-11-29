"""Model loading, integrity checking and prediction (SRS Sections 6-7)."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.data_processing import sha256_of_file
from src.validators import validate_metadata_dict

LOGGER = logging.getLogger("dtps.model_service")

IN_RANGE = "IN_RANGE"
BELOW_TRAINING_RANGE = "BELOW_TRAINING_RANGE"
ABOVE_TRAINING_RANGE = "ABOVE_TRAINING_RANGE"


class ModelUnavailableError(RuntimeError):
    """Raised when the model or its metadata cannot be trusted or loaded."""


class ModelOutputError(RuntimeError):
    """Raised when the fitted model returns a non-finite or non-positive value."""


@dataclass(frozen=True)
class PredictionResult:
    """A single validated prediction plus the context needed to display it."""

    distance_km: float
    predicted_time_min: float
    predicted_time_rounded_min: int
    range_status: str
    model_version: str
    coefficient: float
    intercept: float

    @property
    def is_extrapolation(self) -> bool:
        return self.range_status != IN_RANGE


def load_metadata(path: str | Path | None = None) -> dict:
    """Load and validate model metadata JSON."""
    path = Path(path) if path is not None else config.MODEL_METADATA_PATH
    try:
        with open(path, "r", encoding="utf-8") as handle:
            metadata = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelUnavailableError(config.MSG_ARTIFACTS_UNAVAILABLE) from exc

    problems = validate_metadata_dict(metadata)
    if problems:
        LOGGER.error("Model metadata invalid: %s", "; ".join(problems))
        raise ModelUnavailableError(config.MSG_ARTIFACTS_UNAVAILABLE)
    return metadata


def verify_processed_hash(
    metadata: dict, processed_path: str | Path | None = None
) -> bool:
    """Compare the processed CSV hash with the hash recorded at training time."""
    path = Path(processed_path) if processed_path is not None else config.PROCESSED_DATA_PATH
    if not path.exists():
        return False
    return sha256_of_file(path) == str(metadata.get("processed_sha256", ""))


def load_model(path: str | Path | None = None):
    """Deserialize the fitted LinearRegression artifact."""
    path = Path(path) if path is not None else config.MODEL_PATH
    try:
        return joblib.load(path)
    except Exception as exc:  # joblib raises a broad set of errors
        LOGGER.error("Model artifact could not be loaded: %s", exc)
        raise ModelUnavailableError(config.MSG_ARTIFACTS_UNAVAILABLE) from exc


def classify_range(distance_km: float, metadata: dict) -> str:
    """Classify a distance against the training-data range (SRS 7.2 step 4)."""
    minimum = float(metadata["train_distance_min_km"])
    maximum = float(metadata["train_distance_max_km"])
    if distance_km < minimum:
        return BELOW_TRAINING_RANGE
    if distance_km > maximum:
        return ABOVE_TRAINING_RANGE
    return IN_RANGE


class ModelService:
    """Serves predictions from the serialized model; never refits at runtime."""

    def __init__(self, model, metadata: dict) -> None:
        self._model = model
        self._metadata = dict(metadata)

    @classmethod
    def load(
        cls,
        model_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
        processed_path: str | Path | None = None,
        verify_hash: bool = True,
    ) -> "ModelService":
        """Load artifacts and run the startup integrity check (SRS 7.1 step 8)."""
        metadata = load_metadata(metadata_path)
        if verify_hash and not verify_processed_hash(metadata, processed_path):
            LOGGER.error(
                "Processed dataset hash does not match model metadata "
                "processed_sha256; refusing to serve predictions."
            )
            raise ModelUnavailableError(config.MSG_ARTIFACTS_UNAVAILABLE)
        model = load_model(model_path)
        return cls(model, metadata)

    # -- accessors ---------------------------------------------------------
    @property
    def metadata(self) -> dict:
        return dict(self._metadata)

    @property
    def model_version(self) -> str:
        return str(self._metadata["model_version"])

    @property
    def coefficient(self) -> float:
        return float(self._metadata["coefficient"])

    @property
    def intercept(self) -> float:
        return float(self._metadata["intercept"])

    @property
    def training_range_km(self) -> tuple[float, float]:
        return (
            float(self._metadata["train_distance_min_km"]),
            float(self._metadata["train_distance_max_km"]),
        )

    @property
    def estimator(self):
        return self._model

    # -- prediction --------------------------------------------------------
    @staticmethod
    def _as_feature_frame(values) -> pd.DataFrame:
        """Shape distances into the single-column frame the model expects."""
        array = np.asarray(values, dtype="float64").reshape(-1, 1)
        return pd.DataFrame(array, columns=[config.FEATURE_NAME])

    def predict(self, distance_km: float) -> PredictionResult:
        """Predict delivery time in minutes for one validated distance."""
        value = float(distance_km)
        features = self._as_feature_frame([value])  # shape (1, 1)
        raw = float(np.asarray(self._model.predict(features)).ravel()[0])

        if not math.isfinite(raw) or raw <= 0.0:
            raise ModelOutputError(
                "The model produced an invalid delivery-time value for this input."
            )

        return PredictionResult(
            distance_km=value,
            predicted_time_min=raw,
            predicted_time_rounded_min=int(round(raw)),
            range_status=classify_range(value, self._metadata),
            model_version=self.model_version,
            coefficient=self.coefficient,
            intercept=self.intercept,
        )

    def predict_many(self, distances) -> np.ndarray:
        """Predict for an array of distances (used by diagnostic charts)."""
        features = self._as_feature_frame(distances)
        return np.asarray(self._model.predict(features), dtype="float64")

    def equation_text(self, decimals: int = 4) -> str:
        """Human-readable fitted equation from the current metadata."""
        return (
            f"predicted_delivery_time_min = {self.intercept:.{decimals}f} "
            f"+ {self.coefficient:.{decimals}f} x distance_km"
        )
