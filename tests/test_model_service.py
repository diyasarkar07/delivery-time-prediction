"""Tests for training behaviour and the runtime model service (SRS 6, 7.2)."""

from __future__ import annotations

import json
import math

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from src import config
from src.model_service import (
    ABOVE_TRAINING_RANGE,
    BELOW_TRAINING_RANGE,
    IN_RANGE,
    ModelOutputError,
    ModelService,
    ModelUnavailableError,
    classify_range,
    load_metadata,

)

@pytest.fixture(scope="module")
def trained_artifacts():
    """The real artifacts produced by scripts/train_model.py."""
    if not (config.MODEL_PATH.exists() and config.MODEL_METADATA_PATH.exists()):
        pytest.skip("Model artifacts not built; run scripts/train_model.py first.")
    return ModelService.load()

def test_training_uses_exactly_one_feature_and_a_reproducible_split():
    frame = pd.read_csv(config.PROCESSED_DATA_PATH)
    X = frame[[config.FEATURE_NAME]]
    y = frame[config.TARGET_NAME]

    assert X.shape[1] == 1

    X_train_a, X_test_a, _, _ = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, shuffle=True
    )
    X_train_b, X_test_b, _, _ = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, shuffle=True
    )

    # Reproducible membership with random_state=42.
    assert list(X_train_a.index) == list(X_train_b.index)
    assert list(X_test_a.index) == list(X_test_b.index)
    # 80 / 20 split.
    assert len(X_test_a) == pytest.approx(len(frame) * 0.2, rel=0.01)
    assert len(X_train_a) + len(X_test_a) == len(frame)

def test_training_produces_a_fitted_model_and_finite_metrics():
    frame = pd.read_csv(config.PROCESSED_DATA_PATH).head(2000)
    X = frame[[config.FEATURE_NAME]]
    y = frame[config.TARGET_NAME]
    model = LinearRegression(fit_intercept=True).fit(X, y)

    assert hasattr(model, "coef_") and hasattr(model, "intercept_")
    assert math.isfinite(float(model.coef_[0]))
    assert math.isfinite(float(model.intercept_))

def test_saved_artifact_reloads_and_reproduces_predictions(tmp_path):
    frame = pd.read_csv(config.PROCESSED_DATA_PATH).head(2000)
    X = frame[[config.FEATURE_NAME]]
    y = frame[config.TARGET_NAME]
    model = LinearRegression().fit(X, y)

    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    reloaded = joblib.load(path)

    np.testing.assert_allclose(model.predict(X.head(50)), reloaded.predict(X.head(50)))

def test_metadata_contains_every_contracted_key(trained_artifacts):
    metadata = trained_artifacts.metadata
    for key in (
        "model_version",
        "model_type",
        "feature_name",
        "target_name",
        "trained_at_utc",
        "coefficient",
        "intercept",
        "r2",
        "mae_min",
        "mse_min2",
        "rmse_min",
        "processed_sha256",
        "source_sha256",
        "source_rows",
        "processed_rows",
        "train_rows",
        "test_rows",
        "test_size",
        "random_state",
        "train_distance_min_km",
        "train_distance_max_km",
        "python_version",
        "pandas_version",
        "numpy_version",
        "sklearn_version",
    ):
        assert key in metadata, f"metadata missing '{key}'"

    assert metadata["model_type"] == "LinearRegression"
    assert metadata["feature_name"] == config.FEATURE_NAME
    assert metadata["target_name"] == config.TARGET_NAME
    assert metadata["random_state"] == 42
    assert metadata["test_size"] == pytest.approx(0.20)
    assert metadata["model_version"].startswith("LR1-")
    assert metadata["model_version"].endswith("-rs42")

def test_metrics_are_finite_and_report_the_held_out_test_set(trained_artifacts):
    metadata = trained_artifacts.metadata
    for key in ("r2", "mae_min", "mse_min2", "rmse_min"):
        assert math.isfinite(float(metadata[key]))
    assert float(metadata["mae_min"]) > 0
    assert float(metadata["rmse_min"]) == pytest.approx(
        math.sqrt(float(metadata["mse_min2"])), rel=1e-9
    )
    assert int(metadata["train_rows"]) + int(metadata["test_rows"]) == int(
        metadata["processed_rows"]
    )

def test_metrics_report_file_agrees_with_model_metadata(trained_artifacts):
    with open(config.MODEL_METRICS_PATH, encoding="utf-8") as handle:
        metrics = json.load(handle)
    metadata = trained_artifacts.metadata
    for key in ("r2", "mae_min", "mse_min2", "rmse_min", "train_rows", "test_rows"):
        assert metrics[key] == pytest.approx(metadata[key])
    assert metrics["model_version"] == metadata["model_version"]

def test_prediction_returns_a_positive_finite_scalar(trained_artifacts):
    result = trained_artifacts.predict(12.5)
    assert isinstance(result.predicted_time_min, float)
    assert math.isfinite(result.predicted_time_min)
    assert result.predicted_time_min > 0
    assert result.predicted_time_rounded_min == round(result.predicted_time_min)
    assert result.model_version == trained_artifacts.model_version

def test_prediction_matches_the_published_equation(trained_artifacts):
    distance = 8.0
    expected = trained_artifacts.intercept + trained_artifacts.coefficient * distance
    result = trained_artifacts.predict(distance)
    assert result.predicted_time_min == pytest.approx(expected, rel=1e-9)

def test_scalar_input_is_shaped_to_a_single_row(trained_artifacts):
    frame = ModelService._as_feature_frame([7.5])
    assert frame.shape == (1, 1)
    assert list(frame.columns) == [config.FEATURE_NAME]

def test_range_classification_covers_all_three_states(trained_artifacts):
    minimum, maximum = trained_artifacts.training_range_km
    assert trained_artifacts.predict(minimum + 0.5).range_status == IN_RANGE
    assert trained_artifacts.predict(minimum / 2).range_status == BELOW_TRAINING_RANGE
    assert trained_artifacts.predict(maximum + 5).range_status == ABOVE_TRAINING_RANGE

def test_classify_range_uses_metadata_bounds(model_metadata_stub):
    assert classify_range(0.5, model_metadata_stub) == BELOW_TRAINING_RANGE
    assert classify_range(1.0, model_metadata_stub) == IN_RANGE
    assert classify_range(21.0, model_metadata_stub) == IN_RANGE
    assert classify_range(30.0, model_metadata_stub) == ABOVE_TRAINING_RANGE

def test_non_positive_model_output_is_rejected(model_metadata_stub):
    class NegativeModel:
        def predict(self, X):
            return np.full(len(X), -3.0)

    service = ModelService(NegativeModel(), model_metadata_stub)
    with pytest.raises(ModelOutputError):
        service.predict(5.0)

def test_non_finite_model_output_is_rejected(model_metadata_stub):
    class NanModel:
        def predict(self, X):
            return np.full(len(X), np.nan)

    service = ModelService(NanModel(), model_metadata_stub)
    with pytest.raises(ModelOutputError):
        service.predict(5.0)

def test_equation_text_uses_the_trained_parameters(trained_artifacts):
    text = trained_artifacts.equation_text()
    assert f"{trained_artifacts.coefficient:.4f}" in text
    assert f"{trained_artifacts.intercept:.4f}" in text

def test_missing_metadata_raises_model_unavailable(tmp_path):
    with pytest.raises(ModelUnavailableError):
        load_metadata(tmp_path / "absent.json")

def test_incomplete_metadata_raises_model_unavailable(tmp_path):
    path = tmp_path / "model_metadata.json"
    path.write_text(json.dumps({"model_version": "x"}), encoding="utf-8")
    with pytest.raises(ModelUnavailableError):
        load_metadata(path)

def test_predict_many_returns_one_value_per_distance(trained_artifacts):
    values = trained_artifacts.predict_many([2.0, 4.0, 6.0])
    assert values.shape == (3,)
    assert np.all(np.isfinite(values))
