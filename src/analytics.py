"""Descriptive statistics and chart-ready data (SRS Sections 8.3-8.6)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


@dataclass(frozen=True)
class DatasetSummary:
    """Descriptive statistics computed from the processed dataset."""

    row_count: int
    distance_mean: float
    distance_median: float
    distance_min: float
    distance_max: float
    time_mean: float
    time_median: float
    time_min: float
    time_max: float
    pearson_correlation: float


def load_processed_dataset(path=None) -> pd.DataFrame:
    """Read the processed CSV with the canonical column order."""
    source = path if path is not None else config.PROCESSED_DATA_PATH
    frame = pd.read_csv(source)
    missing = [c for c in config.PROCESSED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(
            "Processed dataset is missing canonical column(s): " + ", ".join(missing)
        )
    return frame.loc[:, list(config.PROCESSED_COLUMNS)]


def summarize(frame: pd.DataFrame) -> DatasetSummary:
    """Compute the dashboard's descriptive metrics from real data."""
    distance = frame[config.FEATURE_NAME].astype("float64")
    time = frame[config.TARGET_NAME].astype("float64")
    return DatasetSummary(
        row_count=int(len(frame)),
        distance_mean=float(distance.mean()),
        distance_median=float(distance.median()),
        distance_min=float(distance.min()),
        distance_max=float(distance.max()),
        time_mean=float(time.mean()),
        time_median=float(time.median()),
        time_min=float(time.min()),
        time_max=float(time.max()),
        pearson_correlation=float(distance.corr(time)),
    )


def regression_line(
    frame: pd.DataFrame, coefficient: float, intercept: float, points: int = 100
) -> pd.DataFrame:
    """Points of the fitted line across the observed distance range.

    The line uses the loaded model's coefficient/intercept; it is never a
    separately fitted chart trendline (SRS DASH-03).
    """
    distance = frame[config.FEATURE_NAME].astype("float64")
    xs = np.linspace(float(distance.min()), float(distance.max()), int(points))
    ys = intercept + coefficient * xs
    return pd.DataFrame({config.FEATURE_NAME: xs, "fitted_time_min": ys})


def recreate_test_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Recreate the held-out test split deterministically (SRS REG-04).

    Uses exactly the split rules of the training run (80/20, shuffle=True,
    random_state=42) so diagnostics describe the same held-out rows.  No model
    is refitted here.
    """
    X = frame[[config.FEATURE_NAME]]
    y = frame[config.TARGET_NAME]
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        shuffle=True,
    )
    return X_test, y_test


def test_diagnostics(frame: pd.DataFrame, service) -> pd.DataFrame:
    """Return actual/predicted/residual rows for the held-out test set."""
    X_test, y_test = recreate_test_split(frame)
    predicted = service.predict_many(X_test[config.FEATURE_NAME].to_numpy())
    actual = y_test.to_numpy(dtype="float64")
    return pd.DataFrame(
        {
            config.FEATURE_NAME: X_test[config.FEATURE_NAME].to_numpy(dtype="float64"),
            "actual_time_min": actual,
            "predicted_time_min": predicted,
            "residual_min": actual - predicted,
        }
    )


def sample_for_plot(frame: pd.DataFrame, max_points: int = 5000) -> pd.DataFrame:
    """Down-sample deterministically for responsive scatter rendering."""
    if len(frame) <= max_points:
        return frame
    return frame.sample(n=max_points, random_state=config.RANDOM_STATE).sort_values(
        config.FEATURE_NAME
    )
