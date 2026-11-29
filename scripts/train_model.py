"""CLI: train, evaluate and serialize the DTPS linear regression model.

Usage:
    python scripts/train_model.py --data data/processed/deliveries_clean.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402

from src import config  # noqa: E402
from src.data_processing import sha256_of_file  # noqa: E402

LOGGER = logging.getLogger("dtps.train_model")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the one-feature delivery-time linear regression model."
    )
    parser.add_argument(
        "--data",
        default=str(config.PROCESSED_DATA_PATH),
        help="Processed CSV produced by scripts/prepare_data.py.",
    )
    parser.add_argument("--model-out", default=str(config.MODEL_PATH))
    parser.add_argument("--metadata-out", default=str(config.MODEL_METADATA_PATH))
    parser.add_argument("--metrics-out", default=str(config.MODEL_METRICS_PATH))
    parser.add_argument("--quality-report", default=str(config.DATA_QUALITY_PATH))
    return parser.parse_args(argv)


def load_training_frame(path: str | Path) -> pd.DataFrame:
    """Load the processed CSV and validate the training contract (SRS 6.2.1)."""
    frame = pd.read_csv(path)
    for column in (config.FEATURE_NAME, config.TARGET_NAME):
        if column not in frame.columns:
            raise ValueError(f"Processed CSV is missing required column '{column}'.")
        values = frame[column].to_numpy(dtype="float64", na_value=np.nan)
        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"Column '{column}' contains missing or non-finite values; "
                "re-run scripts/prepare_data.py."
            )
    return frame


def main(argv: list[str] | None = None) -> int:
    config.configure_logging()
    args = parse_args(argv)
    data_path = Path(args.data)

    try:
        frame = load_training_frame(data_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    # Step 2 - exactly one feature and one target.
    X = frame[[config.FEATURE_NAME]]
    y = frame[config.TARGET_NAME]

    # Step 3 - mandatory deterministic split.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        shuffle=True,
    )

    # Steps 4-5 - fit on training data only, predict the held-out test set.
    model = LinearRegression(fit_intercept=True)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Step 6 - held-out metrics.
    r2 = float(r2_score(y_test, y_pred))
    mae = float(mean_absolute_error(y_test, y_pred))
    mse = float(mean_squared_error(y_test, y_pred))
    rmse = float(np.sqrt(mse))

    coefficient = float(model.coef_[0])
    intercept = float(model.intercept_)

    # Step 7 - training range used for extrapolation classification.
    train_min = float(X_train[config.FEATURE_NAME].min())
    train_max = float(X_train[config.FEATURE_NAME].max())

    processed_sha256 = sha256_of_file(data_path)
    model_version = f"LR1-{processed_sha256[:8]}-rs{config.RANDOM_STATE}"

    source_sha256 = ""
    source_rows = 0
    quality_path = Path(args.quality_report)
    if quality_path.exists():
        with open(quality_path, "r", encoding="utf-8") as handle:
            quality = json.load(handle)
        source_sha256 = str(quality.get("source_sha256", ""))
        source_rows = int(quality.get("source_rows", 0))
    else:
        LOGGER.warning(
            "Data-quality report %s not found; source hash/rows will be empty.",
            quality_path,
        )

    # Step 8 - serialize the fitted estimator.
    model_path = Path(args.model_out)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    # Step 10 - load-back consistency check before declaring success.
    reloaded = joblib.load(model_path)
    sample = X_test.head(20) if len(X_test) >= 20 else X_test
    in_memory = model.predict(sample)
    from_disk = reloaded.predict(sample)
    if not np.allclose(in_memory, from_disk, rtol=0.0, atol=1e-9):
        print(
            "ERROR: load-back validation failed; saved model does not reproduce "
            "in-memory predictions.",
            file=sys.stderr,
        )
        return 5

    metadata = {
        "model_version": model_version,
        "model_type": "LinearRegression",
        "feature_name": config.FEATURE_NAME,
        "target_name": config.TARGET_NAME,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "coefficient": coefficient,
        "intercept": intercept,
        "r2": r2,
        "mae_min": mae,
        "mse_min2": mse,
        "rmse_min": rmse,
        "processed_sha256": processed_sha256,
        "source_sha256": source_sha256,
        "source_rows": source_rows,
        "processed_rows": int(len(frame)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_size": config.TEST_SIZE,
        "random_state": config.RANDOM_STATE,
        "train_distance_min_km": train_min,
        "train_distance_max_km": train_max,
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "sklearn_version": sklearn.__version__,
    }

    metadata_path = Path(args.metadata_out)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
        handle.write("\n")

    metrics = {
        "model_version": model_version,
        "evaluated_on": "held-out test set",
        "r2": r2,
        "mae_min": mae,
        "mse_min2": mse,
        "rmse_min": rmse,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_size": config.TEST_SIZE,
        "random_state": config.RANDOM_STATE,
        "generated_at_utc": metadata["trained_at_utc"],
    }
    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
        handle.write("\n")

    print("DTPS model training complete")
    print(f"  processed rows     : {len(frame)}")
    print(f"  train / test rows  : {len(X_train)} / {len(X_test)}")
    print(
        f"  fitted equation    : predicted_delivery_time = {intercept:.6f} "
        f"+ {coefficient:.6f} * distance_km"
    )
    print(f"  R2  (test)         : {r2:.6f}")
    print(f"  MAE (test)         : {mae:.6f} min")
    print(f"  MSE (test)         : {mse:.6f} min^2")
    print(f"  RMSE (test)        : {rmse:.6f} min")
    print(f"  train distance rng : {train_min:.4f} - {train_max:.4f} km")
    print(f"  model version      : {model_version}")
    print(f"  model artifact     : {model_path}")
    print(f"  metadata           : {metadata_path}")
    print(f"  metrics            : {metrics_path}")
    print("  load-back check    : PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
