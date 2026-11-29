"""Methodology & About page: provenance, formulae, stack and limitations."""

from __future__ import annotations

import platform
import sys

import numpy as np
import pandas as pd
import plotly
import sklearn
import streamlit as st

from app_pages._ui import format_utc, page_header
from src import config


def render(context: dict) -> None:
    service = context["service"]
    metadata = service.metadata
    quality = context["quality_loader"]()

    page_header(
        "Methodology & About",
        "How the data was obtained and cleaned, how the model was built, and "
        "what the results do and do not mean.",
    )

    st.subheader("1. Dataset source and provenance")
    st.markdown(
        f"- **Title:** {config.DATASET_TITLE}\n"
        f"- **Canonical source:** {config.DATASET_SOURCE_URL}\n"
        f"- **Licence note:** {config.DATASET_LICENSE_NOTE}\n"
        f"- **File used:** `{quality.get('source_filename', 'unknown')}`\n"
        f"- **Raw SHA-256:** `{quality.get('source_sha256', 'unknown')}`\n"
        f"- **Raw rows:** {int(quality.get('source_rows', 0)):,}\n"
        f"- **Acquisition:** downloaded once from the Kaggle page above and "
        "placed in `data/raw/`. The website never contacts Kaggle at runtime, "
        "and the raw file is never edited by hand or overwritten by the "
        "pipeline."
    )

    st.subheader("2. Raw fields required, and processed fields produced")
    st.markdown(
        "**Required raw fields:** `ID`, `Restaurant_latitude`, "
        "`Restaurant_longitude`, `Delivery_location_latitude`, "
        "`Delivery_location_longitude`, and the delivery-time target "
        "(`Time_taken (min)` or `Time_taken(min)`).\n\n"
        "**Canonical processed fields:** "
        + ", ".join(f"`{c}`" for c in config.PROCESSED_COLUMNS)
        + "."
    )
    st.markdown(
        "Courier identifiers, ratings, ages, weather, traffic density, vehicle "
        "type and condition, order type, festival flag and city are present in "
        "the raw download but are **not** carried into the processed dataset "
        "and are **not** used by the version 1.0 model."
    )

    st.subheader("3. Cleaning rules and what they rejected")
    st.markdown(
        "The pipeline validates the schema, coerces coordinates and the target "
        "to numeric, rejects out-of-range and zero coordinates, removes exact "
        "duplicate rows, rejects delivery IDs whose critical values conflict, "
        "derives `distance_km`, and finally rejects non-positive or non-finite "
        "distances and delivery times. Statistical outliers are deliberately "
        "**not** removed in version 1.0 - only records that fail a validity "
        "rule are dropped."
    )
    col1, col2, col3 = st.columns(3)
    col1.metric("Raw rows", f"{int(quality.get('source_rows', 0)):,}")
    col2.metric("Accepted rows", f"{int(quality.get('processed_rows', 0)):,}")
    col3.metric("Rejected rows", f"{int(quality.get('rejected_rows', 0)):,}")

    counts = quality.get("rejection_counts", {})
    if counts:
        rejection_frame = pd.DataFrame(
            {"Rejection reason": list(counts.keys()), "Rows": list(counts.values())}
        )
        st.dataframe(rejection_frame, width="stretch", hide_index=True)
    st.caption(
        f"Pipeline version `{quality.get('pipeline_version', 'unknown')}`; "
        f"report generated {format_utc(quality.get('created_at_utc', ''))}. "
        f"Processed SHA-256 `{quality.get('processed_sha256', 'unknown')}`."
    )

    st.subheader("4. Haversine distance")
    st.markdown(
        "`distance_km` is the great-circle (straight-line) distance between the "
        "restaurant and the delivery location, computed from the four GPS "
        "columns with Earth mean radius 6371.0088 km:"
    )
    st.code(
        "a = sin²((lat2-lat1)/2) + cos(lat1) * cos(lat2) * sin²((lon2-lon1)/2)\n"
        "c = 2 * atan2(sqrt(a), sqrt(1-a))\n"
        "distance_km = 6371.0088 * c",
        language="text",
    )
    st.warning(
        "This is a straight-line geographic distance, **not** a road-routing "
        "distance. Real road travel is normally longer than the straight-line "
        "value, so the feature systematically understates travel distance."
    )

    st.subheader("5. Model, split and equation")
    st.markdown(
        f"- **Estimator:** scikit-learn `LinearRegression` (ordinary least "
        "squares), fitted with an intercept.\n"
        f"- **Feature (X):** `{metadata['feature_name']}` - one variable only.\n"
        f"- **Target (y):** `{metadata['target_name']}`.\n"
        f"- **Split:** {(1 - float(metadata['test_size'])) * 100:.0f}% train / "
        f"{float(metadata['test_size']) * 100:.0f}% test, shuffled, "
        f"`random_state={int(metadata['random_state'])}` for reproducibility.\n"
        f"- **Rows:** {int(metadata['train_rows']):,} train, "
        f"{int(metadata['test_rows']):,} test.\n"
        f"- **Training performed offline** by `scripts/train_model.py`; the "
        "website only loads the saved artifact and never refits a model."
    )
    st.code(service.equation_text(), language="text")

    st.subheader("6. Evaluation metrics")
    st.markdown(
        "- **R²** - share of delivery-time variation explained by the model on "
        "the held-out test set.\n"
        "- **MAE** - mean absolute error, in minutes.\n"
        "- **MSE** - mean squared error, in minutes².\n"
        "- **RMSE** - square root of MSE, in minutes, more sensitive to large "
        "errors.\n\n"
        f"Current held-out values: R² {float(metadata['r2']):.3f}, "
        f"MAE {float(metadata['mae_min']):.2f} min, "
        f"MSE {float(metadata['mse_min2']):.2f} min², "
        f"RMSE {float(metadata['rmse_min']):.2f} min."
    )

    st.subheader("7. Database usage")
    st.markdown(
        "SQLite stores three things: `model_runs` (a copy of the current model "
        "metadata for traceability), `predictions` (prediction history), and "
        "`app_events` (non-sensitive diagnostic events). The training data is "
        "**not** stored in the database - training always reads the versioned "
        "processed CSV. All statements are parameterized and no personal "
        "identifiers are collected."
    )
    st.warning(
        "**Cloud persistence limitation:** Streamlit Community Cloud does not "
        "guarantee persistence of locally written files. SQLite works normally "
        "while the instance is running, but prediction history can disappear "
        "after a platform restart or redeployment. A production version would "
        "replace runtime SQLite history with a managed database while keeping "
        "the same logical fields."
    )

    st.subheader("8. Technology stack (this running environment)")
    versions = pd.DataFrame(
        {
            "Component": [
                "Python",
                "Streamlit",
                "pandas",
                "NumPy",
                "scikit-learn",
                "Plotly",
                "SQLite",
            ],
            "Version in use": [
                platform.python_version(),
                st.__version__,
                pd.__version__,
                np.__version__,
                sklearn.__version__,
                plotly.__version__,
                __import__("sqlite3").sqlite_version,
            ],
        }
    )
    st.dataframe(versions, width="stretch", hide_index=True)
    st.caption(
        f"Model artifact was trained with Python "
        f"{metadata.get('python_version', 'unknown')}, pandas "
        f"{metadata.get('pandas_version', 'unknown')}, NumPy "
        f"{metadata.get('numpy_version', 'unknown')}, scikit-learn "
        f"{metadata.get('sklearn_version', 'unknown')}."
    )

    st.subheader("9. Limitations")
    st.markdown(
        "- One feature only: traffic, weather, vehicle, courier experience, "
        "preparation time and city are excluded by design, so much of the "
        "real variation in delivery time is unexplained.\n"
        "- Straight-line distance instead of road distance.\n"
        "- Predictions outside the observed training distance range are "
        "extrapolations and are flagged as such.\n"
        "- The intercept is a mathematical anchor, not a realistic delivery "
        "time at zero distance.\n"
        "- The result is an **educational statistical estimate**, not a "
        "production delivery ETA.\n"
        "- Cloud-stored prediction history is not durable."
    )

    st.subheader("10. Future extensions")
    st.markdown(
        "- Multiple linear regression using weather, traffic and vehicle "
        "features.\n"
        "- A managed cloud database (for example PostgreSQL) so history "
        "survives redeployments.\n"
        "- A road-routing API for true travel distance.\n"
        "- Authentication if per-user history or administrative actions are "
        "added.\n"
        "- Scheduled retraining if the dataset is refreshed regularly."
    )
    st.caption(f"Running Python interpreter: {sys.version.split()[0]}.")
