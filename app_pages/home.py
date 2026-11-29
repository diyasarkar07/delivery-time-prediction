"""Home page: project orientation and current dataset/model summary."""

from __future__ import annotations

import streamlit as st

from app_pages._ui import format_utc, page_header
from src import config
from src.analytics import summarize


def render(context: dict) -> None:
    service = context["service"]
    frame = context["dataset_loader"]()
    summary = summarize(frame)
    metadata = service.metadata

    page_header(
        "Delivery Time Prediction System",
        "A simple linear regression study of how delivery distance relates to "
        "delivery time.",
    )

    st.markdown(
        "This project deliberately uses **one independent variable** so the "
        "relationship between distance and delivery time can be demonstrated "
        "and explained clearly. The model input is `distance_km` "
        "(delivery distance in kilometres) and the target is "
        "`delivery_time_min` (observed delivery time in minutes). Additional "
        "columns in the source dataset - traffic, weather, vehicle type and "
        "others - are intentionally excluded from version 1.0."
    )

    st.subheader("Current dataset and model")
    col1, col2, col3 = st.columns(3)
    col1.metric("Processed deliveries", f"{summary.row_count:,}")
    col2.metric("Average distance", f"{summary.distance_mean:.2f} km")
    col3.metric("Average delivery time", f"{summary.time_mean:.1f} min")

    col4, col5, col6 = st.columns(3)
    col4.metric("Model version", metadata["model_version"])
    col5.metric("Last trained (UTC)", format_utc(metadata.get("trained_at_utc", "")))
    col6.metric("Test R²", f"{float(metadata['r2']):.3f}")

    st.caption(
        "All values above are computed from the processed dataset and the "
        "current model metadata file. None of them are typed in by hand."
    )

    st.subheader("Fitted relationship")
    st.code(service.equation_text(), language="text")
    st.markdown(
        f"For each additional kilometre of delivery distance, the model "
        f"predicts an average increase of about "
        f"**{service.coefficient:.3f} minutes** in delivery time."
    )

    st.subheader("Where to go next")
    st.markdown(
        "- **Predict Delivery Time** - enter a distance and get an estimate.\n"
        "- **Data Analysis Dashboard** - descriptive statistics and the "
        "distance/time relationship.\n"
        "- **Dataset Explorer** - inspect and export the exact cleaned rows.\n"
        "- **Regression Analysis** - the fitted line, coefficient, intercept "
        "and residuals.\n"
        "- **Model Performance** - held-out test metrics and diagnostics.\n"
        "- **Prediction History** - predictions stored in SQLite.\n"
        "- **Methodology & About** - data provenance, formulae and limitations."
    )
    st.info(
        "Use the sidebar to open the **Predict Delivery Time** page and run "
        "your first estimate."
    )

    st.divider()
    st.caption(
        f"Dataset: {config.DATASET_TITLE} - {config.DATASET_LICENSE_NOTE} "
        f"Model input range seen during training: "
        f"{float(metadata['train_distance_min_km']):.2f} - "
        f"{float(metadata['train_distance_max_km']):.2f} km."
    )
