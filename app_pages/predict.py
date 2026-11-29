"""Predict Delivery Time page: the core prediction workflow (SRS 7.2, 8.2)."""

from __future__ import annotations

import logging

import streamlit as st

from app_pages._ui import LIMITATION_NOTICE, page_header
from src import config, database
from src.model_service import (
    ABOVE_TRAINING_RANGE,
    BELOW_TRAINING_RANGE,
    IN_RANGE,
    ModelOutputError,
)
from src.validators import validate_distance

LOGGER = logging.getLogger("dtps.predict")

RANGE_LABELS = {
    IN_RANGE: "In training range",
    BELOW_TRAINING_RANGE: "Below training range (extrapolation)",
    ABOVE_TRAINING_RANGE: "Above training range (extrapolation)",
}


def render(context: dict) -> None:
    service = context["service"]
    metadata = service.metadata
    train_min, train_max = service.training_range_km

    page_header(
        "Predict Delivery Time",
        "Enter a delivery distance in kilometres to get the model's estimated "
        "delivery time in minutes.",
    )

    with st.form("prediction_form"):
        distance_input = st.number_input(
            "Delivery Distance (km)",
            value=5.0,
            step=0.1,
            format="%.2f",
            help=(
                "Must be greater than 0 km and no more than "
                f"{config.HARD_MAX_DISTANCE_KM:.0f} km. The server revalidates "
                "every submitted value."
            ),
        )
        submitted = st.form_submit_button("Predict Delivery Time", type="primary")

    st.caption(
        f"Distances between **{train_min:.2f} km** and **{train_max:.2f} km** "
        "were observed during training. Values outside that band are allowed "
        "but are flagged as extrapolation."
    )

    if submitted:
        _handle_submission(context, distance_input)
    elif "last_prediction" in st.session_state:
        _render_result(st.session_state["last_prediction"], metadata)

    st.divider()
    st.info(LIMITATION_NOTICE)


def _handle_submission(context: dict, raw_value) -> None:
    """Validate, predict, persist and display - in that order."""
    service = context["service"]

    result_of_validation = validate_distance(raw_value)
    if not result_of_validation.is_valid:
        # Invalid input never reaches the model or the database (SRS AC-08).
        st.error(result_of_validation.message)
        st.session_state.pop("last_prediction", None)
        return

    distance_km = float(result_of_validation.value)

    try:
        prediction = service.predict(distance_km)
    except ModelOutputError as exc:
        LOGGER.error("Model output rejected for distance %.4f km", distance_km)
        database.insert_event(
            event_type="MODEL_OUTPUT_ERROR",
            severity="ERROR",
            message=str(exc),
            context={"distance_km": distance_km},
        )
        st.error(
            "The model could not produce a usable delivery-time estimate for "
            "that distance. Nothing was saved to history."
        )
        st.session_state.pop("last_prediction", None)
        return

    history_saved = False
    history_error = ""
    if context.get("db_ready"):
        try:
            database.insert_prediction(
                distance_km=prediction.distance_km,
                predicted_time_min=prediction.predicted_time_min,
                predicted_time_rounded_min=prediction.predicted_time_rounded_min,
                range_status=prediction.range_status,
                model_version=prediction.model_version,
            )
            history_saved = True
        except database.DatabaseError as exc:
            history_error = str(exc)
            LOGGER.error("History write failed: %s", exc)
            database.insert_event(
                event_type="DB_WRITE_ERROR",
                severity="ERROR",
                message="Prediction history insert failed.",
                context={"range_status": prediction.range_status},
            )

    payload = {
        "prediction": prediction,
        "history_saved": history_saved,
        "history_error": history_error,
    }
    st.session_state["last_prediction"] = payload
    _render_result(payload, service.metadata)


def _render_result(payload: dict, metadata: dict) -> None:
    prediction = payload["prediction"]

    st.subheader("Prediction result")
    col1, col2, col3 = st.columns(3)
    col1.metric("Entered distance", f"{prediction.distance_km:.2f} km")
    col2.metric(
        "Estimated Delivery Time", f"{prediction.predicted_time_min:.1f} minutes"
    )
    col3.metric("Approximate time", f"{prediction.predicted_time_rounded_min} minutes")

    status_label = RANGE_LABELS[prediction.range_status]
    if prediction.is_extrapolation:
        st.warning(f"**{status_label}.** {config.MSG_EXTRAPOLATION}")
    else:
        st.success(
            f"**{status_label}.** This distance falls inside the distance band "
            "observed in the training data."
        )

    st.markdown(
        f"**Model version:** `{prediction.model_version}`  \n"
        f"**Fitted equation:** `predicted_delivery_time_min = "
        f"{prediction.intercept:.4f} + {prediction.coefficient:.4f} "
        f"x distance_km`  \n"
        f"**Applied to your input:** {prediction.intercept:.4f} + "
        f"{prediction.coefficient:.4f} x {prediction.distance_km:.2f} = "
        f"{prediction.predicted_time_min:.4f} minutes"
    )

    if payload["history_saved"]:
        st.caption("This prediction was saved to the SQLite prediction history.")
    else:
        st.warning(config.MSG_HISTORY_NOT_SAVED)

    st.caption(
        "The displayed values are rounded for presentation only. The unrounded "
        "model output is what gets stored in the history table."
    )
