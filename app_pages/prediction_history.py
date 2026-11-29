"""Prediction History page: predictions stored in SQLite, newest first."""

from __future__ import annotations

import streamlit as st

from app_pages._ui import page_header
from src import config, database


def render(context: dict) -> None:
    page_header(
        "Prediction History",
        "Every successful prediction this application has stored in its SQLite "
        "database.",
    )

    if config.APP_ENV == "cloud":
        st.info(
            "This app is running on Streamlit Community Cloud, which does not "
            "guarantee persistence of locally written files. Prediction history "
            "may be emptied after a restart or redeployment. It is therefore "
            "not a durable system of record in the cloud environment."
        )
    else:
        st.caption(
            f"History is stored locally in `{config.DB_PATH.name}` and persists "
            "across application restarts until that file is deleted."
        )

    if not context.get("db_ready"):
        st.error(
            "The prediction history database is not available in this session, "
            "so stored predictions cannot be displayed. Predictions themselves "
            "still work."
        )
        return

    try:
        history = database.fetch_predictions()
    except database.DatabaseError:
        st.error(
            "Prediction history could not be read from the database. The rest "
            "of the application is unaffected."
        )
        return

    if history.empty:
        st.info(
            "No predictions have been stored yet. Open the **Predict Delivery "
            "Time** page and run an estimate - it will appear here immediately."
        )
        return

    display = history.copy()
    display.columns = [
        "Prediction ID",
        "Time (UTC)",
        "Distance (km)",
        "Predicted Time (min)",
        "Rounded Time (min)",
        "Range Status",
        "Model Version",
    ]
    display["Distance (km)"] = display["Distance (km)"].map(lambda v: f"{v:.2f}")
    display["Predicted Time (min)"] = display["Predicted Time (min)"].map(
        lambda v: f"{v:.1f}"
    )

    st.metric("Stored predictions", f"{len(history):,}")
    st.dataframe(display, width="stretch", hide_index=True, height=420)
    st.caption(
        "Ordered newest first. No names, emails, IP addresses or other personal "
        "identifiers are stored with a prediction."
    )

    st.download_button(
        label="Download prediction history as CSV",
        data=history.to_csv(index=False).encode("utf-8"),
        file_name="prediction_history.csv",
        mime="text/csv",
    )
    st.caption(
        "Version 1.0 has no authentication, so it deliberately provides no "
        "public button to delete or clear stored history."
    )
