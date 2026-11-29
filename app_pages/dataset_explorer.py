"""Dataset Explorer: read-only filtering and export of the processed CSV."""

from __future__ import annotations

import streamlit as st

from app_pages._ui import page_header
from src import config


def render(context: dict) -> None:
    frame = context["dataset_loader"]()

    page_header(
        "Dataset Explorer",
        "Read-only exploration of the cleaned dataset that the model was "
        "trained on.",
    )
    st.markdown(
        "These are the exact rows produced by `scripts/prepare_data.py`, not "
        "the raw download. `distance_km` is **derived** from the four GPS "
        "coordinate columns using the Haversine formula - the source dataset "
        "does not provide a distance column. Filtering here never modifies the "
        "processed CSV."
    )

    distance = frame[config.FEATURE_NAME]
    time = frame[config.TARGET_NAME]

    col1, col2 = st.columns(2)
    with col1:
        min_distance, max_distance = st.slider(
            "Delivery distance range (km)",
            min_value=float(distance.min()),
            max_value=float(distance.max()),
            value=(float(distance.min()), float(distance.max())),
            step=0.1,
        )
    with col2:
        min_time, max_time = st.slider(
            "Delivery time range (minutes)",
            min_value=float(time.min()),
            max_value=float(time.max()),
            value=(float(time.min()), float(time.max())),
            step=1.0,
        )

    filtered = frame[
        (frame[config.FEATURE_NAME] >= min_distance)
        & (frame[config.FEATURE_NAME] <= max_distance)
        & (frame[config.TARGET_NAME] >= min_time)
        & (frame[config.TARGET_NAME] <= max_time)
    ]

    st.metric("Rows matching the current filters", f"{len(filtered):,}")
    st.caption(
        f"Full processed dataset: {len(frame):,} rows. "
        f"Currently showing {len(filtered) / len(frame) * 100:.1f}% of them."
    )

    if filtered.empty:
        st.warning(
            "No delivery records match these filters. Widen the distance or "
            "delivery-time range to see rows."
        )
        return

    st.dataframe(filtered, width="stretch", height=420)
    st.caption(
        f"Displaying the {len(filtered):,} filtered rows with the canonical "
        "processed columns. Distances are in kilometres and delivery times in "
        "minutes."
    )

    st.download_button(
        label="Download filtered rows as CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="deliveries_filtered.csv",
        mime="text/csv",
    )
