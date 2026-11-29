"""Data Analysis Dashboard: descriptive analytics from the processed dataset."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app_pages._ui import chart_error, page_header
from src import config
from src.analytics import regression_line, sample_for_plot, summarize


def render(context: dict) -> None:
    service = context["service"]
    frame = context["dataset_loader"]()
    summary = summarize(frame)

    page_header(
        "Data Analysis Dashboard",
        "Descriptive statistics and the observed relationship between delivery "
        "distance and delivery time.",
    )

    st.subheader("Dataset at a glance")
    col1, col2, col3 = st.columns(3)
    col1.metric("Usable delivery records", f"{summary.row_count:,}")
    col2.metric("Average distance", f"{summary.distance_mean:.2f} km")
    col3.metric("Average delivery time", f"{summary.time_mean:.1f} min")

    col4, col5, col6 = st.columns(3)
    col4.metric(
        "Distance range",
        f"{summary.distance_min:.2f} - {summary.distance_max:.2f} km",
    )
    col5.metric(
        "Delivery-time range",
        f"{summary.time_min:.0f} - {summary.time_max:.0f} min",
    )
    col6.metric("Pearson correlation", f"{summary.pearson_correlation:.3f}")

    st.caption(
        "Median distance "
        f"{summary.distance_median:.2f} km; median delivery time "
        f"{summary.time_median:.1f} min. Every figure on this page is computed "
        "at runtime from the processed dataset."
    )
    st.info(
        "Correlation describes an **association** between distance and "
        "delivery time in this dataset. It does not establish that distance "
        "causes the observed delivery times."
    )

    st.subheader("Distance vs delivery time")
    try:
        plot_frame = sample_for_plot(frame)
        line = regression_line(frame, service.coefficient, service.intercept)
        figure = px.scatter(
            plot_frame,
            x=config.FEATURE_NAME,
            y=config.TARGET_NAME,
            opacity=0.35,
            title="Delivery distance vs observed delivery time",
            labels={
                config.FEATURE_NAME: "Delivery distance (km)",
                config.TARGET_NAME: "Delivery time (minutes)",
            },
        )
        figure.add_trace(
            go.Scatter(
                x=line[config.FEATURE_NAME],
                y=line["fitted_time_min"],
                mode="lines",
                name="Fitted regression line (trained model)",
                line=dict(color="#d62728", width=3),
            )
        )
        figure.update_layout(
            xaxis_title="Delivery distance (km)",
            yaxis_title="Delivery time (minutes)",
            legend_title_text="Series",
            hovermode="closest",
        )
        st.plotly_chart(figure, width="stretch")
        if len(frame) > len(plot_frame):
            st.caption(
                f"Scatter shows a deterministic sample of {len(plot_frame):,} of "
                f"{len(frame):,} records for responsiveness. The fitted line uses "
                "the trained model's coefficient and intercept over the full "
                "distance range."
            )
        else:
            st.caption(
                "The fitted line uses the trained model's coefficient and "
                "intercept, not a chart-generated trendline."
            )
    except Exception as exc:  # noqa: BLE001 - contained chart failure
        chart_error(str(exc))

    left, right = st.columns(2)
    with left:
        st.subheader("Distance distribution")
        try:
            hist_distance = px.histogram(
                frame,
                x=config.FEATURE_NAME,
                nbins=40,
                title="Frequency of delivery distances",
                labels={config.FEATURE_NAME: "Delivery distance (km)"},
            )
            hist_distance.update_layout(
                xaxis_title="Delivery distance (km)",
                yaxis_title="Number of deliveries",
            )
            st.plotly_chart(hist_distance, width="stretch")
        except Exception as exc:  # noqa: BLE001
            chart_error(str(exc))

    with right:
        st.subheader("Delivery-time distribution")
        try:
            hist_time = px.histogram(
                frame,
                x=config.TARGET_NAME,
                nbins=40,
                title="Frequency of observed delivery times",
                labels={config.TARGET_NAME: "Delivery time (minutes)"},
                color_discrete_sequence=["#2ca02c"],
            )
            hist_time.update_layout(
                xaxis_title="Delivery time (minutes)",
                yaxis_title="Number of deliveries",
            )
            st.plotly_chart(hist_time, width="stretch")
        except Exception as exc:  # noqa: BLE001
            chart_error(str(exc))

    st.caption(
        "Histograms describe how often different distances and times occur. "
        "They do not by themselves show how accurate the model is - see the "
        "Model Performance page for that."
    )
