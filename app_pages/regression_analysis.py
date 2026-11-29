"""Regression Analysis page: the fitted line, its parameters and residuals."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app_pages._ui import chart_error, page_header
from src import config
from src.analytics import (
    regression_line,
    sample_for_plot,
    summarize,
    test_diagnostics,
)


def render(context: dict) -> None:
    service = context["service"]
    frame = context["dataset_loader"]()
    summary = summarize(frame)
    metadata = service.metadata

    page_header(
        "Regression Analysis",
        "What the simple linear regression model learned, and how to read it.",
    )

    st.subheader("Fitted equation")
    st.code(service.equation_text(), language="text")
    col1, col2, col3 = st.columns(3)
    col1.metric("Coefficient (slope)", f"{service.coefficient:.4f} min/km")
    col2.metric("Intercept", f"{service.intercept:.4f} min")
    col3.metric("Pearson correlation (r)", f"{summary.pearson_correlation:.3f}")

    st.markdown(
        f"- **Coefficient:** for each additional kilometre of delivery "
        f"distance, the model estimates an average change of "
        f"**{service.coefficient:.4f} minutes per kilometre** in delivery time.\n"
        f"- **Intercept:** {service.intercept:.4f} minutes is the model's "
        "mathematical prediction at a distance of 0 km. It anchors the line "
        "but is not an operationally meaningful delivery estimate, because the "
        "training data contains no zero-distance deliveries.\n"
        f"- **Correlation vs accuracy:** the Pearson correlation "
        f"({summary.pearson_correlation:.3f}) measures the strength and "
        "direction of the linear association in the processed dataset. It is "
        "not the same as model accuracy - accuracy is measured on the held-out "
        f"test set, where R² is {float(metadata['r2']):.3f} "
        "(see Model Performance)."
    )

    st.subheader("Scatter plot with the fitted line")
    try:
        plot_frame = sample_for_plot(frame)
        line = regression_line(frame, service.coefficient, service.intercept)
        figure = px.scatter(
            plot_frame,
            x=config.FEATURE_NAME,
            y=config.TARGET_NAME,
            opacity=0.35,
            title="Observed deliveries and the fitted regression line",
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
                name="Fitted line (trained model)",
                line=dict(color="#d62728", width=3),
            )
        )
        figure.update_layout(
            xaxis_title="Delivery distance (km)",
            yaxis_title="Delivery time (minutes)",
            legend_title_text="Series",
        )
        st.plotly_chart(figure, width="stretch")
    except Exception as exc:  # noqa: BLE001
        chart_error(str(exc))

    st.subheader("Residuals on the held-out test set")
    st.markdown(
        "A residual is the vertical gap between an actual delivery time and "
        "the model's prediction. A **positive residual** means the delivery "
        "actually took longer than predicted; a **negative residual** means it "
        "took less time than predicted."
    )
    try:
        diagnostics = test_diagnostics(frame, service)
        plot_diagnostics = sample_for_plot(diagnostics)
        residual_figure = px.scatter(
            plot_diagnostics,
            x="predicted_time_min",
            y="residual_min",
            opacity=0.35,
            title="Residuals vs predicted delivery time (test set)",
            labels={
                "predicted_time_min": "Predicted delivery time (minutes)",
                "residual_min": "Residual: actual - predicted (minutes)",
            },
        )
        residual_figure.add_hline(
            y=0, line_dash="dash", line_color="#d62728", annotation_text="Zero error"
        )
        residual_figure.update_layout(
            xaxis_title="Predicted delivery time (minutes)",
            yaxis_title="Residual: actual - predicted (minutes)",
        )
        st.plotly_chart(residual_figure, width="stretch")
        st.caption(
            f"Residuals are computed on the same held-out test split used for "
            f"training evaluation ({len(diagnostics):,} rows, test_size="
            f"{float(metadata['test_size']):.2f}, random_state="
            f"{int(metadata['random_state'])}). The saved model is reused; no "
            "second model is fitted for this chart."
        )
        st.markdown(
            "Residuals scattered randomly around zero are compatible with a "
            "simple linear relationship. A systematic pattern suggests that "
            "distance alone does not explain delivery time well."
        )
    except Exception as exc:  # noqa: BLE001
        chart_error(str(exc))
