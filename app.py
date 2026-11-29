"""DTPS Streamlit entrypoint: page config, startup checks and navigation only.

No data-science logic lives in this module (SRS Section 10.4).
"""

from __future__ import annotations

import json
import logging

import pandas as pd
import streamlit as st

st.set_page_config(  # must be the first Streamlit call (SRS 7.1 step 1)
    page_title="Delivery Time Prediction System",
    page_icon="🛵",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src import config  # noqa: E402
from src import database  # noqa: E402
from src.analytics import load_processed_dataset  # noqa: E402
from src.model_service import ModelService, ModelUnavailableError  # noqa: E402
from src.validators import validate_required_artifacts  # noqa: E402

from app_pages import (  # noqa: E402
    about,
    dashboard,
    dataset_explorer,
    home,
    model_performance,
    predict,
    prediction_history,
    regression_analysis,
)

config.configure_logging()
LOGGER = logging.getLogger("dtps.app")

PAGES = {
    "Home": home.render,
    "Predict Delivery Time": predict.render,
    "Data Analysis Dashboard": dashboard.render,
    "Dataset Explorer": dataset_explorer.render,
    "Regression Analysis": regression_analysis.render,
    "Model Performance": model_performance.render,
    "Prediction History": prediction_history.render,
    "Methodology & About": about.render,
}

# Pages that cannot be rendered without a trustworthy model artifact.
MODEL_DEPENDENT_PAGES = (
    "Predict Delivery Time",
    "Data Analysis Dashboard",
    "Regression Analysis",
    "Model Performance",
)


@st.cache_data(show_spinner="Loading processed dataset...")
def get_dataset() -> pd.DataFrame:
    """Load the processed analytical dataset once per session (SRS 7.1)."""
    return load_processed_dataset()


@st.cache_resource(show_spinner="Loading trained model...")
def get_model_service() -> ModelService:
    """Load the serialized model once; reruns reuse the cached instance."""
    return ModelService.load()


@st.cache_data(show_spinner=False)
def get_quality_report() -> dict:
    """Load the data-quality report produced by the preprocessing run."""
    with open(config.DATA_QUALITY_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_resource(show_spinner=False)
def bootstrap_database(model_version: str, metadata_json: str) -> bool:
    """Create tables and upsert the current model row exactly once per run."""
    try:
        config.ensure_runtime_dirs()
        database.initialize_database()
        database.upsert_model_run(json.loads(metadata_json))
        database.insert_event(
            event_type="STARTUP",
            severity="INFO",
            message="Application started and model metadata registered.",
            context={"model_version": model_version, "app_env": config.APP_ENV},
        )
        return True
    except database.DatabaseError as exc:
        LOGGER.error("Database bootstrap failed: %s", exc)
        return False


def _render_startup_error(problems: list[str]) -> None:
    """Show a blocking, non-technical configuration error (SRS HOME-04)."""
    st.title("Delivery Time Prediction System")
    st.error(config.MSG_ARTIFACTS_UNAVAILABLE)
    st.subheader("What is missing")
    for problem in problems:
        st.markdown(f"- {problem}")
    st.subheader("How to fix this")
    st.markdown(
        "Run the offline pipeline from the project root, then reload this page:\n\n"
        "1. `python scripts/prepare_data.py --input data/raw/<raw dataset file> "
        "--output data/processed/deliveries_clean.csv`\n"
        "2. `python scripts/train_model.py --data data/processed/deliveries_clean.csv`\n"
        "3. `python scripts/init_db.py`"
    )


def main() -> None:
    problems = validate_required_artifacts()

    service: ModelService | None = None
    if not problems:
        try:
            service = get_model_service()
        except ModelUnavailableError:
            problems.append(
                "The processed dataset does not match the hash recorded when the "
                "model was trained, or the model artifact could not be loaded. "
                "Re-run preprocessing and training so the artifacts agree."
            )

    if problems:
        _render_startup_error(problems)
        st.stop()

    db_ready = bootstrap_database(
        service.model_version, json.dumps(service.metadata, sort_keys=True)
    )

    st.sidebar.title("DTPS")
    st.sidebar.caption("Delivery Time Prediction System - version 1.0")
    selection = st.sidebar.radio("Navigation", list(PAGES.keys()), index=0)
    st.sidebar.divider()
    st.sidebar.markdown(
        f"**Model version**  \n`{service.model_version}`  \n\n"
        f"**Environment**  \n`{config.APP_ENV}`"
    )
    if config.APP_ENV == "cloud":
        st.sidebar.info(
            "Running on Streamlit Community Cloud. Locally stored prediction "
            "history is not guaranteed to survive app restarts."
        )
    if not db_ready:
        st.sidebar.warning(
            "Prediction history storage is unavailable in this session. "
            "Predictions still work, but they will not be saved."
        )

    context = {
        "service": service,
        "dataset_loader": get_dataset,
        "quality_loader": get_quality_report,
        "db_ready": db_ready,
    }
    PAGES[selection](context)


main()
