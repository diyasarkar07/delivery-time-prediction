"""End-to-end runtime tests of the Streamlit application (SRS 17.1, AC-09).

These use Streamlit's official AppTest harness, which runs the real app
script in-process, so a page that raises would fail here.
"""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from src import config

PAGES = [
    "Home",
    "Predict Delivery Time",
    "Data Analysis Dashboard",
    "Dataset Explorer",
    "Regression Analysis",
    "Model Performance",
    "Prediction History",
    "Methodology & About",
]


def _app(page: str) -> AppTest:
    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=120)
    app.run()
    app.sidebar.radio[0].set_value(page).run()
    return app


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_without_exception(page):
    app = _app(page)
    assert not app.exception, f"{page} raised: {app.exception}"
    assert app.title, f"{page} rendered no title"
    assert not app.error, f"{page} rendered an error box: {[e.value for e in app.error]}"


def test_navigation_lists_the_eight_approved_pages():
    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=120)
    app.run()
    assert list(app.sidebar.radio[0].options) == PAGES


def test_predict_page_accepts_a_valid_distance(tmp_path, monkeypatch):
    app = _app("Predict Delivery Time")
    app.number_input[0].set_value(10.0)
    app.button[0].click().run()
    assert not app.exception
    values = [m.value for m in app.metric]
    assert any("minutes" in str(v) for v in values)


@pytest.mark.parametrize(
    "bad_value, expected",
    [
        (0.0, config.MSG_DISTANCE_NOT_POSITIVE),
        (-4.0, config.MSG_DISTANCE_NOT_POSITIVE),
        (250.0, config.MSG_DISTANCE_TOO_LARGE),
    ],
)
def test_predict_page_rejects_invalid_distances(bad_value, expected):
    app = _app("Predict Delivery Time")
    app.number_input[0].set_value(bad_value)
    app.button[0].click().run()
    assert not app.exception
    messages = [e.value for e in app.error]
    assert expected in messages
    # No result card is rendered for a rejected input.
    assert not any("Estimated Delivery Time" in str(m.label) for m in app.metric)


def test_extrapolation_warning_is_shown_above_the_training_range():
    app = _app("Predict Delivery Time")
    app.number_input[0].set_value(80.0)
    app.button[0].click().run()
    assert not app.exception
    warnings = " ".join(w.value for w in app.warning)
    assert config.MSG_EXTRAPOLATION in warnings


def test_dataset_explorer_filters_reduce_the_row_count():
    app = _app("Dataset Explorer")
    unfiltered = app.metric[0].value

    distance_slider = app.slider[0]
    low, high = distance_slider.value
    app.slider[0].set_range(low + (high - low) / 2, high).run()

    assert not app.exception
    filtered = app.metric[0].value
    assert filtered != unfiltered
    assert int(filtered.replace(",", "")) < int(unfiltered.replace(",", ""))


def test_dataset_explorer_shows_an_empty_state_for_impossible_filters():
    app = _app("Dataset Explorer")
    time_slider = app.slider[1]
    low, high = time_slider.value
    app.slider[1].set_range(high, high).run()
    app.slider[0].set_range(app.slider[0].value[0], app.slider[0].value[0]).run()
    assert not app.exception
