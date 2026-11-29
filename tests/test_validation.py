"""Tests for user-input validation (SRS PRD-02, 12.1, 17.1)."""

from __future__ import annotations

import pytest

from src import config
from src.validators import validate_distance


@pytest.mark.parametrize("value", [0.1, 1.0, 5.5, 12.5, 50.0, 100.0, "7.25"])
def test_valid_distances_are_accepted(value):
    result = validate_distance(value)
    assert result.is_valid
    assert result.value == pytest.approx(float(value))
    assert result.message == ""


@pytest.mark.parametrize("value", [0, 0.0, -0.1, -12.0])
def test_zero_and_negative_are_rejected_with_the_canonical_message(value):
    result = validate_distance(value)
    assert not result.is_valid
    assert result.value is None
    assert result.message == config.MSG_DISTANCE_NOT_POSITIVE


@pytest.mark.parametrize("value", [100.01, 150.0, 1e6])
def test_values_above_the_hard_maximum_are_rejected(value):
    result = validate_distance(value)
    assert not result.is_valid
    assert result.message == config.MSG_DISTANCE_TOO_LARGE


@pytest.mark.parametrize("value", ["", "   ", None])
def test_blank_input_is_rejected(value):
    assert not validate_distance(value).is_valid


@pytest.mark.parametrize("value", ["abc", "12km", "1,5", object(), [1.0]])
def test_non_numeric_input_is_rejected(value):
    result = validate_distance(value)
    assert not result.is_valid
    assert "numeric" in result.message.lower()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_input_is_rejected(value):
    result = validate_distance(value)
    assert not result.is_valid


def test_boundary_values_behave_exactly_as_specified():
    assert not validate_distance(0.0).is_valid          # zero excluded
    assert validate_distance(0.01).is_valid             # just above zero
    assert validate_distance(config.HARD_MAX_DISTANCE_KM).is_valid   # 100.0 allowed
    assert not validate_distance(config.HARD_MAX_DISTANCE_KM + 0.01).is_valid


def test_booleans_are_not_treated_as_numbers():
    assert not validate_distance(True).is_valid
