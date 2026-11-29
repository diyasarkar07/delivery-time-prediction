"""Tests for the Haversine distance implementation (SRS 5.3, 17.1)."""

from __future__ import annotations

import numpy as np
import pytest

from src.distance import haversine_km, is_valid_latitude, is_valid_longitude


def test_identical_coordinates_give_zero_distance():
    assert haversine_km(12.9716, 77.5946, 12.9716, 77.5946) == pytest.approx(0.0, abs=1e-12)


def test_one_degree_of_longitude_at_the_equator():
    # One degree of longitude at the equator is ~111.19 km on a sphere.
    assert haversine_km(0.0, 0.0, 0.0, 1.0) == pytest.approx(111.195, abs=0.01)


def test_one_degree_of_latitude_anywhere():
    assert haversine_km(10.0, 77.0, 11.0, 77.0) == pytest.approx(111.195, abs=0.01)


def test_known_city_pair_bengaluru_to_mumbai():
    # Published great-circle distance is approximately 837 km.
    distance = haversine_km(12.9716, 77.5946, 19.0760, 72.8777)
    assert distance == pytest.approx(837.0, abs=15.0)


def test_distance_is_symmetric():
    forward = haversine_km(22.745049, 75.892471, 22.765049, 75.912471)
    backward = haversine_km(22.765049, 75.912471, 22.745049, 75.892471)
    assert forward == pytest.approx(backward, rel=1e-12)


def test_vectorised_and_scalar_results_agree():
    lat1 = np.array([12.913041, 22.745049, 30.327968])
    lon1 = np.array([77.683237, 75.892471, 78.046106])
    lat2 = np.array([13.043041, 22.765049, 30.397968])
    lon2 = np.array([77.813237, 75.912471, 78.116106])

    vectorised = haversine_km(lat1, lon1, lat2, lon2)
    scalars = [haversine_km(a, b, c, d) for a, b, c, d in zip(lat1, lon1, lat2, lon2)]

    assert isinstance(vectorised, np.ndarray)
    np.testing.assert_allclose(vectorised, scalars, rtol=1e-12)


def test_scalar_call_returns_python_float():
    assert isinstance(haversine_km(1.0, 1.0, 2.0, 2.0), float)


@pytest.mark.parametrize("value", [0.0, 91.0, -91.0, float("nan"), float("inf")])
def test_invalid_latitudes_are_rejected(value):
    assert is_valid_latitude(value) is False


@pytest.mark.parametrize("value", [12.9716, -33.8688, 90.0, -90.0])
def test_valid_latitudes_are_accepted(value):
    assert is_valid_latitude(value) is True


@pytest.mark.parametrize("value", [0.0, 181.0, -181.0, float("nan")])
def test_invalid_longitudes_are_rejected(value):
    assert is_valid_longitude(value) is False


def test_coordinate_validators_work_on_arrays():
    values = np.array([0.0, 45.0, 100.0])
    np.testing.assert_array_equal(is_valid_latitude(values), np.array([False, True, False]))
