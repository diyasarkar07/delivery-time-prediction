"""Great-circle (Haversine) distance helpers.

The DTPS processed feature ``distance_km`` is the straight-line geographic
distance between the restaurant and the delivery destination.  It is not a
road-routing distance (SRS Section 5.3).
"""

from __future__ import annotations

import numpy as np

from src.config import EARTH_RADIUS_KM

LAT_MIN, LAT_MAX = -90.0, 90.0
LON_MIN, LON_MAX = -180.0, 180.0


def haversine_km(
    lat1: float | np.ndarray,
    lon1: float | np.ndarray,
    lat2: float | np.ndarray,
    lon2: float | np.ndarray,
) -> float | np.ndarray:
    """Return the great-circle distance in kilometres.

    Works for scalars and for NumPy arrays (vectorised).  Uses double-precision
    arithmetic and Earth mean radius 6371.0088 km, per SRS Section 5.3.
    """
    lat1_r = np.radians(np.asarray(lat1, dtype="float64"))
    lon1_r = np.radians(np.asarray(lon1, dtype="float64"))
    lat2_r = np.radians(np.asarray(lat2, dtype="float64"))
    lon2_r = np.radians(np.asarray(lon2, dtype="float64"))

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    distance = EARTH_RADIUS_KM * c

    if np.ndim(distance) == 0:
        return float(distance)
    return distance


def is_valid_latitude(value: float | np.ndarray) -> bool | np.ndarray:
    """Latitude must be finite, inside -90..90, and non-zero (SRS 5.2 step 6)."""
    arr = np.asarray(value, dtype="float64")
    valid = np.isfinite(arr) & (arr >= LAT_MIN) & (arr <= LAT_MAX) & (arr != 0.0)
    return bool(valid) if np.ndim(valid) == 0 else valid


def is_valid_longitude(value: float | np.ndarray) -> bool | np.ndarray:
    """Longitude must be finite, inside -180..180, and non-zero (SRS 5.2 step 6)."""
    arr = np.asarray(value, dtype="float64")
    valid = np.isfinite(arr) & (arr >= LON_MIN) & (arr <= LON_MAX) & (arr != 0.0)
    return bool(valid) if np.ndim(valid) == 0 else valid
