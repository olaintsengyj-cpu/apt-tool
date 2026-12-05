"""Detector hit coordinates -> emission angles.

Reconstruction needs, for every ion, the angle at which it left the tip.
There are two ways to get it:

1. From raw detector coordinates (det_x, det_y in mm) and the flight path L.
   On reflectron instruments (e.g. LEAP 5000 R) the raw coordinates are
   distorted by the reflectron, so they must first pass through a
   correction. ``reflectron_correction`` is the hook for that; it is the
   identity until a correction model is implemented and calibrated.

2. From an AP Suite reconstruction exported with ICF = 1 (the "icf100" CSV
   with an ``r_tip`` column). This is the back-calculation used in the
   original notebooks and reproduces their angles exactly.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

DetectorCorrection = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


def identity_correction(det_x: np.ndarray, det_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return det_x, det_y


def angles_from_detector(
    det_x: np.ndarray,
    det_y: np.ndarray,
    flight_length: float,
    reflectron_correction: DetectorCorrection = identity_correction,
) -> pd.DataFrame:
    """Detector-space angles from hit positions.

    Returns columns ``theta`` (polar), ``theta_x``, ``theta_y`` with
    tan(theta_x) = X/L, tan(theta_y) = Y/L, tan(theta) = r/L, in radians.
    Image compression (ICF) is applied later, in the reconstruction.
    """
    x, y = reflectron_correction(np.asarray(det_x, float), np.asarray(det_y, float))
    L = float(flight_length)
    return pd.DataFrame({
        "theta": np.arctan(np.hypot(x, y) / L),
        "theta_x": np.arctan(x / L),
        "theta_y": np.arctan(y / L),
    })


def angles_from_apsuite_icf1(icf1: pd.DataFrame) -> pd.DataFrame:
    """Angles back-calculated from an AP Suite reconstruction with ICF = 1.

    ``icf1`` needs columns x, y, r_tip (as read by ``read_apsuite_csv``).
    Same formulas as the original notebooks:
    theta = arctan(sqrt(x^2 + y^2) / r_tip), theta_x = arctan(x / r_tip), ...
    """
    x = icf1["x"].to_numpy(np.float64)
    y = icf1["y"].to_numpy(np.float64)
    r = icf1["r_tip"].to_numpy(np.float64)
    return pd.DataFrame({
        "theta": np.arctan(np.hypot(x, y) / r),
        "theta_x": np.arctan(x / r),
        "theta_y": np.arctan(y / r),
    })


def circular_roi(angles: pd.DataFrame, tan_max: float) -> np.ndarray:
    """Boolean mask for ions inside tan^2(theta_x) + tan^2(theta_y) <= tan_max^2."""
    tx = np.tan(angles["theta_x"].to_numpy())
    ty = np.tan(angles["theta_y"].to_numpy())
    return tx**2 + ty**2 <= tan_max**2
