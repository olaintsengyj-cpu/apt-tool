"""AP Suite CSV exports.

AP Suite can export per-ion columns to CSV with headers like
``Mass,rTip,Position_0,Position_1,Position_2,`` (note the trailing comma).
This reader normalises the column names to the package convention.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

_RENAME = {
    "Mass": "mass",
    "rTip": "r_tip",
    "Position_0": "x",
    "Position_1": "y",
    "Position_2": "z",
    "XDet_mm": "det_x",
    "YDet_mm": "det_y",
    "Voltage": "v_dc",
    "Multiplicity": "multiplicity",
    "tof": "tof",
}


def read_apsuite_csv(path: str | os.PathLike, nrows: int | None = None) -> pd.DataFrame:
    """Read an AP Suite CSV export as float32 columns with package names."""
    df = pd.read_csv(path, nrows=nrows, dtype=np.float32, engine="c")
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]  # trailing comma column
    return df.rename(columns=_RENAME)
