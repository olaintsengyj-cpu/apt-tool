"""High-level loaders that return one ranged ion table ready for reconstruction."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .detector import angles_from_apsuite_icf1, angles_from_detector, identity_correction, DetectorCorrection
from .io.apsuite_csv import read_apsuite_csv
from .io.apt import read_apt
from .io.pos import read_epos
from .io.ranges import read_ranges
from .ranging import range_ions


def load_apsuite_pair(
    recon_csv: str | os.PathLike,
    icf1_csv: str | os.PathLike,
    range_file: str | os.PathLike | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Load the two AP Suite CSV exports used in the MoS2 notebooks.

    ``recon_csv``  reconstruction to keep positions from (e.g. icf130)
    ``icf1_csv``   same run exported with ICF = 1 and r_tip (icf100), used
                   to back-calculate emission angles
    Returns columns: mass, x, y, z, seq, theta, theta_x, theta_y
    (+ ion, n_atoms, volume if a range file is given; unranged ions dropped).
    """
    rec = read_apsuite_csv(recon_csv, nrows=nrows)[["mass", "x", "y", "z"]]
    icf1 = read_apsuite_csv(icf1_csv, nrows=nrows)
    if len(icf1) != len(rec):
        raise ValueError(f"Ion counts differ: {len(rec)} vs {len(icf1)}")
    if not np.allclose(rec["mass"].to_numpy()[:1000], icf1["mass"].to_numpy()[:1000]):
        raise ValueError("The two CSVs are not in the same ion order (masses differ)")
    df = pd.concat([rec.reset_index(drop=True), angles_from_apsuite_icf1(icf1)], axis=1)
    df.insert(4, "seq", np.arange(1, len(df) + 1, dtype=np.int64))
    if range_file is not None:
        df = range_ions(df, read_ranges(range_file))
    return df


def load_detector_data(
    path: str | os.PathLike,
    flight_length: float,
    range_file: str | os.PathLike | None = None,
    reflectron_correction: DetectorCorrection = identity_correction,
) -> pd.DataFrame:
    """Load an .epos or .apt file and compute emission angles from detector hits."""
    ext = os.path.splitext(os.fspath(path))[1].lower()
    df = read_epos(path) if ext == ".epos" else read_apt(path)
    if "det_x" not in df.columns:
        raise ValueError(f"{path} has no detector coordinates")
    ang = angles_from_detector(df["det_x"].to_numpy(), df["det_y"].to_numpy(), flight_length, reflectron_correction)
    df = pd.concat([df.reset_index(drop=True), ang], axis=1)
    df["seq"] = np.arange(1, len(df) + 1, dtype=np.int64)
    if range_file is not None:
        df = range_ions(df, read_ranges(range_file))
    return df
