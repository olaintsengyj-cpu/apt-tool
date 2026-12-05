"""Readers and writers for the binary POS and ePOS formats.

Both formats are big-endian, record-oriented and have no header.

POS  record: x, y, z (nm), m/n (Da)                          -> 4 x float32 = 16 bytes
ePOS record: x, y, z, m/n, tof (ns), V_dc (kV), V_pulse (kV),
             det_x, det_y (mm)                                -> 9 x float32
             pulses since last event, ions per pulse          -> 2 x uint32  = 44 bytes

Reading uses numpy structured dtypes, so a 5 M ion file loads in well under
a second instead of the minutes ``struct.unpack`` needs.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

POS_DTYPE = np.dtype([("x", ">f4"), ("y", ">f4"), ("z", ">f4"), ("mass", ">f4")])

EPOS_DTYPE = np.dtype(
    [
        ("x", ">f4"),
        ("y", ">f4"),
        ("z", ">f4"),
        ("mass", ">f4"),
        ("tof", ">f4"),
        ("v_dc", ">f4"),
        ("v_pulse", ">f4"),
        ("det_x", ">f4"),
        ("det_y", ">f4"),
        ("delta_pulse", ">u4"),
        ("multiplicity", ">u4"),
    ]
)


def _read_records(path: str | os.PathLike, dtype: np.dtype, count: int = -1, offset: int = 0) -> pd.DataFrame:
    size = os.path.getsize(path)
    if size % dtype.itemsize:
        raise ValueError(
            f"{path}: size {size} B is not a multiple of the {dtype.itemsize} B record; "
            "is this the right format?"
        )
    rec = np.fromfile(path, dtype=dtype, count=count, offset=offset * dtype.itemsize)
    # convert to native byte order so pandas / numba work without copies later
    return pd.DataFrame({name: rec[name].astype(rec[name].dtype.newbyteorder("=")) for name in dtype.names})


def read_pos(path: str | os.PathLike, count: int = -1, offset: int = 0) -> pd.DataFrame:
    """Read a POS file into a DataFrame with columns x, y, z, mass.

    ``count``/``offset`` read a slice of ions (in ions, not bytes).
    """
    return _read_records(path, POS_DTYPE, count, offset)


def read_epos(path: str | os.PathLike, count: int = -1, offset: int = 0) -> pd.DataFrame:
    """Read an ePOS file.

    Columns: x, y, z, mass, tof, v_dc, v_pulse, det_x, det_y, delta_pulse, multiplicity.
    """
    return _read_records(path, EPOS_DTYPE, count, offset)


def _write_records(path: str | os.PathLike, df: pd.DataFrame, dtype: np.dtype) -> None:
    missing = [n for n in dtype.names if n not in df.columns]
    if missing:
        raise KeyError(f"DataFrame is missing columns {missing}")
    rec = np.empty(len(df), dtype=dtype)
    for name in dtype.names:
        rec[name] = df[name].to_numpy()
    rec.tofile(path)


def write_pos(path: str | os.PathLike, df: pd.DataFrame) -> None:
    """Write columns x, y, z, mass to a POS file."""
    _write_records(path, df, POS_DTYPE)


def write_epos(path: str | os.PathLike, df: pd.DataFrame) -> None:
    """Write an ePOS file (all eleven columns must be present)."""
    _write_records(path, df, EPOS_DTYPE)
