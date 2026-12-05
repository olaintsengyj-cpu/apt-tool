"""Reader for the AP Suite ``.apt`` (APT6) exchange format.

Layout, as documented by the NOMAD ``ifes_apt_tc_data_modeling`` project
(Apache-2.0) from information shared by AMETEK:

File header (little-endian, 540 B)
    char[4]   "APT\\0"
    int32     header size (540)
    int32     header version (2)
    uint16[256] original file name (UTF-16)
    uint64    creation time (Windows FILETIME)
    uint64    ion count

Then any number of sections, each with a 148 B header
    char[4]   "SEC\\0"
    int32     header size
    int32     header version
    uint16[32] section name (UTF-16), e.g. "Mass", "Position", "XDet_mm"
    int32     section version
    uint32    relationship type (1 = one record per ion)
    uint32    record type
    uint32    record data type (1 int, 2 uint, 3 float)
    int32     data type size in bits
    int32     record size in bytes
    uint16[16] unit (UTF-16)
    uint64    record count
    uint64    byte count of the data block

The "Position" section has six float32 (bounding box) between header and data.

This reader is generic: it lists every section and decodes any section whose
data type it understands, instead of only a fixed whitelist. It has not yet
been checked against a real AP Suite file in this project; please report a
file that fails.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

FILE_HEADER = np.dtype(
    [
        ("signature", "u1", 4),
        ("header_size", "<i4"),
        ("header_version", "<i4"),
        ("filename", "<u2", 256),
        ("creation_time", "<u8"),
        ("ion_count", "<u8"),
    ]
)

SECTION_HEADER = np.dtype(
    [
        ("signature", "u1", 4),
        ("header_size", "<i4"),
        ("header_version", "<i4"),
        ("name", "<u2", 32),
        ("section_version", "<i4"),
        ("relationship", "<u4"),
        ("record_type", "<u4"),
        ("data_type", "<u4"),
        ("type_bits", "<i4"),
        ("record_size", "<i4"),
        ("unit", "<u2", 16),
        ("record_count", "<u8"),
        ("byte_count", "<u8"),
    ]
)

_EXTRA_BYTES = {"Position": 24}  # bounding box floats before the data


def _utf16(arr: np.ndarray) -> str:
    return "".join(chr(c) for c in arr if c)


@dataclass
class AptSection:
    name: str
    unit: str
    data_type: int
    type_bits: int
    record_size: int
    record_count: int
    byte_count: int
    data_offset: int

    @property
    def numpy_dtype(self) -> np.dtype | None:
        nbytes = self.type_bits // 8
        kind = {1: "i", 2: "u", 3: "f"}.get(self.data_type)
        if kind is None or nbytes not in (1, 2, 4, 8):
            return None
        return np.dtype(f"<{kind}{nbytes}")

    @property
    def width(self) -> int:
        dt = self.numpy_dtype
        return self.record_size // dt.itemsize if dt is not None else 0


class AptFile:
    """Lazy reader: parses the section table, reads data on request (memory-mapped)."""

    def __init__(self, path: str | os.PathLike):
        self.path = os.fspath(path)
        self.sections: dict[str, AptSection] = {}
        with open(self.path, "rb") as fp:
            hdr = np.fromfile(fp, FILE_HEADER, count=1)[0]
            if bytes(hdr["signature"]) != b"APT\0":
                raise ValueError(f"{self.path} is not an APT6 file (bad signature)")
            self.ion_count = int(hdr["ion_count"])
            self.original_name = _utf16(hdr["filename"])
            fp.seek(int(hdr["header_size"]))
            size = os.path.getsize(self.path)
            while fp.tell() + SECTION_HEADER.itemsize <= size:
                start = fp.tell()
                sec = np.fromfile(fp, SECTION_HEADER, count=1)[0]
                if bytes(sec["signature"]) != b"SEC\0":
                    raise ValueError(f"Bad section signature at byte {start}")
                name = _utf16(sec["name"])
                data_offset = start + int(sec["header_size"]) + _EXTRA_BYTES.get(name, 0)
                self.sections[name] = AptSection(
                    name=name,
                    unit=_utf16(sec["unit"]),
                    data_type=int(sec["data_type"]),
                    type_bits=int(sec["type_bits"]),
                    record_size=int(sec["record_size"]),
                    record_count=int(sec["record_count"]),
                    byte_count=int(sec["byte_count"]),
                    data_offset=data_offset,
                )
                fp.seek(data_offset + int(sec["byte_count"]))

    def __repr__(self) -> str:
        names = ", ".join(self.sections)
        return f"AptFile({self.path!r}, ions={self.ion_count}, sections=[{names}])"

    def read(self, name: str) -> np.ndarray:
        """Return one section as an (n,) or (n, k) array."""
        sec = self.sections[name]
        dt = sec.numpy_dtype
        if dt is None:
            raise NotImplementedError(f"Section {name!r} has unsupported data type {sec.data_type}/{sec.type_bits}")
        n = sec.byte_count // sec.record_size
        arr = np.memmap(self.path, dtype=dt, mode="r", offset=sec.data_offset, shape=(n * sec.width,))
        arr = np.asarray(arr).astype(dt.newbyteorder("="))
        return arr if sec.width == 1 else arr.reshape(n, sec.width)


# AP Suite section name -> our column name
_COLUMN_MAP = {
    "Mass": "mass",
    "tof": "tof",
    "Voltage": "v_dc",
    "pulse": "v_pulse",
    "XDet_mm": "det_x",
    "YDet_mm": "det_y",
    "Multiplicity": "multiplicity",
    "pulseDelta": "delta_pulse",
    "rTip": "r_tip",
    "zApex": "z_apex",
}


def read_apt(path: str | os.PathLike, sections: list[str] | None = None) -> pd.DataFrame:
    """Read an .apt file into a DataFrame using this package's column names.

    By default reads mass, positions, detector coordinates, voltages, tof and
    multiplicity when present. Pass ``sections`` to choose AP Suite section names.
    """
    f = AptFile(path)
    wanted = sections or [s for s in ("Mass", "Position", "XDet_mm", "YDet_mm", "Detector Coordinates",
                                      "tof", "Voltage", "pulse", "Multiplicity", "pulseDelta", "rTip")
                          if s in f.sections]
    out: dict[str, np.ndarray] = {}
    for name in wanted:
        data = f.read(name)
        if name == "Position":
            out["x"], out["y"], out["z"] = data[:, 0], data[:, 1], data[:, 2]
        elif name == "Detector Coordinates" and data.ndim == 2:
            out.setdefault("det_x", data[:, 0])
            out.setdefault("det_y", data[:, 1])
        else:
            out[_COLUMN_MAP.get(name, name)] = data if data.ndim == 1 else data[:, 0]
    return pd.DataFrame(out)
