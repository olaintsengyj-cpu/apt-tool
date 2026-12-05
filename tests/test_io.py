import struct

import numpy as np
import pandas as pd
import pytest

import apttool as at


def _epos_df(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(size=n).astype(np.float32) for c in
                       ["x", "y", "z", "mass", "tof", "v_dc", "v_pulse", "det_x", "det_y"]})
    df["delta_pulse"] = rng.integers(0, 100, n).astype(np.uint32)
    df["multiplicity"] = rng.integers(0, 3, n).astype(np.uint32)
    return df


def test_pos_roundtrip(tmp_path):
    df = _epos_df()[["x", "y", "z", "mass"]]
    at.write_pos(tmp_path / "a.pos", df)
    back = at.read_pos(tmp_path / "a.pos")
    pd.testing.assert_frame_equal(back, df.astype(np.float32))


def test_epos_roundtrip_and_matches_struct(tmp_path):
    df = _epos_df()
    at.write_epos(tmp_path / "a.epos", df)
    back = at.read_epos(tmp_path / "a.epos")
    for c in df.columns:
        np.testing.assert_array_equal(back[c].to_numpy(), df[c].to_numpy())
    # cross-check against the original struct-based reader layout
    raw = (tmp_path / "a.epos").read_bytes()
    first = struct.unpack(">9f2I", raw[:44])
    assert first[3] == pytest.approx(back["mass"][0])
    assert first[10] == back["multiplicity"][0]


def test_epos_slice(tmp_path):
    df = _epos_df()
    at.write_epos(tmp_path / "a.epos", df)
    part = at.read_epos(tmp_path / "a.epos", count=10, offset=5)
    np.testing.assert_array_equal(part["mass"].to_numpy(), df["mass"].to_numpy()[5:15])


def test_bad_size(tmp_path):
    (tmp_path / "bad.pos").write_bytes(b"\0" * 17)
    with pytest.raises(ValueError):
        at.read_pos(tmp_path / "bad.pos")


def _write_apt(path, mass, pos, detx, dety):
    n = len(mass)
    hdr = np.zeros(1, at.io.apt.FILE_HEADER)
    hdr["signature"] = list(b"APT\0"); hdr["header_size"] = 540; hdr["header_version"] = 2
    hdr["ion_count"] = n
    def sec(name, unit, data, extra=b""):
        s = np.zeros(1, at.io.apt.SECTION_HEADER)
        s["signature"] = list(b"SEC\0"); s["header_size"] = 148; s["header_version"] = 2
        s["name"][0][:len(name)] = [ord(c) for c in name]
        s["unit"][0][:len(unit)] = [ord(c) for c in unit]
        s["relationship"] = 1; s["record_type"] = 1; s["data_type"] = 3; s["type_bits"] = 32
        s["record_size"] = data.shape[1] * 4 if data.ndim == 2 else 4
        s["record_count"] = n; s["byte_count"] = data.astype("<f4").nbytes
        return s.tobytes() + extra + data.astype("<f4").tobytes()
    with open(path, "wb") as f:
        f.write(hdr.tobytes())
        f.write(sec("Mass", "Da", mass))
        f.write(sec("Position", "nm", pos, extra=np.zeros(6, "<f4").tobytes()))
        f.write(sec("XDet_mm", "mm", detx))
        f.write(sec("YDet_mm", "mm", dety))


def test_apt_synthetic(tmp_path):
    rng = np.random.default_rng(1)
    n = 500
    mass, pos = rng.random(n) * 100, rng.normal(size=(n, 3))
    detx, dety = rng.normal(size=n), rng.normal(size=n)
    _write_apt(tmp_path / "a.apt", mass, pos, detx, dety)
    f = at.AptFile(tmp_path / "a.apt")
    assert set(f.sections) == {"Mass", "Position", "XDet_mm", "YDet_mm"}
    df = at.read_apt(tmp_path / "a.apt")
    np.testing.assert_allclose(df["mass"], mass.astype(np.float32))
    np.testing.assert_allclose(df[["x", "y", "z"]].to_numpy(), pos.astype(np.float32))
    np.testing.assert_allclose(df["det_y"], dety.astype(np.float32))


RRNG = """[Ions]
Number=2
Ion1=Mo
Ion2=S
[Ranges]
Number=3
Range1=31.8 32.2 Vol:0.02 S:1 Color:FFFF00
Range2=63.3 63.6 Vol:0.04137 Mo:1 S:1 Color:FF0000
Range3=79.3 79.5 Vol:0.06715 Mo:1 S:2 Color:FFC800
"""

RNG = """2 2
Mo
Mo 1.0 0.0 0.0
S
S 1.0 1.0 0.0
------------------- Mo S
. 31.8 32.2 0 1
. 79.3 79.5 1 2
"""


def test_rrng(tmp_path):
    p = tmp_path / "a.rrng"; p.write_text(RRNG)
    r = at.read_rrng(p)
    assert list(r["ion"]) == ["S", "MoS", "MoS2"]
    assert list(r["n_atoms"]) == [1, 2, 3]
    assert r["volume"].iloc[2] == pytest.approx(0.06715)


def test_rng(tmp_path):
    p = tmp_path / "a.rng"; p.write_text(RNG)
    r = at.read_rng(p)
    assert list(r["ion"]) == ["S", "MoS2"]
    assert r["color"].iloc[0] == "FFFF00"


def test_ranging_preserves_order(tmp_path):
    p = tmp_path / "a.rrng"; p.write_text(RRNG)
    r = at.read_rrng(p)
    df = pd.DataFrame({"mass": [79.4, 10.0, 32.0, 63.4, 32.2]})
    out = at.range_ions(df, r)
    assert list(out["seq"]) == [1, 3, 4]          # 10.0 unranged, 32.2 on the (exclusive) bound
    assert list(out["ion"]) == ["MoS2", "S", "MoS"]
    assert list(out["n_atoms"]) == [3, 1, 2]
    comp = at.composition(out, r)
    assert comp["S"] == pytest.approx(100 * 4 / 6)
