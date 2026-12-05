"""Assign ions to mass ranges (vectorised).

Replaces the notebook loop that filtered the DataFrame once per range and
re-concatenated: this keeps the original evaporation order, which the
reconstruction depends on, and runs in O(n log m).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def check_overlaps(ranges: pd.DataFrame) -> pd.DataFrame:
    """Return pairs of ranges that overlap (empty DataFrame if none)."""
    r = ranges.sort_values("lower", ignore_index=True)
    bad = r["lower"].to_numpy()[1:] < r["upper"].to_numpy()[:-1]
    idx = np.nonzero(bad)[0]
    return pd.DataFrame({"first": r["ion"].to_numpy()[idx], "second": r["ion"].to_numpy()[idx + 1],
                         "first_upper": r["upper"].to_numpy()[idx], "second_lower": r["lower"].to_numpy()[idx + 1]})


def assign_ranges(mass: np.ndarray, ranges: pd.DataFrame) -> np.ndarray:
    """Index into ``ranges`` (sorted by lower) for each mass, or -1 if unranged.

    Bounds are exclusive on both sides, matching the original notebook
    (``lower < m < upper``).
    """
    r = ranges.sort_values("lower", ignore_index=True)
    overlaps = check_overlaps(r)
    if len(overlaps):
        warnings.warn(f"{len(overlaps)} overlapping ranges; the lower one wins:\n{overlaps}")
    lower = r["lower"].to_numpy()
    upper = r["upper"].to_numpy()
    mass = np.asarray(mass)
    idx = np.searchsorted(lower, mass, side="right") - 1
    ok = (idx >= 0)
    ok[ok] &= (mass[ok] > lower[idx[ok]]) & (mass[ok] < upper[idx[ok]])
    idx[~ok] = -1
    return idx


def range_ions(df: pd.DataFrame, ranges: pd.DataFrame, drop_unranged: bool = True,
               mass_col: str = "mass") -> pd.DataFrame:
    """Add ``ion``, ``n_atoms`` and ``volume`` columns to an ion table.

    ``n_atoms`` is the atom count of the molecular ion (the notebook's
    ``occupied``), ``volume`` the atomic volume per ion in nm^3 (``vol``).
    Order of ions is preserved. With ``drop_unranged`` unranged ions are removed.
    """
    r = ranges.sort_values("lower", ignore_index=True)
    idx = assign_ranges(df[mass_col].to_numpy(), r)
    out = df.copy()
    if "seq" not in out.columns:
        out["seq"] = np.arange(1, len(out) + 1, dtype=np.int64)
    safe = np.where(idx >= 0, idx, 0)
    out["ion"] = pd.Categorical(np.where(idx >= 0, r["ion"].to_numpy()[safe], "unranged"))
    out["n_atoms"] = np.where(idx >= 0, r["n_atoms"].to_numpy()[safe], 0).astype(np.int16)
    out["volume"] = np.where(idx >= 0, r["volume"].to_numpy()[safe], 0.0).astype(np.float64)
    if drop_unranged:
        out = out[idx >= 0].reset_index(drop=True)
    return out


def composition(df: pd.DataFrame, ranges: pd.DataFrame, decompose: bool = True) -> pd.Series:
    """Atomic (decompose=True) or ionic composition in at.% of a ranged table."""
    counts = df["ion"].value_counts()
    counts = counts[counts.index != "unranged"]
    if not decompose:
        return 100 * counts / counts.sum()
    comp_of = {row.ion: row.composition for row in ranges.itertuples()}
    atoms: dict[str, float] = {}
    for ion, n in counts.items():
        for el, k in comp_of.get(ion, {}).items():
            atoms[el] = atoms.get(el, 0) + k * n
    s = pd.Series(atoms, dtype=float)
    return (100 * s / s.sum()).sort_values(ascending=False)


# Atomic volumes per atom (nm^3) agreed for the MoS2 / sapphire / Au work
# (2026-12-05): sapphire Al and O 0.0085, MoS2 Mo and S 0.0175, Au 0.0170.
ATOM_VOLUMES_MOS2_SAPPHIRE = {"Al": 0.0085, "O": 0.0085, "Mo": 0.0175, "S": 0.0175, "Au": 0.0170}


def volumes_from_atoms(ranges: pd.DataFrame, atom_volume: dict[str, float],
                       keep_missing: bool = True) -> pd.DataFrame:
    """Set each range's ion volume to the sum of its atoms' volumes.

    A molecular ion gets sum(n_el * atom_volume[el]); e.g. MoS2 -> 0.0175 * 3.
    Ranges with an element missing from ``atom_volume`` keep the volume from
    the range file (``keep_missing=True``) or raise ``KeyError``.
    Returns a copy; the original range-file value is kept in ``volume_file``.
    """
    out = ranges.copy()
    out["volume_file"] = out["volume"]
    vols = []
    for comp, old in zip(out["composition"], out["volume"]):
        missing = [el for el in comp if el not in atom_volume]
        if missing:
            if not keep_missing:
                raise KeyError(f"no atomic volume for {missing}")
            vols.append(old)
        else:
            vols.append(sum(n * atom_volume[el] for el, n in comp.items()))
    out["volume"] = vols
    return out
