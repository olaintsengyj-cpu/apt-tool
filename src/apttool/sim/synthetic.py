"""Turn a shape-evolution run into a synthetic APT dataset with known ground truth.

For every step, the volume evaporated from each surface panel becomes ions
(volume / atomic volume of its phase), placed on that panel at a random
azimuth. Their detector angle comes from the step's trajectory map
(launch arc length -> final flight angle), interpolated in arc length.
Ions inside one step are shuffled (they leave the surface simultaneously).

The result has the columns the reconstruction functions expect
(theta, theta_x, theta_y, volume, ion, n_atoms, seq) plus the true positions
x_true, y_true, z_true. ``fraction`` < 1 keeps a random subset of ions and
scales their ``volume`` up so reconstructed depths stay right.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .bem_axisym import Panels


def synthesize(run_dir: str | Path, fraction: float = 0.05, seed: int = 0) -> pd.DataFrame:
    run = Path(run_dir)
    meta = json.loads((run / "meta.json").read_text())
    names = [m["name"] for m in meta["specimen"]]
    omegas = np.array([m["atomic_volume"] for m in meta["specimen"]])
    rng = np.random.default_rng(seed)
    files = sorted(run.glob("step_*.npz"))
    last_map = None
    parts = []
    for f in files:
        d = np.load(f)
        if "map_s" in d:
            last_map = (d["map_s"], d["map_theta_det"])
        if last_map is None:
            raise ValueError("the first step has no trajectory map; run with trajectories=True")
        p = Panels.from_profile(d["r"], d["z"])
        n_exp = d["volume"] / omegas[d["phase"]] * fraction
        n = rng.poisson(n_exp)
        if n.sum() == 0:
            continue
        idx = np.repeat(np.arange(p.n), n)
        u = rng.random(len(idx))
        r = p.r0[idx] + u * (p.r1[idx] - p.r0[idx])
        z = p.z0[idx] + u * (p.z1[idx] - p.z0[idx])
        s0 = np.concatenate([[0], np.cumsum(p.length)])[:-1]
        s = s0[idx] + u * p.length[idx]
        th = np.interp(s, last_map[0], last_map[1])
        phi = rng.random(len(idx)) * 2 * np.pi
        order = rng.permutation(len(idx))
        ph = d["phase"][idx]
        parts.append(pd.DataFrame({
            "x_true": (r * np.cos(phi))[order], "y_true": (r * np.sin(phi))[order], "z_true": z[order],
            "theta": th[order],
            "theta_x": np.arctan(np.tan(th) * np.cos(phi))[order],
            "theta_y": np.arctan(np.tan(th) * np.sin(phi))[order],
            "volume": (omegas[ph] / fraction)[order],
            "phase": ph[order],
            "step": int(f.stem.split("_")[1]),
        }))
    df = pd.concat(parts, ignore_index=True)
    df["ion"] = pd.Categorical.from_codes(df.pop("phase"), categories=names)
    df["n_atoms"] = np.int16(1)
    df["seq"] = np.arange(1, len(df) + 1, dtype=np.int64)
    return df


def evaporation_sequence_map(run_dir: str | Path, r: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Cumulative number of evaporated ions (seq) at which each (r, z) point left the tip.

    ``r``, ``z`` are 1-D grid axes; returns an array of shape (len(z), len(r)),
    NaN where the material was never evaporated during the run. A point counts
    as evaporated in step k once it lies above that step's new surface.
    Counts every ion from the whole surface (not only the detector ROI).
    """
    run = Path(run_dir)
    meta = json.loads((run / "meta.json").read_text())
    omegas = np.array([m["atomic_volume"] for m in meta["specimen"]])
    R, Z = np.meshgrid(np.asarray(r, float), np.asarray(z, float))
    seq = np.full(R.shape, np.nan)
    total = 0.0
    for f in sorted(run.glob("step_*.npz")):
        d = np.load(f)
        total += float(np.sum(d["volume"] / omegas[d["phase"]]))
        rn, zn = d["r_next"], d["z_next"]
        # surface height as a function of r (profile r is monotonic on the cap/shank)
        zs = np.interp(R, rn, zn, right=-np.inf)
        newly = np.isnan(seq) & (Z > zs)
        seq[newly] = total
    # points above the initial surface were never material
    d0 = np.load(sorted(run.glob("step_*.npz"))[0])
    above0 = Z > np.interp(R, d0["r"], d0["z"], right=-np.inf)
    seq[above0] = np.nan
    return seq
