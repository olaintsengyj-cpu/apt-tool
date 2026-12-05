"""Bas and FaCt reconstructions of the R5100_00391 MoS2 run with the notebook parameters.

Takes about 20 s and peaks around 1.1 GB for 5 M ions (measured). On the laptop, run through mem-gate:

    python "%USERPROFILE%\\tools\\memgate\\mem_gate.py" run --est 2GB --tag fact-mos2 -- ^
        python -I examples\\fact_mos2.py "D:\\path\\to\\data" out

Writes out/bas.pos and out/fact.pos (evaporation order).
"""
import sys
from pathlib import Path

import numpy as np

import apttool as at

data = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "out"); out.mkdir(exist_ok=True)

TAN_MAX, ETA, ICF, ALPHA, BINS = 0.35, 0.52, 1.65, 10, 165
OMEGA_FACET = 0.0085          # cancels out of the facet depth (b uses icf^2)
R0 = 105                      # fitted with the old RRNG volumes; re-fit with the per-atom volumes

df = at.load_apsuite_pair(data / "R5100_00391-icf130-250126.CSV", data / "R5100_00391-icf100-250126.CSV",
                          nrows=5_000_000)
# ion volumes from per-atom volumes of each phase (molecular ions add up their atoms)
ranges = at.volumes_from_atoms(at.read_rrng(data / "MoS2-391-250126.RRNG"), at.ATOM_VOLUMES_MOS2_SAPPHIRE)
df = at.range_ions(df, ranges)
df = df[at.circular_roi(df, TAN_MAX)].reset_index(drop=True)

bas = at.bas_reconstruction(df, r0=60, icf=ICF, eta=ETA, tan_max=TAN_MAX, alpha_deg=ALPHA)

# regular grid: bin index, facet position and bin area are consistent; para from real bin size
grid = at.DetectorGrid.regular(TAN_MAX, BINS)
facets = [at.Facet(theta0=0.04, tilt=0.17 * ICF, phi0=np.pi / 4),
          at.Facet(theta0=-0.38, tilt=0.5 * ICF, phi0=5 * np.pi / 4)]
n_seq = at.facet_sequence(grid, facets, R0=R0, icf=ICF, eta=ETA, tan_max=TAN_MAX, omega=OMEGA_FACET)
z0 = at.facet_initial_depth(n_seq, R0=R0, icf=ICF, eta=ETA, tan_max=TAN_MAX, omega=OMEGA_FACET)
fact, state = at.fact_reconstruction(df, grid, r0=R0, icf=ICF, eta=ETA, alpha_deg=ALPHA, z_initial=z0)
# to reproduce the original notebook exactly instead:
#   grid = at.DetectorGrid.notebook(df.theta_x.values, df.theta_y.values, BINS, TAN_MAX)
#   para = (BINS + 1) ** 2 / (4 * ETA * ICF**2 * TAN_MAX**2)  -> fact_reconstruction(..., para=para)

for name, rec in (("bas", bas), ("fact", fact)):
    at.write_pos(out / f"{name}.pos", rec[["x", "y", "z"]].assign(mass=df["mass"].to_numpy()))
    print(name, "depth range", rec.z.min().round(1), rec.z.max().round(1), "nm")
