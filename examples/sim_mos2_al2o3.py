"""2D axisymmetric field-evaporation simulation of a MoS2 layer on Al2O3.

Starting parameters are placeholders (no reliable literature values found):
  MoS2  F_evap 20 V/nm, Al2O3 F_evap 30 V/nm. Change them in MATERIALS.

The run is resumable (one file per step in OUT); about 20 s and < 0.3 GB.
On the laptop, launch through mem-gate:

    python "%USERPROFILE%\\tools\\memgate\\mem_gate.py" run --est 1GB --tag sim-mos2 --resumable -- ^
        python -I examples\\sim_mos2_al2o3.py sim_out

Then it builds synthetic APT data from the run, reconstructs it with Bas and
prints how far the reconstructed depths are from the truth.
"""
import sys
from pathlib import Path

import numpy as np

import apttool as at
from apttool.sim import EvolutionConfig, LayeredSpecimen, Material, run_evolution, synthesize

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "sim_out")
MATERIALS = [Material("MoS2", evaporation_field=20.0, atomic_volume=0.0215),
             Material("Al2O3", evaporation_field=30.0, atomic_volume=0.0094)]
INTERFACE_Z = -8.0          # nm below the initial apex
CFG = EvolutionConfig(radius=30, shank_angle_deg=10, n_active=120, n_steps=500)

run_evolution(LayeredSpecimen(MATERIALS, [INTERFACE_Z]), CFG, OUT, n_traj=12, traj_every=10)

# shape and magnification along the run
print("\nstep   apex z   apex R   ICF")
for f in sorted(OUT.glob("step_*.npz"))[::50]:
    d = np.load(f)
    r, z = d["r"], d["z"]
    sel = r < 8
    R = -1 / (2 * np.polyfit(r[sel] ** 2, z[sel], 1)[0])
    icf = np.median(d["map_theta_launch"][1:] / d["map_theta_det"][1:]) if "map_s" in d else float("nan")
    print(f"{f.stem[5:]}  {z[0]:7.2f}  {R:7.1f}  {icf:5.2f}")

# synthetic data -> Bas reconstruction (detector ROI tan(theta) <= 0.35)
df = synthesize(OUT, fraction=0.05)
df = df[at.circular_roi(df, 0.35)].reset_index(drop=True)
rec = at.bas_reconstruction(df, r0=CFG.radius, icf=1.15, eta=1.0, tan_max=0.35, alpha_deg=CFG.shank_angle_deg)
near = np.hypot(df.x_true, df.y_true) < 5
print("\nnear the axis      true depth      Bas depth")
for name in ("MoS2", "Al2O3"):
    s = near & (df.ion == name)
    print(f"{name:6s}  {(-df.z_true[s]).min():6.1f} .. {(-df.z_true[s]).max():5.1f}   "
          f"{rec.z[s].quantile(.01):6.1f} .. {rec.z[s].quantile(.99):5.1f}")

try:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5))
    for f in sorted(OUT.glob("step_*.npz"))[::25]:
        d = np.load(f)
        ax.plot(d["r"], d["z"], lw=0.8, color=plt.cm.viridis(int(f.stem[5:]) / CFG.n_steps))
    ax.axhline(INTERFACE_Z, color="k", ls="--", lw=0.8)
    ax.set_xlim(0, 60); ax.set_ylim(-40, 5); ax.set_aspect(1)
    ax.set_xlabel("r (nm)"); ax.set_ylabel("z (nm)")
    fig.savefig(OUT / "profiles.png", dpi=200, bbox_inches="tight")
    print(f"\nprofiles plot: {OUT / 'profiles.png'}")
except ImportError:
    pass
