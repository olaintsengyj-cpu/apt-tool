"""Does a monolayer that is harder to evaporate than its surroundings get eaten
from the edge inward, trail in the sequence and leave a low-density spot on the
detector (as in the real MoS2 data)?

2D axisymmetric conductor tip: cap (Au stand-in) / 0.65 nm MoS2 / Al2O3.
    python -I examples/monolayer_consumption.py OUT F_MOS2 [F_CAP] [CAP_DEPTH]
Resumable (one file per step). Cloud/laptop: < 0.5 GB, a few minutes.
"""
import json, sys
from pathlib import Path
import numpy as np
from apttool.sim import EvolutionConfig, LayeredSpecimen, Material, run_evolution, synthesize

OUT = Path(sys.argv[1]); F_MOS2 = float(sys.argv[2])
F_CAP = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0
CAP = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
THICK = 0.65
mats = [Material("cap", evaporation_field=F_CAP, atomic_volume=0.017),
        Material("MoS2", evaporation_field=F_MOS2, atomic_volume=0.0175),
        Material("Al2O3", evaporation_field=30.0, atomic_volume=0.0085)]
cfg = EvolutionConfig(radius=30, shank_angle_deg=10, n_active=160, n_steps=360, step_nm=0.05)
run_evolution(LayeredSpecimen(mats, [-CAP, -CAP - THICK]), cfg, OUT, n_traj=12, traj_every=5)

df = synthesize(OUT, fraction=0.05)
seq = df["seq"].to_numpy(); t = np.hypot(np.tan(df.theta_x), np.tan(df.theta_y)).to_numpy()
mo = (df.ion == "MoS2").to_numpy()
seq_m = seq / len(df)  # fraction of the run
edges = np.linspace(0, 0.35, 8)
prof = []
for a, b in zip(edges[:-1], edges[1:]):
    s = mo & (t >= a) & (t < b)
    if s.sum() < 20:
        continue
    q = np.quantile(seq[s], [0.1, 0.5, 0.9])
    prof.append(dict(tan=round((a + b) / 2, 3), n=int(s.sum()), t10=int(q[0]), t50=int(q[1]), t90=int(q[2])))
# centre / ring ion density along the run
ed = np.linspace(0, len(df), 41).astype(int); dens = []
for a, b in zip(ed[:-1], ed[1:]):
    s = (seq >= a) & (seq < b)
    c = (s & (t < 0.05)).sum() / (np.pi * 0.05**2); r = (s & (t > 0.15) & (t < 0.2)).sum() / (np.pi * (0.2**2 - 0.15**2))
    dens.append(dict(seq=int((a + b) / 2), ratio=round(float(c / max(r, 1)), 3),
                     mo_per_ion_centre=round(float(mo[s & (t < 0.05)].mean()) if (s & (t < 0.05)).any() else 0, 3)))
q = np.quantile(seq[mo], [0.05, 0.5, 0.95]) if mo.any() else [0, 0, 0]
rep = dict(F_MoS2=F_MOS2, F_cap=F_CAP, cap_depth=CAP, n_ions=len(df), n_MoS2=int(mo.sum()),
           MoS2_seq_5_50_95=[int(x) for x in q], radial=prof, centre_density=dens)
json.dump(rep, open(OUT / "consumption.json", "w"), indent=1)
print(json.dumps({k: v for k, v in rep.items() if k != "centre_density"}, indent=1))
