"""ICF profile from a shape-evolution run: how the image compression varies across
the detector and with depth.

For each traced ion (every 10th step) the launch point has a surface-normal angle
theta_n (the "crystallographic" angle: for a hemisphere it equals the angle about
the sphere centre) and a final flight angle theta_D. Local ICF = theta_n / theta_D.
The ICF is plotted against theta_D for several apex depths, together with
r(theta_D), the lateral position each detector angle images.

    python examples/icf_profile.py OUT LABEL1=SIM_DIR1 [LABEL2=SIM_DIR2 ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
runs = [a.split("=", 1) for a in sys.argv[2:]]
TH_MAX = np.arctan(0.35)


def profile(sim: Path):
    meta = json.loads((sim / "meta.json").read_text())
    out = []
    for f in sorted(sim.glob("step_*.npz")):
        d = np.load(f)
        if "map_s" not in d:
            continue
        r, z = d["r"], d["z"]
        s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(r), np.diff(z)))])
        # surface-normal angle along the profile (from the tangent)
        tr = np.gradient(r, s); tz = np.gradient(z, s)
        # normal vector n = (dz/ds, -dr/ds) pointing outwards for a profile going apex -> shank
        nr, nz = -tz, tr
        nr, nz = (nr, nz) if nz.mean() >= 0 else (-nr, -nz)
        th_n = np.arctan2(nr, nz)
        ms, thd = d["map_s"], d["map_theta_det"]
        thn = np.interp(ms, s, th_n); rl = np.interp(ms, s, r)
        out.append(dict(step=int(f.stem[-5:]), depth=float(-z[0]), theta_D=thd, theta_n=thn, r=rl))
    return meta, out


fig_data = {}
for label, sim in runs:
    meta, prof = profile(Path(sim))
    fig_data[label] = (meta, prof)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

n = len(fig_data)
fig, axs = plt.subplots(2, n, figsize=(4.6 * n, 7.2), squeeze=False, sharex=True)
summary = {}
for j, (label, (meta, prof)) in enumerate(fig_data.items()):
    interface = -meta["boundaries"][0]
    depths = np.array([p["depth"] for p in prof])
    targets = [0, interface * 0.5, interface, interface + 3, interface + 8, depths.max()]
    cmap = plt.get_cmap("viridis")
    summary[label] = []
    for k, t in enumerate(targets):
        p = prof[int(np.argmin(np.abs(depths - t)))]
        m = (p["theta_D"] > 0.01) & (p["theta_D"] <= 1.3 * TH_MAX)
        c = cmap(k / (len(targets) - 1))
        axs[0, j].plot(p["theta_D"][m], p["theta_n"][m] / p["theta_D"][m], "o-", ms=3, color=c,
                       label=f"apex depth {p['depth']:.1f} nm")
        axs[1, j].plot(p["theta_D"][m], p["r"][m], "o-", ms=3, color=c)
        summary[label].append(dict(depth=round(p["depth"], 2), theta_D=np.round(p["theta_D"][m], 3).tolist(),
                                   icf=np.round(p["theta_n"][m] / p["theta_D"][m], 2).tolist(),
                                   r=np.round(p["r"][m], 2).tolist()))
    for i in range(2):
        axs[i, j].axvline(TH_MAX, color="grey", ls=":", lw=0.8)
    axs[0, j].set_title(f"{label}\n(MoS$_2$/sapphire interface at {interface:g} nm)", fontsize=9)
    axs[0, j].set_ylim(0.8, 3.2); axs[0, j].legend(fontsize=7)
    axs[1, j].set_xlabel("detector angle θ_D (rad)")
axs[0, 0].set_ylabel("local ICF = θ_normal / θ_D")
axs[1, 0].set_ylabel("lateral position imaged r (nm)")
fig.suptitle("ICF profile from the simulation (dotted: edge of the detector ROI, tan θ = 0.35); R0 = 30 nm", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "icf_profile.png", dpi=150)
(OUT / "icf_profile.json").write_text(json.dumps(summary, indent=1))
print("saved", OUT / "icf_profile.png")
