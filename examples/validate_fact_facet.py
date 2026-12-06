"""Known-answer test under the FaCt paper's own assumptions.

Assumptions simulated (as in the manuscript):
* the initial evaporation surface is a hemisphere carrying one planar facet,
  the MoS2/sapphire interface exposed after the cap layer left;
* no difference in evaporation field between materials (all 30 V/nm) and a
  conducting tip, so the image compression stays nearly constant.

The MoS2 layer (THICKNESS nm) sits right below the facet plane (FACET_DEPTH nm
below the virtual hemisphere apex). Reconstructions compared against the truth:
  Bas            global spherical protocol (knows nothing about the facet)
  FaCt-facet     FaCt with the true facet as initial surface
  FaCt-sphere    FaCt with a spherical initial surface (z_initial = 0)
Depths are measured from the virtual hemisphere apex; Bas starts at 0 at its
first ion, so its offset is reported separately.

    python "%USERPROFILE%\\tools\\memgate\\mem_gate.py" run --est 1GB --tag fact-facet --resumable -- ^
        python -I examples\\validate_fact_facet.py facet_out 5 2
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

import apttool as at
from apttool.sim import EvolutionConfig, LayeredSpecimen, Material, run_evolution, synthesize

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "facet_out"); OUT.mkdir(exist_ok=True)
FACET_DEPTH = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
THICKNESS = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
R0, ALPHA, TAN_MAX, BINS, F = float(os.environ.get("R0", 30.0)), 10.0, 0.35, 41, 30.0
TOP, BOTTOM = -FACET_DEPTH, -FACET_DEPTH - THICKNESS

spec = LayeredSpecimen([Material("MoS2", F, 0.0175), Material("Al2O3", F, 0.0085)], [BOTTOM])
cfg = EvolutionConfig(radius=R0, shank_angle_deg=ALPHA, n_active=int(os.environ.get("N_ACTIVE", 200)), facet_depth=FACET_DEPTH,
                      n_steps=int((FACET_DEPTH + THICKNESS + 20 * R0 / 30) / 0.05))
run_evolution(spec, cfg, OUT / "sim", n_traj=12, traj_every=10, progress=False)

steps = sorted((OUT / "sim").glob("step_*.npz"))
d_late = np.load(steps[-1 - (len(steps) - 1) % 10])
ICF = float(np.median(d_late["map_theta_launch"][1:4] / d_late["map_theta_det"][1:4]))   # bulk value

df = synthesize(OUT / "sim", fraction=float(os.environ.get("FRACTION", 0.1)), seed=int(os.environ.get("SEED", 1)))
df_all = df
in_fov = at.circular_roi(df_all, TAN_MAX)
out_fov = df_all[~in_fov]          # evaporated but missed the detector ROI (shown grey)
df = df_all[in_fov].reset_index(drop=True)
truth_depth = -df["z_true"].to_numpy()
is_top = (df["ion"] == "MoS2").to_numpy().astype(float)

recs = {"Bas": at.bas_reconstruction(df, r0=R0, icf=ICF, eta=1.0, tan_max=TAN_MAX, alpha_deg=ALPHA)}
grid = at.DetectorGrid.regular(TAN_MAX, BINS)
theta0 = float(np.arccos(1 - FACET_DEPTH / R0))
n_seq = at.facet_sequence(grid, [at.Facet(theta0=theta0, tilt=0.0, phi0=0.0)], R0, ICF, 1.0, TAN_MAX, 0.0085)
z0 = at.facet_initial_depth(n_seq, R0, ICF, 1.0, TAN_MAX, 0.0085)
recs["FaCt-facet"], _ = at.fact_reconstruction(df, grid, r0=R0, icf=ICF, eta=1.0, alpha_deg=ALPHA, z_initial=z0)
recs["FaCt-sphere"], _ = at.fact_reconstruction(df, grid, r0=R0, icf=ICF, eta=1.0, alpha_deg=ALPHA)


def layer_profile(r_axis, depth, is_top, r_edges):
    """Top and bottom of the MoS2 layer (5th/95th percentile depth) per radial bin."""
    top, bot = [], []
    for lo, hi in zip(r_edges[:-1], r_edges[1:]):
        sel = (r_axis >= lo) & (r_axis < hi) & (is_top > 0)
        if sel.sum() < 30:
            top.append(np.nan); bot.append(np.nan); continue
        top.append(np.quantile(depth[sel], 0.05)); bot.append(np.quantile(depth[sel], 0.95))
    return np.array(top), np.array(bot)


r_edges = np.linspace(0, 24, 9); r_mid = 0.5 * (r_edges[1:] + r_edges[:-1])
t_top, t_bot = layer_profile(np.hypot(df.x_true, df.y_true).to_numpy(), truth_depth, is_top, r_edges)
report = {"facet_depth": FACET_DEPTH, "thickness": THICKNESS, "ICF_used": round(ICF, 3), "n_ions": int(len(df)),
          "r_mid": r_mid.round(1).tolist(), "truth": {"top": np.round(t_top, 2).tolist(), "bottom": np.round(t_bot, 2).tolist()}}
print(f"{len(df):,} ions, ICF {ICF:.2f}; MoS2 true depth {FACET_DEPTH:.1f}..{FACET_DEPTH + THICKNESS:.1f} nm")
print("                median|dz|   MoS2 top / bottom on axis (truth %.1f / %.1f)   layer bottom vs r" % (FACET_DEPTH, FACET_DEPTH + THICKNESS))
for name, rec in recs.items():
    z = rec["z"].to_numpy()
    off = float(np.median(truth_depth[:2000] - z[:2000])) if name == "Bas" else 0.0
    top, bot = layer_profile(np.hypot(rec.x, rec.y).to_numpy(), z + off, is_top, r_edges)
    report[name] = {"depth_offset_added": round(off, 2), "median_abs_depth_err": round(float(np.median(np.abs(z + off - truth_depth))), 2),
                    "top": np.round(top, 2).tolist(), "bottom": np.round(bot, 2).tolist()}
    print(f"{name:12s} {report[name]['median_abs_depth_err']:6.2f}        {top[0]:5.1f} / {bot[0]:5.1f}"
          f"                    {np.round(bot, 1)}" + (f"  (Bas shifted by {off:.1f} nm)" if off else ""))
(OUT / "report.json").write_text(json.dumps(report, indent=1))

try:
    import matplotlib.pyplot as plt
    colors = np.where(is_top > 0, "#d62728", "#1f77b4")
    panels = [("truth", df["x_true"].to_numpy(), truth_depth, np.abs(df["y_true"].to_numpy()) < 2)]
    for name, rec in recs.items():
        if name == "FaCt-sphere":   # still computed and reported, not drawn
            continue
        off = report[name]["depth_offset_added"]
        panels.append((name + (" (shifted)" if off else ""), rec["x"].to_numpy(), rec["z"].to_numpy() + off, np.abs(rec["y"].to_numpy()) < 2))
    fig, axs = plt.subplots(1, 3, figsize=(13, 2.0 + 13 / 3 * (FACET_DEPTH + THICKNESS + 16) / 80), sharey=True)
    g = np.abs(out_fov["y_true"].to_numpy()) < 2
    axs[0].scatter(out_fov["x_true"].to_numpy()[g], out_fov["z_true"].to_numpy()[g], s=0.3, c="#cccccc", rasterized=True)
    for ax, (name, x, dd, s) in zip(axs, panels):
        ax.scatter(x[s], -dd[s], s=0.3, c=colors[s], rasterized=True)
        ax.axhline(TOP, color="k", ls="--", lw=0.7); ax.axhline(BOTTOM, color="k", ls="--", lw=0.7)
        ax.set_title(name); ax.set_xlabel("x (nm)"); ax.set_aspect(1); ax.set_xlim(-40, 40); ax.set_ylim(-(FACET_DEPTH + THICKNESS + 15), 1)
    axs[0].set_ylabel("z (nm)")
    fig.suptitle("hemisphere + planar facet, equal evaporation fields; red MoS$_2$, blue Al$_2$O$_3$, dashed: true layer, grey: outside FOV", fontsize=9)
    fig.savefig(OUT / "cross_sections.png", dpi=200, bbox_inches="tight")
    print(f"figure: {OUT / 'cross_sections.png'}")
except ImportError:
    pass
