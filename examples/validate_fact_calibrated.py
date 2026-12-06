"""FaCt with marker-layer area self-calibration, on the facet known-answer runs.

Uses the synthetic data of validate_fact_facet.py (hemisphere + planar facet,
MoS2 layer of THICKNESS nm under the facet). The MoS2 layer is the marker: it
holds THICKNESS nm^3 of atoms per nm^2 of specimen. Compared with the truth:
  FaCt-facet           as in validate_fact_facet.py
  FaCt-facet + calib   second pass with per-bin area correction from the marker
Metrics: layer thickness on axis and versus r, and the depth error of the
sapphire ions in the 8 nm below the layer (independent of the calibration).

    python examples/validate_fact_calibrated.py RUN_DIR FACET_DEPTH THICKNESS [OUT]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

import apttool as at
from apttool.sim import synthesize

RUN = Path(sys.argv[1]); FACET_DEPTH = float(sys.argv[2]); THICKNESS = float(sys.argv[3])
OUT = Path(sys.argv[4]) if len(sys.argv) > 4 else RUN; OUT.mkdir(parents=True, exist_ok=True)
R0, ALPHA, TAN_MAX, BINS = float(os.environ.get("R0", 30.0)), 10.0, 0.35, 41

steps = sorted((RUN / "sim").glob("step_*.npz"))
d_late = np.load(steps[-1 - (len(steps) - 1) % 10])
ICF = float(np.median(d_late["map_theta_launch"][1:4] / d_late["map_theta_det"][1:4]))
df = synthesize(RUN / "sim", fraction=float(os.environ.get("FRACTION", 0.1)), seed=int(os.environ.get("SEED", 1)))
df = df[at.circular_roi(df, TAN_MAX)].reset_index(drop=True)
is_mo = (df["ion"] == "MoS2").to_numpy()
truth = -df["z_true"].to_numpy(); r_true = np.hypot(df.x_true, df.y_true).to_numpy()

grid = at.DetectorGrid.regular(TAN_MAX, BINS)
theta0 = float(np.arccos(1 - FACET_DEPTH / R0))
n_seq = at.facet_sequence(grid, [at.Facet(theta0=theta0, tilt=0.0, phi0=0.0)], R0, ICF, 1.0, TAN_MAX, 0.0085)
z0 = at.facet_initial_depth(n_seq, R0, ICF, 1.0, TAN_MAX, 0.0085)
rec1, _ = at.fact_reconstruction(df, grid, r0=R0, icf=ICF, eta=1.0, alpha_deg=ALPHA, z_initial=z0)
s, vol2 = at.marker_area_calibration(df, grid, rec1, is_mo, THICKNESS, ICF, 1.0)
rec2, _ = at.fact_reconstruction(df.assign(volume=vol2), grid, r0=R0, icf=ICF, eta=1.0, alpha_deg=ALPHA, z_initial=z0)

r_edges = np.linspace(0, 16, 5)


def summary(rec):
    z = rec["z"].to_numpy()
    out = {"thickness_vs_r": [], "below_layer_depth_err_vs_r": []}
    bottom_true = FACET_DEPTH + THICKNESS
    for lo, hi in zip(r_edges[:-1], r_edges[1:]):
        sel = (r_true >= lo) & (r_true < hi)
        mo = sel & is_mo
        th = np.quantile(z[mo], 0.95) - np.quantile(z[mo], 0.05) if mo.sum() > 30 else np.nan
        out["thickness_vs_r"].append(round(float(th), 2))
        below = sel & ~is_mo & (truth > bottom_true) & (truth < bottom_true + 8)
        out["below_layer_depth_err_vs_r"].append(round(float(np.median(z[below] - truth[below])), 2) if below.sum() > 30 else None)
    return out


truth_th = [round(float(np.quantile(truth[(r_true >= lo) & (r_true < hi) & is_mo], 0.95)
                       - np.quantile(truth[(r_true >= lo) & (r_true < hi) & is_mo], 0.05)), 2)
            for lo, hi in zip(r_edges[:-1], r_edges[1:])]
report = {"facet_depth": FACET_DEPTH, "thickness": THICKNESS, "icf": round(ICF, 3),
          "r_bins": r_edges.tolist(), "truth_thickness_5_95": truth_th,
          "s_axis": round(float(s[BINS // 2, BINS // 2]), 2),
          "s_range": [round(float(np.nanmin(s)), 2), round(float(np.nanmax(s)), 2)],
          "FaCt-facet": summary(rec1), "FaCt-facet+calib": summary(rec2)}
(OUT / "calibrated_report.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = np.where(is_mo, "#d62728", "#1f77b4")
    g = np.abs(df["y_true"].to_numpy()) < 2
    fig = plt.figure(figsize=(17, 3.6)); gs = fig.add_gridspec(1, 4)
    a0 = fig.add_subplot(gs[0]); axs = [a0, fig.add_subplot(gs[1], sharey=a0), fig.add_subplot(gs[2], sharey=a0), fig.add_subplot(gs[3])]
    for ax, (name, x, zz) in zip(axs[:3], [("truth", df["x_true"].to_numpy(), truth),
                                          ("FaCt-facet", rec1["x"].to_numpy(), rec1["z"].to_numpy()),
                                          ("FaCt-facet + marker calibration", rec2["x"].to_numpy(), rec2["z"].to_numpy())]):
        gg = g if name == "truth" else np.abs((rec1 if name == "FaCt-facet" else rec2)["y"].to_numpy()) < 2
        ax.scatter(x[gg], -zz[gg], s=0.3, c=colors[gg], rasterized=True)
        ax.axhline(-FACET_DEPTH, color="k", ls="--", lw=0.7); ax.axhline(-FACET_DEPTH - THICKNESS, color="k", ls="--", lw=0.7)
        ax.set_title(name, fontsize=10); ax.set_xlim(-25, 25); ax.set_ylim(-(FACET_DEPTH + THICKNESS + 12), 0); ax.set_xlabel("x (nm)")
    axs[0].set_ylabel("z (nm)")
    im = axs[3].imshow(s.T, origin="lower", extent=[-TAN_MAX, TAN_MAX, -TAN_MAX, TAN_MAX], cmap="viridis")
    fig.colorbar(im, ax=axs[3], label="area correction s"); axs[3].set_title("per-bin area factor from the marker", fontsize=10)
    axs[3].set_xlabel("tan θx")
    fig.tight_layout(); fig.savefig(OUT / "calibrated.png", dpi=150)
except ImportError:
    pass
