"""Known-answer test of Bas vs FaCt reconstruction on simulated MoS2 / Al2O3 data.

1. 2D axisymmetric field-evaporation simulation (resumable, OUT/sim)
2. synthetic APT data with true positions, detector ROI tan(theta) <= 0.35
3. Bas and FaCt reconstructions with the simulation's initial radius and ICF
4. errors against the truth + figures in OUT

Evaporation fields are placeholders (MoS2 20, Al2O3 30 V/nm). Second argument
picks the electrostatic model:
  conductor        whole tip is a conductor (default)
  dielectric       MoS2 (eps_par 15.2, eps_perp 6.2) and c-plane sapphire
                   (eps 9.3 in plane, 11.5 along c) as dielectrics, conducting post
About 1-2 minutes, < 1 GB. On the laptop:

    python "%USERPROFILE%\\tools\\memgate\\mem_gate.py" run --est 1GB --tag validate-fact --resumable -- ^
        python -I examples\\validate_fact.py validate_out dielectric
"""
import json
import sys
from pathlib import Path

import numpy as np

import apttool as at
from apttool.sim import EvolutionConfig, LayeredSpecimen, Material, run_evolution, synthesize

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "validate_out"); OUT.mkdir(exist_ok=True)
MODEL = sys.argv[2] if len(sys.argv) > 2 else "conductor"
THICKNESS = float(sys.argv[3]) if len(sys.argv) > 3 else 8.0     # MoS2 layer thickness (nm)
INTERFACE = -THICKNESS
R0, ALPHA, TAN_MAX, BINS = 30.0, 10.0, 0.35, 41
EPS = {"conductor": (None, None),
       "dielectric": ((15.2, 6.2), (9.3, 11.5))}[MODEL]
# (A conducting MoS2 layer on insulating sapphire would be a floating conductor,
#  not at the tip voltage; that case needs a floating-potential condition.)
spec = LayeredSpecimen([Material("MoS2", 20.0, 0.0175, EPS[0]), Material("Al2O3", 30.0, 0.0085, EPS[1])], [INTERFACE])
cfg = EvolutionConfig(radius=R0, shank_angle_deg=ALPHA, n_active=200 if THICKNESS < 4 else 120,
                      n_steps=int((THICKNESS + 22) / 0.05), dielectric=MODEL != "conductor")
run_evolution(spec, cfg, OUT / "sim", n_traj=12, traj_every=10, progress=False)

first = np.load(sorted((OUT / "sim").glob("step_*.npz"))[0])
ICF = float(np.median(first["map_theta_launch"][1:4] / first["map_theta_det"][1:4]))

df = synthesize(OUT / "sim", fraction=0.1, seed=1)
df_all = df
in_fov = at.circular_roi(df_all, TAN_MAX)
out_fov = df_all[~in_fov]          # evaporated but missed the detector ROI (shown grey)
df = df_all[in_fov].reset_index(drop=True)
truth_depth = -df["z_true"].to_numpy()
truth_r = np.hypot(df["x_true"], df["y_true"]).to_numpy()

recs = {"Bas": at.bas_reconstruction(df, r0=R0, icf=ICF, eta=1.0, tan_max=TAN_MAX, alpha_deg=ALPHA)}
grid = at.DetectorGrid.regular(TAN_MAX, BINS)
recs["FaCt"], _ = at.fact_reconstruction(df, grid, r0=R0, icf=ICF, eta=1.0, alpha_deg=ALPHA)
# FaCt bins outside the ROI circle get no ions; bins cut by the circle get fewer
# hits per area. Scale each ion by the covered fraction of its bin.
# (kept simple here: report only ions whose bin is fully inside the ROI)
ix, iy = recs["FaCt"]["ix"].to_numpy(), recs["FaCt"]["iy"].to_numpy()
cx, cy = grid.node_tan_x[ix], grid.node_tan_y[iy]
half = (grid.node_tan_x[1] - grid.node_tan_x[0]) / 2
full_bin = (np.abs(cx) + half) ** 2 + (np.abs(cy) + half) ** 2 <= TAN_MAX**2


def interface_profile(r_axis, depth, is_top, r_edges):
    """Depth where the top phase fraction drops below 50 %, per radial bin."""
    out = []
    for lo, hi in zip(r_edges[:-1], r_edges[1:]):
        sel = (r_axis >= lo) & (r_axis < hi)
        if sel.sum() < 50:
            out.append(np.nan); continue
        d = depth[sel]; t = is_top[sel]
        order = np.argsort(d); d = d[order]; t = t[order]
        frac = np.convolve(t, np.ones(101) / 101, mode="same")
        k = np.nonzero(frac < 0.5)[0]
        out.append(d[k[0]] if len(k) else np.nan)
    return np.array(out)


is_top = (df["ion"] == "MoS2").to_numpy().astype(float)
r_edges = np.linspace(0, 20, 9)
r_mid = 0.5 * (r_edges[1:] + r_edges[:-1])
report = {"model": MODEL, "thickness": THICKNESS, "ICF_used": round(ICF, 3), "n_ions": int(len(df)),
          "true_interface_depth": [round(-INTERFACE, 2)] * len(r_mid), "r_mid": r_mid.round(1).tolist()}
print(f"{len(df):,} ions in ROI, ICF = {ICF:.2f}")
print("\n            median |depth err|  median |r err|   interface depth vs r (nm), truth = 8.0")
for name, rec in recs.items():
    sel = full_bin if name == "FaCt" else np.ones(len(df), bool)
    dz = np.abs(rec["z"].to_numpy() - truth_depth)[sel]
    dr = np.abs(np.hypot(rec["x"], rec["y"]).to_numpy() - truth_r)[sel]
    prof = interface_profile(np.hypot(rec["x"], rec["y"]).to_numpy()[sel], rec["z"].to_numpy()[sel], is_top[sel], r_edges)
    report[name] = {"median_abs_depth_err": round(float(np.median(dz)), 2),
                    "p90_abs_depth_err": round(float(np.percentile(dz, 90)), 2),
                    "median_abs_r_err": round(float(np.median(dr)), 2),
                    "interface_depth": np.round(prof, 2).tolist()}
    print(f"{name:5s}  {np.median(dz):8.2f} nm        {np.median(dr):6.2f} nm     {np.round(prof, 1)}")
near_true = truth_r < 5
for name, rec in recs.items():
    near = np.hypot(rec["x"], rec["y"]).to_numpy() < 5
    sel = near & (is_top > 0)
    report[name]["mos2_thickness_axis"] = round(float(np.quantile(rec["z"].to_numpy()[sel], 0.95) -
                                                     np.quantile(rec["z"].to_numpy()[sel], 0.05)) / 0.9, 2) if sel.sum() > 20 else None
report["truth_mos2_thickness_axis"] = THICKNESS
(OUT / "report.json").write_text(json.dumps(report, indent=1))

try:
    import matplotlib.pyplot as plt
    slab = np.abs(df["y_true"].to_numpy()) < 2
    fig, axs = plt.subplots(1, 3, figsize=(14, 2.0 + 14 / 3 * (THICKNESS + 27) / 80), sharey=True)
    colors = np.where(is_top > 0, "#d62728", "#1f77b4")
    panels = [("truth", df["x_true"].to_numpy(), truth_depth, slab)]
    for name, rec in recs.items():
        s = np.abs(rec["y"].to_numpy()) < 2
        panels.append((name, rec["x"].to_numpy(), rec["z"].to_numpy(), s))
    g = np.abs(out_fov["y_true"].to_numpy()) < 2
    axs[0].scatter(out_fov["x_true"].to_numpy()[g], out_fov["z_true"].to_numpy()[g], s=0.3, c="#cccccc", rasterized=True)
    for ax, (name, x, d, s) in zip(axs, panels):
        ax.scatter(x[s], -d[s], s=0.3, c=colors[s], rasterized=True)
        ax.axhline(INTERFACE, color="k", ls="--", lw=0.8)
        ax.set_title(name); ax.set_xlabel("x (nm)"); ax.set_aspect(1)
        ax.set_xlim(-40, 40); ax.set_ylim(-(THICKNESS + 25), 2)
    axs[0].set_ylabel("z (nm)")
    fig.suptitle("red: MoS$_2$, blue: Al$_2$O$_3$, dashed: true interface, grey: outside the detector FOV (slice |y| < 2 nm)", fontsize=9)
    fig.savefig(OUT / "cross_sections.png", dpi=200, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.plot(r_mid, [-INTERFACE] * len(r_mid), "k--", label="truth")
    for name in recs:
        ax.plot(r_mid, report[name]["interface_depth"], "o-", label=name)
    ax.invert_yaxis(); ax.set_xlabel("r (nm)"); ax.set_ylabel("interface depth (nm)"); ax.legend()
    fig.savefig(OUT / "interface_profile.png", dpi=200, bbox_inches="tight")
    print(f"\nfigures in {OUT}")
except ImportError:
    pass
