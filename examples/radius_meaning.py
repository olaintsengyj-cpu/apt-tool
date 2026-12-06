"""What does the radius from a FaCt facet fit actually measure?

The paper fits the evaporation sequence at which each detector angle reaches the
MoS2/sapphire interface with

    V(theta_D) = pi eta xi^2 tan_max^2 R^3 [cos(xi theta_D) - cos(theta0)]     (*)

(V = ion volume collected in the ROI before that angle sees sapphire). (*) mixes
two different roles of R: the curvature of the surface (depth R[cos - cos0]) and
the lateral size of the imaged area (pi (xi tan_max R)^2 per unit depth).

Here a simulated tip with a known shape is turned into synthetic data, (*) is
fitted exactly as for the real data, and the fitted R is compared with radii the
simulation knows exactly, over the part of the run before the interface:

  R_apex   osculating radius at the apex (local curvature, what sets the field)
  R_cap    sphere fitted to the surface region that reaches the detector ROI
  R_lat    r_FOV / sin(xi theta_max): radius a point-projection recon needs to
           put the edge of the imaged area at the right lateral position
  V/F      field radius times field factor (k R)

Usage (sim folder from validate_fact.py, or a new run with given fields):
    python examples/radius_meaning.py OUT SIM_DIR
    python examples/radius_meaning.py OUT new MODEL THICKNESS F_MOS2 F_AL2O3
On the laptop launch through mem_gate with --resumable (the sim stage is resumable).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import apttool as at
from apttool.sim import EvolutionConfig, LayeredSpecimen, Material, run_evolution, synthesize

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
R0, ALPHA, TAN_MAX = float(os.environ.get("R0", 30.0)), 10.0, 0.35   # env R0, N_ACTIVE, SEED
TH_MAX = np.arctan(TAN_MAX)

if sys.argv[2] == "new":
    MODEL, THICKNESS, F1, F2 = sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
    EPS = {"conductor": (None, None), "dielectric": ((15.2, 6.2), (9.3, 11.5))}[MODEL]
    spec = LayeredSpecimen([Material("MoS2", F1, 0.0175, EPS[0]), Material("Al2O3", F2, 0.0085, EPS[1])], [-THICKNESS])
    cfg = EvolutionConfig(radius=R0, shank_angle_deg=ALPHA, n_active=int(os.environ.get("N_ACTIVE", 120)), n_steps=int((THICKNESS + 22 * R0 / 30) / 0.05),
                          dielectric=MODEL != "conductor")
    SIM = OUT / "sim"
    run_evolution(spec, cfg, SIM, n_traj=12, traj_every=10, progress=False)
else:
    SIM = Path(sys.argv[2])
meta = json.loads((SIM / "meta.json").read_text())
THICKNESS = -meta["boundaries"][0]

# ---------------------------------------------------------------- geometry per step
rows = []
last_map = None
for f in sorted(SIM.glob("step_*.npz")):
    d = np.load(f)
    if "map_s" in d:
        last_map = (d["map_s"], d["map_theta_det"], d["map_theta_launch"])
    if last_map is None or int(f.stem[-5:]) % 10:
        continue
    r, z = d["r"], d["z"]
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(r), np.diff(z)))])
    z_apex = z[0]
    # apex curvature: z = z_apex - r^2 / (2 R) on r < 0.15 R0
    m = r < 0.15 * R0
    c = np.sum(r[m] ** 2 * (z[m] - z_apex)) / np.sum(r[m] ** 4)
    R_apex = -1 / (2 * c) if c < 0 else np.inf
    # imaged region: arc length where the detector angle reaches theta_max
    ms, mth, mthl = last_map
    if mth.max() < TH_MAX:
        continue
    s_fov = float(np.interp(TH_MAX, mth, ms))
    r_fov = float(np.interp(s_fov, s, r))
    xi_edge = float(np.interp(s_fov, ms, mthl)) / TH_MAX
    # sphere centred on the axis through the imaged region
    k = s <= s_fov
    A = 2 * (z[k] - z_apex); b = r[k] ** 2 + z[k] ** 2 - z_apex ** 2
    zc = np.sum(A * b) / np.sum(A * A)
    R_cap = z_apex - zc
    rows.append(dict(step=int(f.stem[-5:]), depth=-z_apex, R_apex=R_apex, R_cap=R_cap, r_fov=r_fov,
                     xi_edge=xi_edge, V_over_F=float(d["voltage"]) / float(np.max(d["field"]))))
geo = {k: np.array([row[k] for row in rows]) for k in rows[0]}

# ---------------------------------------------------------------- synthetic data + facet fit
df = synthesize(SIM, fraction=float(os.environ.get("FRACTION", 0.1)), seed=int(os.environ.get("SEED", 1)))
df = df[at.circular_roi(df, TAN_MAX)].reset_index(drop=True)
V_cum = np.cumsum(df["volume"].to_numpy())             # ROI volume collected so far (eta = 1)
thD = df["theta"].to_numpy()
is_sub = (df["ion"] == "Al2O3").to_numpy()
NB = 14
edges = np.linspace(0, TH_MAX, NB + 1); tc = 0.5 * (edges[1:] + edges[:-1])
V_b = np.full(NB, np.nan)
for i in range(NB):
    sel = np.nonzero((thD >= edges[i]) & (thD < edges[i + 1]))[0]
    if len(sel) < 400:
        continue
    frac = np.convolve(is_sub[sel].astype(float), np.ones(101) / 101, mode="same")
    j = np.nonzero(frac > 0.5)[0]
    if len(j):
        V_b[i] = V_cum[sel[j[0]]]
ok = ~np.isnan(V_b)

first = np.load(sorted(SIM.glob("step_*.npz"))[0])
xi_sim = float(np.median(first["map_theta_launch"][1:4] / first["map_theta_det"][1:4]))   # near-axis ICF, as in validate_fact.py


def fit(xi):
    def res(p):
        R, c0 = p
        return (np.pi * xi**2 * TAN_MAX**2 * R**3 * (np.cos(xi * tc[ok]) - c0) - V_b[ok]) / V_b[ok].mean()
    r = least_squares(res, [R0, 0.9], bounds=([3, -1], [500, 1]))
    return r.x, float(np.sqrt(np.mean(r.fun**2)))


fits = {}
for xi in (1.2, 1.4, xi_sim, 1.8, 2.0, 2.3):
    (R, c0), rms = fit(xi)
    fits[f"{xi:.3f}"] = dict(xi=xi, R=R, depth=R * (1 - c0), xi4R3=xi**4 * R**3, rms=rms)

# geometric radii averaged over the run up to the interface reaching the edge of the FOV
before = geo["depth"] <= THICKNESS + 0.5 * R0 * (1 - np.cos(xi_sim * TH_MAX))
summary = {k: float(np.median(np.where(np.isfinite(geo[k][before]), geo[k][before], np.nan)))
           for k in ("R_apex", "R_cap", "r_fov", "xi_edge", "V_over_F")}
summary["R_lat(xi_sim)"] = summary["r_fov"] / np.sin(xi_sim * TH_MAX)
# (*) only fixes C = xi^4 R^3 (lateral scale^4 / curvature radius). Pin the lateral
# scale to the true imaged half-width r_FOV, R sin(xi theta_max) = r_FOV, and solve
# for the curvature radius the fit then implies.
C_fit = fits[f"{xi_sim:.3f}"]["xi4R3"]
from scipy.optimize import brentq
R_impl = brentq(lambda R: R * np.sin((C_fit / R**3) ** 0.25 * TH_MAX) - summary["r_fov"], 5, 2000)
xi_g = np.arcsin(min(summary["r_fov"] / summary["R_cap"], 1)) / TH_MAX
summary.update(C_fit=C_fit, C_from_geometry=xi_g**4 * summary["R_cap"]**3, xi_from_geometry=xi_g,
               R_implied_with_true_FOV=R_impl, xi_implied_with_true_FOV=(C_fit / R_impl**3) ** 0.25)
report = dict(sim=str(SIM), thickness=THICKNESS, R0=R0, xi_sim=xi_sim, geometry_median_before_interface=summary,
              facet_fit=fits, boundary=dict(theta=tc[ok].tolist(), V=V_b[ok].tolist()))
(OUT / "radius_report.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report["geometry_median_before_interface"], indent=1))
for v in fits.values():
    print(f"xi {v['xi']:.2f}: R_fit {v['R']:6.1f}  interface depth {v['depth']:5.2f}  xi^4R^3 {v['xi4R3']:.3g}  rms {v['rms']:.3f}")

try:
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    ax = axs[0]
    ax.plot(geo["depth"], np.minimum(geo["R_apex"], 300), label="R_apex (apex curvature)")
    ax.plot(geo["depth"], geo["R_cap"], label="R_cap (sphere over imaged area)")
    ax.plot(geo["depth"], geo["r_fov"] / np.sin(xi_sim * TH_MAX), label=f"R_lat = r_FOV / sin({xi_sim:.2f} θmax)")
    ax.axhline(fits[f"{xi_sim:.3f}"]["R"], color="k", ls="--", label=f"facet-fit R (ξ = {xi_sim:.2f})")
    ax.axhline(R0, color="grey", ls=":", label="initial hemisphere R0")
    ax.axvline(THICKNESS, color="r", lw=0.7)
    ax.set_xlabel("apex depth (nm)"); ax.set_ylabel("radius (nm)"); ax.set_ylim(0, 150); ax.legend(fontsize=7)
    ax.set_title("radii the simulation knows vs the fitted one")
    ax = axs[1]
    ax.plot(tc[ok], V_b[ok], "o", label="synthetic boundary")
    th = np.linspace(0, TH_MAX, 100)
    for v in fits.values():
        c0 = 1 - v["depth"] / v["R"]
        ax.plot(th, np.pi * v["xi"]**2 * TAN_MAX**2 * v["R"]**3 * (np.cos(v["xi"] * th) - c0), lw=1,
                label=f"ξ {v['xi']:.2f}: R {v['R']:.0f}")
    ax.set_xlabel("detector angle θ_D (rad)"); ax.set_ylabel("ROI volume before sapphire (nm³)")
    ax.legend(fontsize=7); ax.set_title("facet fit (*) for several ξ")
    fig.tight_layout(); fig.savefig(OUT / "radius_meaning.png", dpi=150)
except ImportError:
    pass
