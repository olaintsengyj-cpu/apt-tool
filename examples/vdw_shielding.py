"""Does a van der Waals gap under a MoS2 monolayer shield the field? (2D axisymmetric BEM)

Static field on a tip whose apex is a planar facet (the MoS2/sapphire interface
exposed, as in the FaCt/Mode II picture). Cases:

  A  conductor          whole tip metallic (reference geometry)
  B  sapphire           dielectric sapphire tip, bare facet
  C  MoS2 + vdW gap     monolayer MoS2 (0.62 nm, eps 15.2/6.2) on a vdW gap
                        (GAP nm, eps EPS_GAP) on the sapphire facet
  D  MoS2, no gap       same monolayer directly on sapphire
  E  sapphire step      as D but the layer has sapphire's eps: same geometry as D,
                        so D - E isolates the MoS2 permittivity and C - D the gap

The tip is held by a conducting post at 20 R below the apex (as in the
dielectric evolution runs). Reported: outward normal field along the outer
surface (vacuum side) relative to the field on the sapphire flank at 45 deg,
and the field inside the gap / layer.

    python examples/vdw_shielding.py OUT [R] [FACET_DEPTH] [GAP] [EPS_GAP]
"""
import json
import sys
from pathlib import Path

import numpy as np

from apttool.sim.bem_axisym import Panels
from apttool.sim.bem_mixed import Boundary, solve_mixed

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "vdw_out"); OUT.mkdir(parents=True, exist_ok=True)
R = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
H = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0          # facet depth below the virtual apex
GAP = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3
EPS_GAP = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
T_MOS2 = 0.62
EPS_MOS2, EPS_SAP = (15.2, 6.2), (9.3, 11.5)
ALPHA = np.deg2rad(10.0); L_SHANK = 300 * R; Z_POST = -20 * R
import os
HMIN, HMAX = float(os.environ.get('VDW_HMIN', 0.02)), float(os.environ.get('VDW_HMAX', 0.15))


def graded(a, b, h_a, h_b, hmax):
    """Nodes from a to b (scalars) with spacing growing geometrically from h_a / h_b at the ends."""
    L = abs(b - a); s = [0.0]; t = [L]
    while True:
        da = min(max(h_a, (s[-1]) * 0.15), hmax); db = min(max(h_b, (L - t[-1]) * 0.15), hmax)
        if s[-1] + da >= t[-1] - db:
            break
        s.append(s[-1] + da); t.append(t[-1] - db)
    u = np.array(s + t[::-1]) / L
    u = np.unique(np.clip(u, 0, 1))
    return a + (b - a) * u


z_f = -H
a_f = np.sqrt(2 * R * H - H * H)                       # facet (and layer) radius
th_f = np.arcsin(a_f / R)


def sapphire_flank():
    """Profile from the facet rim down the sphere and the cone to the end of the shank."""
    th_end = np.pi / 2 - ALPHA
    arc = R * (th_end - th_f)
    s = graded(0, arc, HMIN, 0.5, 0.5)
    th = th_f + s / R
    r1, z1 = R * np.sin(th), R * (np.cos(th) - 1)
    # cone with geometric spacing
    ds, rr, zz = 0.5, [r1[-1]], [z1[-1]]
    while zz[-1] > -L_SHANK:
        ds *= 1.08
        rr.append(rr[-1] + ds * np.sin(ALPHA)); zz.append(zz[-1] - ds * np.cos(ALPHA))
    r = np.concatenate([r1, rr[1:]]); z = np.concatenate([z1, zz[1:]])
    # node exactly at the post level
    i = np.searchsorted(-z, -Z_POST)
    t = (z[i - 1] - Z_POST) / (z[i - 1] - z[i]); rp = r[i - 1] + t * (r[i] - r[i - 1])
    r = np.insert(r, i, rp); z = np.insert(z, i, Z_POST)
    return r, z, rp


def hline(z0, r_to):
    rr = graded(0.0, r_to, HMAX, HMIN, HMAX)
    return Panels.from_profile(rr, np.full_like(rr, z0))


def vline(r0, z_top, z_bot):
    zz = graded(z_top, z_bot, HMIN, HMIN, HMAX)
    return Panels.from_profile(np.full_like(zz, r0), zz)


def build(case):
    rf, zf, r_post = sapphire_flank()
    above = zf >= Z_POST
    flank_sap = Panels.from_profile(rf[above], zf[above])
    k = int(np.sum(above)) - 1
    flank_post = Panels.from_profile(rf[k:], zf[k:])
    post_disk = Panels.from_profile(np.sin(np.linspace(0, np.pi / 2, 41)) * r_post, np.full(41, Z_POST))
    if case == "A":
        outer_kind = dict(kind="conductor")
        b = [Boundary(hline(z_f, a_f), outer=True, **outer_kind), Boundary(flank_sap, outer=True, **outer_kind)]
    else:
        b = []
        eps_layer = {"C": EPS_MOS2, "D": EPS_MOS2, "E": EPS_SAP}.get(case)
        if case == "B":
            b.append(Boundary(hline(z_f, a_f), "interface", eps_in=EPS_SAP, outer=True))
        else:
            gap = GAP if case == "C" else 0.0
            z_bot = z_f + gap; z_top = z_bot + T_MOS2
            b.append(Boundary(hline(z_top, a_f), "interface", eps_in=eps_layer, outer=True))
            b.append(Boundary(vline(a_f, z_top, z_bot), "interface", eps_in=eps_layer, outer=True))
            if gap > 0:
                b.append(Boundary(vline(a_f, z_bot, z_f), "interface", eps_in=(EPS_GAP, EPS_GAP), outer=True))
                b.append(Boundary(hline(z_bot, a_f), "interface", eps_in=(EPS_GAP, EPS_GAP), eps_out=eps_layer))
                b.append(Boundary(hline(z_f, a_f), "interface", eps_in=EPS_SAP, eps_out=(EPS_GAP, EPS_GAP)))
            else:
                b.append(Boundary(hline(z_f, a_f), "interface", eps_in=EPS_SAP, eps_out=eps_layer))
        b.append(Boundary(flank_sap, "interface", eps_in=EPS_SAP, outer=True))
    b.append(Boundary(flank_post, "conductor", outer=True))
    b.append(Boundary(post_disk, "conductor"))
    return b


results = {}
for case in "ABCDE":
    bnds = build(case)
    sol = solve_mixed(bnds, 1.0)
    p = sol.panels
    rm, zm = p.mid
    o = sol.outer_mask
    E = sol.e_out_n
    # reference: sapphire flank at 45 deg polar angle on the sphere
    th = np.arctan2(rm, zm + R)
    flank = o & (zm < z_f - 0.5) & (np.abs(th - np.pi / 4) < 0.03)
    E_ref = float(np.mean(E[flank]))
    top = o & (np.abs(zm - zm[o].max()) < 1e-9)
    res = dict(n_panels=int(p.n), E_flank45=E_ref,
               top_centre=float(E[top][np.argmin(rm[top])] / E_ref),
               top_r_half=float(np.interp(0.5 * a_f, rm[top], E[top]) / E_ref),
               outer_max=float(E[o & (zm > z_f - 2)].max() / E_ref),
               top_edge_minus_0p5nm=float(np.interp(a_f - 0.5, rm[top], E[top]) / E_ref),
               top_edge_minus_2nm=float(np.interp(a_f - 2.0, rm[top], E[top]) / E_ref))
    if case in "CD":
        gap = GAP if case == "C" else 0.0
        zc_layer = z_f + gap + 0.5 * T_MOS2
        Er, Ez = sol.field([0.2 * a_f], [zc_layer]); res["Ez_in_MoS2_centre"] = float(Ez[0] / E_ref)
        if case == "C":
            Er, Ez = sol.field([0.2 * a_f], [z_f + 0.5 * gap]); res["Ez_in_gap_centre"] = float(Ez[0] / E_ref)
        Er, Ez = sol.field([0.2 * a_f], [z_f - 0.5]); res["Ez_in_sapphire_below"] = float(Ez[0] / E_ref)
    results[case] = res
    # profile for the plot: outer panels near the apex, by arc length from the axis
    sel = o & (zm > z_f - 8)
    order = np.lexsort((-zm[sel], rm[sel]))
    results[case]["profile_r"] = rm[sel][order].tolist()
    results[case]["profile_z"] = zm[sel][order].tolist()
    results[case]["profile_E"] = (E[sel][order] / E_ref).tolist()
    print(case, {k: round(v, 3) if isinstance(v, float) else v for k, v in res.items() if not k.startswith("profile")})

meta = dict(R=R, facet_depth=H, facet_radius=a_f, gap=GAP, eps_gap=EPS_GAP, t_MoS2=T_MOS2,
            eps_MoS2=EPS_MOS2, eps_sapphire=EPS_SAP)
(OUT / "vdw_shielding.json").write_text(json.dumps(dict(meta=meta, results=results), indent=1))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

labels = {"A": "A conductor", "B": "B sapphire (bare facet)", "C": f"C MoS$_2$ on vdW gap ({GAP} nm, ε={EPS_GAP})",
          "D": "D MoS$_2$ directly on sapphire", "E": "E same step, sapphire ε (control for D)"}
fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
for c in "ABCD":
    r = np.array(results[c]["profile_r"]); e = np.array(results[c]["profile_E"])
    axs[0].plot(r, e, lw=1.2, label=labels[c])
    axs[1].plot(r, e, lw=1.2, label=labels[c])
r = np.array(results["E"]["profile_r"]); axs[0].plot(r, results["E"]["profile_E"], "k:", lw=0.8, label=labels["E"])
for ax in axs:
    ax.axvline(a_f, color="grey", lw=0.6, ls="--")
    ax.set_xlabel("r (nm)"); ax.set_ylabel("surface field / field on sapphire flank at 45°")
axs[0].set_xlim(0, a_f + 6); axs[0].set_ylim(0, 3); axs[0].legend(fontsize=7)
axs[0].set_title(f"R = {R:g} nm, facet {H:g} nm deep (radius {a_f:.1f} nm)", fontsize=9)
axs[1].set_xlim(a_f - 1.5, a_f + 1.5); axs[1].set_ylim(0, 6); axs[1].set_title("zoom on the layer edge", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "vdw_shielding.png", dpi=150)
print("saved", OUT / "vdw_shielding.png")
