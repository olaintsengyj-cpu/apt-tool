"""Tip geometry, materials and field-evaporation shape evolution (2D axisymmetric).

Model (continuum, front tracking)
---------------------------------
* The tip is a conductor; its surface field per volt comes from
  :mod:`apttool.sim.bem_axisym`.
* Every surface panel belongs to the phase found at its midpoint
  (layers stacked along the tip axis, e.g. MoS2 on Al2O3).
* The voltage is scaled so that the highest F / F_evap on the surface is 1.
  The local recession speed is ``exp(beta * (F/F_evap - 1))``: only regions
  close to their evaporation field move, as in an exponential (Arrhenius-like)
  evaporation rate. ``beta`` sets how sharp that is.
* Each step moves the surface inward along its normal so that the fastest
  point recedes ``step_nm``, then the profile is re-meshed.

The evaporated volume of every panel in every step is recorded; together
with ion trajectories (:mod:`apttool.sim.trajectory`) this gives synthetic
APT data with a known ground truth.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .bem_axisym import Panels, solve


@dataclass
class Material:
    name: str
    evaporation_field: float     # V/nm
    atomic_volume: float         # nm^3 per ion
    permittivity: object = None  # None = conductor; float = isotropic; (eps_r, eps_z) = uniaxial
                                 # about the tip axis (MoS2 on its substrate: (eps_par, eps_perp))

    def eps(self) -> tuple | None:
        if self.permittivity is None:
            return None
        if np.isscalar(self.permittivity):
            return (float(self.permittivity), float(self.permittivity))
        return tuple(float(v) for v in self.permittivity)


@dataclass
class LayeredSpecimen:
    """Phases stacked along z. ``boundaries`` are z values (descending) where
    the phase changes; ``materials`` has one more entry than ``boundaries``.

    Example: MoS2 down to z = -5 nm, Al2O3 below:
        LayeredSpecimen([mos2, al2o3], boundaries=[-5.0])
    """
    materials: list[Material]
    boundaries: list[float] = field(default_factory=list)

    def __post_init__(self):
        if len(self.materials) != len(self.boundaries) + 1:
            raise ValueError("need len(materials) == len(boundaries) + 1")

    def phase_index(self, z: np.ndarray) -> np.ndarray:
        # boundaries descending -> count how many boundaries lie above z
        b = np.asarray(self.boundaries, float)
        return np.sum(np.asarray(z)[..., None] < b, axis=-1)

    def evaporation_field(self, z):
        F = np.array([m.evaporation_field for m in self.materials])
        return F[self.phase_index(z)]

    def atomic_volume(self, z):
        v = np.array([m.atomic_volume for m in self.materials])
        return v[self.phase_index(z)]


# ----------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------

def tip_profile(radius: float, shank_angle_deg: float, length: float, n: int = 200,
                apex_fraction: float = 0.6) -> tuple[np.ndarray, np.ndarray]:
    """Spherical cap on a cone. Apex at (0, 0), axis pointing +z (to the detector).

    ``apex_fraction`` of the nodes go on the cap. Returns profile nodes (r, z).
    """
    a = np.deg2rad(shank_angle_deg)
    th_end = np.pi / 2 - a
    n_cap = max(int(n * apex_fraction), 8)
    th = np.linspace(0, th_end, n_cap + 1)
    rc, zc = radius * np.sin(th), radius * (np.cos(th) - 1)
    # cone: from end of cap down to z = -length, node spacing grows geometrically
    s_tot = (length + zc[-1]) / np.cos(a) if a < np.pi / 2 else length
    n_sh = n - n_cap
    ds0 = radius * th_end / n_cap
    g = _growth(ds0, s_tot, n_sh)
    s = np.concatenate([[0], np.cumsum(ds0 * g ** np.arange(n_sh))])
    s *= s_tot / s[-1]
    rs = rc[-1] + s[1:] * np.sin(a)
    zs = zc[-1] - s[1:] * np.cos(a)
    return np.concatenate([rc, rs]), np.concatenate([zc, zs])


def _growth(ds0, total, n):
    if ds0 * n >= total:
        return 1.0
    lo, hi = 1.0, 2.0
    for _ in range(80):
        g = 0.5 * (lo + hi)
        if ds0 * (g**n - 1) / (g - 1) > total:
            hi = g
        else:
            lo = g
    return 0.5 * (lo + hi)


def truncate_profile(r: np.ndarray, z: np.ndarray, depth: float) -> tuple[np.ndarray, np.ndarray]:
    """Cut the profile flat at z = -depth: a planar facet replaces the cap above it."""
    if depth <= 0:
        return r, z
    keep = z < -depth
    i = int(np.argmax(keep))                          # first node below the facet plane
    t = (z[i - 1] + depth) / (z[i - 1] - z[i])
    r_rim = r[i - 1] + t * (r[i] - r[i - 1])
    n_f = max(int(r_rim / max(np.hypot(np.diff(r[:i]), np.diff(z[:i])).mean(), 1e-6)), 4)
    rf = np.linspace(0, r_rim, n_f + 1)
    return np.concatenate([rf, r[i:]]), np.concatenate([np.full(n_f + 1, -depth), z[i:]])


def remesh(r: np.ndarray, z: np.ndarray, n_active: int, active_length: float) -> tuple[np.ndarray, np.ndarray]:
    """Re-distribute nodes: uniform spacing over the first ``active_length`` of arc
    from the apex, keep the original shank nodes beyond it."""
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(r), np.diff(z)))])
    keep = s > active_length
    s_new = np.linspace(0, active_length, n_active + 1)
    r_new = np.interp(s_new, s, r); z_new = np.interp(s_new, s, z)
    r_new[0] = 0.0
    return np.concatenate([r_new, r[keep]]), np.concatenate([z_new, z[keep]])


# ----------------------------------------------------------------------------
# evolution
# ----------------------------------------------------------------------------

@dataclass
class EvolutionConfig:
    radius: float = 50.0            # initial apex radius (nm)
    shank_angle_deg: float = 10.0
    length_factor: float = 300.0    # shank length = length_factor * radius (long shank -> realistic ICF)
    n_active: int = 160             # panels on the evaporating cap
    beta: float = 25.0              # sharpness of the evaporation rate
    step_nm: float = 0.05           # max recession per step (larger steps go unstable)
    n_steps: int = 200
    smooth: int = 3                 # passes of 3-point smoothing on the normal speed
    dielectric: bool = False        # use the materials' permittivities (else whole tip = conductor)
    post_depth_factor: float = 20.0 # dielectric mode: conducting post below z = -post_depth_factor * radius
    n_disk: int = 30                # panels on each internal interface disk
    facet_depth: float = 0.0        # > 0: start from the hemisphere cut flat at z = -facet_depth
                                    # (a planar facet on the apex, e.g. after a cap layer left)


@dataclass
class StepResult:
    r: np.ndarray                   # profile nodes before the step
    z: np.ndarray
    voltage: float                  # V needed so that max F/F_evap = 1
    field: np.ndarray               # surface field at panel midpoints (V/nm)
    ratio: np.ndarray               # F / F_evap per panel
    evaporated_volume: np.ndarray   # nm^3 removed per panel during the step
    phase: np.ndarray               # phase index per panel


def _insert_nodes(r, z, levels):
    """Insert profile nodes where the surface crosses each z level; return new
    arrays and, per level, the largest crossing radius (or None)."""
    r = list(r); z = list(z)
    radii = []
    for zb in levels:
        best = None
        i = 0
        while i < len(z) - 1:
            z0, z1 = z[i], z[i + 1]
            if (z0 - zb) * (z1 - zb) < 0:
                t = (z0 - zb) / (z0 - z1)
                rc = r[i] + t * (r[i + 1] - r[i])
                L = np.hypot(r[i + 1] - r[i], z1 - z0)
                if t * L < 1e-3 * L:
                    z[i] = zb; rc = r[i]
                elif (1 - t) * L < 1e-3 * L:
                    z[i + 1] = zb; rc = r[i + 1]
                else:
                    r.insert(i + 1, rc); z.insert(i + 1, zb); i += 1
                best = rc if best is None else max(best, rc)
            elif z0 == zb:
                best = r[i] if best is None else max(best, r[i])
            i += 1
        radii.append(best)
    return np.array(r), np.array(z), radii


def _disk(rmax, zb, n):
    """Disk panels at height zb from the axis to rmax, refined towards the rim."""
    u = np.sin(np.linspace(0, np.pi / 2, n + 1))
    rr = rmax * u
    return Panels.from_profile(rr, np.full_like(rr, zb))


def _solve_dielectric(r, z, specimen: LayeredSpecimen, cfg: EvolutionConfig):
    """Build the mixed BEM problem for the current profile; returns (r, z, solution)."""
    from .bem_mixed import Boundary, solve_mixed
    z_post = -cfg.post_depth_factor * cfg.radius
    levels = [b for b in specimen.boundaries if b < z[0]] + [z_post]
    r, z, radii = _insert_nodes(r, z, levels)
    p = Panels.from_profile(r, z)
    _, zm = p.mid
    ph = specimen.phase_index(zm)
    below_post = zm < z_post
    bnds = []
    # outer surface: consecutive runs of panels with the same condition
    key = np.where(below_post, -1, ph)
    start = 0
    for i in range(1, p.n + 1):
        if i == p.n or key[i] != key[start]:
            sub = Panels(p.r0[start:i], p.z0[start:i], p.r1[start:i], p.z1[start:i])
            eps = None if key[start] < 0 else specimen.materials[key[start]].eps()
            if eps is None:
                bnds.append(Boundary(sub, "conductor", outer=True))
            else:
                bnds.append(Boundary(sub, "interface", eps_in=eps, eps_out=(1.0, 1.0), outer=True))
            start = i
    # internal disks (normal +z points from the lower phase into the upper one)
    for zb, rb in zip(levels, radii):
        if rb is None or rb <= 0:
            continue
        disk = _disk(rb, zb, cfg.n_disk)
        if zb == z_post:
            bnds.append(Boundary(disk, "conductor"))
            continue
        k = int(np.searchsorted(-np.asarray(specimen.boundaries), -zb))   # index of the upper phase
        upper, lower = specimen.materials[k].eps(), specimen.materials[k + 1].eps()
        if upper is None or lower is None:
            bnds.append(Boundary(disk, "conductor"))
        else:
            bnds.append(Boundary(disk, "interface", eps_in=lower, eps_out=upper))
    sol = solve_mixed(bnds, 1.0)
    sol.outer_panels = p
    return r, z, sol


def evolve_step(r, z, specimen: LayeredSpecimen, cfg: EvolutionConfig, active_length: float):
    if cfg.dielectric:
        r, z, sol = _solve_dielectric(r, z, specimen, cfg)
        p = sol.outer_panels
        field1 = sol.surface_field
    else:
        p = Panels.from_profile(r, z)
        sol = solve(r, z, 1.0)
        field1 = sol.sigma
    rm, zm = p.mid
    F_e = specimen.evaporation_field(zm)
    ratio1 = field1 / F_e                     # per volt
    # only the cap region may evaporate: the open end of the truncated shank has
    # an artificial edge field
    s_mid = np.concatenate([[0], np.cumsum(p.length)])[:-1] + 0.5 * p.length
    ratio1 = np.where(s_mid <= active_length, ratio1, 0.0)
    V = 1.0 / ratio1.max()
    ratio = ratio1 * V
    speed = np.exp(cfg.beta * (ratio - 1.0))
    for _ in range(cfg.smooth):
        speed[1:-1] = 0.25 * speed[:-2] + 0.5 * speed[1:-1] + 0.25 * speed[2:]
    dt = cfg.step_nm / speed.max()
    dn = speed * dt                           # recession per panel (nm)
    vol = dn * p.area
    # node displacement: average of adjacent panels
    nr, nz = p.normal
    node_dn = np.zeros(len(r)); node_nr = np.zeros(len(r)); node_nz = np.zeros(len(r))
    node_dn[:-1] += 0.5 * dn; node_dn[1:] += 0.5 * dn
    node_nr[:-1] += nr; node_nr[1:] += nr; node_nz[:-1] += nz; node_nz[1:] += nz
    node_dn[0] = dn[0]; node_dn[-1] = 0.0
    nn = np.hypot(node_nr, node_nz); node_nr /= nn; node_nz /= nn
    node_nr[0] = 0.0; node_nz[0] = 1.0       # apex moves along the axis
    r_new = np.maximum(r - node_dn * node_nr, 0.0)
    z_new = z - node_dn * node_nz
    r_new, z_new = remesh(r_new, z_new, cfg.n_active, active_length)
    res = StepResult(r, z, V, field1 * V, ratio, vol, specimen.phase_index(zm))
    sol.voltage = V                           # trajectories at the real voltage (shape only)
    return r_new, z_new, res, sol


def run_evolution(specimen: LayeredSpecimen, cfg: EvolutionConfig, out_dir: str | os.PathLike,
                  trajectories: bool = True, n_traj: int = 25, traj_every: int = 1,
                  far_factor: float = 150.0, progress: bool = True) -> Path:
    """Run (or resume) a shape-evolution simulation; one ``step_XXXXX.npz`` per step.

    ``far_factor``: ions are traced to this many apex radii before flying straight.
    With the default 300 R shank and 150 R tracing the ICF is about 1.35-1.5.

    Resumable: re-running with the same ``out_dir`` skips finished steps, so it
    can be launched with ``mem_gate run --resumable``. Each step file is written
    atomically (temp file + rename).
    """
    from .trajectory import detector_mapping

    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    meta = {"config": asdict(cfg), "far_factor": far_factor,
            "specimen": [{**asdict(m), "permittivity": m.eps()} for m in specimen.materials],
            "boundaries": specimen.boundaries}
    meta_path = out / "meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        new = json.loads(json.dumps(meta))
        # config fields added later count as matching when they hold their default
        defaults = asdict(EvolutionConfig())
        for k, v in new["config"].items():
            if k not in old.get("config", {}) and v == defaults.get(k):
                old["config"][k] = v
        if old != new:
            raise ValueError(f"{out} holds a run with different settings; use another folder")
    else:
        meta_path.write_text(json.dumps(meta, indent=1))

    done = sorted(out.glob("step_*.npz"))
    active_length = 1.6 * cfg.radius * (np.pi / 2 - np.deg2rad(cfg.shank_angle_deg))
    if done:
        last = np.load(done[-1])
        r, z = last["r_next"], last["z_next"]     # already re-meshed
        start = len(done)
    else:
        r, z = tip_profile(cfg.radius, cfg.shank_angle_deg, cfg.length_factor * cfg.radius,
                           n=cfg.n_active * 4)
        r, z = truncate_profile(r, z, cfg.facet_depth)
        r, z = remesh(r, z, cfg.n_active, active_length)
        start = 0

    for k in range(start, cfg.n_steps):
        r_next, z_next, res, sol = evolve_step(r, z, specimen, cfg, active_length)
        extra = {}
        if trajectories and k % traj_every == 0:
            m = detector_mapping(sol, res.ratio, n_traj=n_traj, far_factor=far_factor)
            extra = {"map_s": m["s"], "map_theta_launch": m["theta_launch"], "map_theta_det": m["theta_det"]}
        tmp = out / f"step_{k:05d}.tmp.npz"
        np.savez(tmp, r=res.r, z=res.z, r_next=r_next, z_next=z_next, voltage=res.voltage,
                 field=res.field, ratio=res.ratio, volume=res.evaporated_volume, phase=res.phase, **extra)
        os.replace(tmp, out / f"step_{k:05d}.npz")
        if progress and k % 10 == 0:
            print(f"step {k}: V = {res.voltage:.1f} V, apex z = {z[0]:.2f} nm", flush=True)
        r, z = r_next, z_next
    return out
