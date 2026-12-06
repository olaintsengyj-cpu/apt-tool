"""Ion trajectories in the BEM field and the surface -> detector mapping.

Ions start at rest just above the surface and follow  d^2x/dt^2 = (q/m) E(x).
For a static field and an ion starting at rest the *path* does not depend on
q/m or on the voltage, so we integrate in scaled units with q/m = 1 at the
solved voltage. Once an ion is far from the apex (``far_factor`` x apex radius)
its velocity direction is taken as the final flight direction (straight line
to the detector).
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from .bem_axisym import FieldSolution


def trace(sol: FieldSolution, r0: float, z0: float, far: float, offset: float) -> tuple[float, float]:
    """Trace one ion from surface point (r0, z0). Returns (theta_launch, theta_det)."""
    p = getattr(sol, "outer_panels", sol.panels)
    # start a small distance along the local normal
    rm, zm = p.mid
    i = int(np.argmin(np.hypot(rm - r0, zm - z0)))
    nr, nz = p.normal
    x0 = np.array([r0 + offset * nr[i], z0 + offset * nz[i], 0.0, 0.0])
    zc = p.z0[0]                     # apex height reference

    def rhs(t, y):
        Er, Ez = sol.field(np.array([max(y[0], 0.0)]), np.array([y[1]]))
        return [y[2], y[3], Er[0], Ez[0]]

    def escaped(t, y):
        return np.hypot(y[0], y[1] - zc) - far
    escaped.terminal = True; escaped.direction = 1

    tmax = 50 * np.sqrt(far / max(abs(sol.sigma).max(), 1e-12))   # field per volt
    res = solve_ivp(rhs, (0, tmax), x0, events=escaped, rtol=1e-6, atol=1e-9, max_step=np.inf)
    vr, vz = res.y[2, -1], res.y[3, -1]
    theta_det = np.arctan2(vr, vz)
    return float(np.arctan2(r0, z0 - _centre_z(p))), float(theta_det)


def _centre_z(p) -> float:
    """z of the best-fit sphere centre of the cap (used to define launch angles)."""
    rm, zm = p.mid
    sel = slice(0, max(len(rm) // 4, 5))
    # fit r^2 + (z - c)^2 = R^2 with apex at z0: R = z0 - c
    z_apex = p.z0[0]
    rr, zz = rm[sel], zm[sel]
    # (r^2 + (z - c)^2) = (z_apex - c)^2  -> r^2 + z^2 - z_apex^2 = 2 c (z - z_apex)
    A = 2 * (zz - z_apex); b = rr**2 + zz**2 - z_apex**2
    c = float(np.sum(A * b) / np.sum(A * A))
    return c


def detector_mapping(sol: FieldSolution, ratio: np.ndarray, n_traj: int = 25,
                     min_ratio: float = 0.8, far_factor: float = 10.0, offset_frac: float = 0.01) -> dict:
    """Trace ``n_traj`` ions from the evaporating part of the surface (F/F_evap > min_ratio).

    Returns arrays s (arc length from apex of each launch point), theta_launch
    (polar angle about the cap centre), theta_det (final flight angle).
    """
    p = getattr(sol, "outer_panels", sol.panels)
    rm, zm = p.mid
    s_mid = np.concatenate([[0], np.cumsum(p.length)])[:-1] + 0.5 * p.length
    # cover every panel that evaporates (F/F_evap > min_ratio), not only the region
    # contiguous with the apex: when a high-field phase reaches the apex, the
    # evaporation moves to the flanks. Pass a ``ratio`` that is zero on the far
    # shank (run_evolution does), whose open end carries an artificial edge field.
    active = np.nonzero(ratio > min_ratio)[0]
    last = int(active.max()) if len(active) else max(len(rm) // 4, 2)
    last = max(last, 2)
    s_launch = np.linspace(0, s_mid[last], n_traj)
    s_launch[0] = 1e-6 * s_mid[last] + 0.25 * p.length[0]
    R_apex = p.z0[0] - _centre_z(p)
    far = far_factor * R_apex
    offset = offset_frac * R_apex
    r_l = np.interp(s_launch, s_mid, rm); z_l = np.interp(s_launch, s_mid, zm)
    th_l = np.empty(n_traj); th_d = np.empty(n_traj)
    for k in range(n_traj):
        th_l[k], th_d[k] = trace(sol, r_l[k], z_l[k], far, offset)
    return {"s": s_launch, "theta_launch": th_l, "theta_det": th_d, "r": r_l, "z": z_l}
