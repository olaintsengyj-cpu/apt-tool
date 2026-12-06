"""Axisymmetric BEM with conductors and (anisotropic) dielectric interfaces.

Indirect single-layer formulation: every boundary panel carries an unknown
total surface charge sigma (in units of eps0, so sigma is a field in V/nm),
radiating in free space. Two kinds of boundary condition:

* conductor panel:   phi = V at its midpoint
* dielectric interface between an "in" and an "out" medium, unit normal n
  pointing from in to out, no free charge:

      n . eps_out . E_out = n . eps_in . E_in
      E_out = Ebar + sigma/2 n,   E_in = Ebar - sigma/2 n

  with Ebar the principal-value field of all charges at the midpoint.
  Permittivities are uniaxial about the tip axis: (eps_r, eps_z); vacuum is
  (1, 1). For a layer whose c axis is along the tip axis (MoS2 lying on the
  substrate) eps_r = eps_parallel, eps_z = eps_perpendicular.

Approximation: for an anisotropic medium the polarisation also leaves volume
charge (div E != 0 inside); only surface charges are kept. This is exact for
isotropic media and a good approximation for thin anisotropic layers.

Units: nm, V. The outward normal field at an outer surface, E_out . n, is
what drives field evaporation (``FieldSolutionMixed.surface_field``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bem_axisym import Panels, _GL_W, _GL_X, _ring_field, _ring_kernel, influence_matrix

_GL16_X, _GL16_W = np.polynomial.legendre.leggauss(16)
_GL16_X = 0.5 * (_GL16_X + 1.0)
_GL16_W = 0.5 * _GL16_W

VACUUM = (1.0, 1.0)


def _concat(ps: list[Panels]) -> Panels:
    return Panels(*(np.concatenate([getattr(p, k) for p in ps]) for k in ("r0", "z0", "r1", "z1")))


def field_matrices(p: Panels) -> tuple[np.ndarray, np.ndarray]:
    """Er[i, j], Ez[i, j]: principal-value field at midpoint i from unit sigma on panel j."""
    rm, zm = p.mid
    qr = p.r0[:, None] + (p.r1 - p.r0)[:, None] * _GL_X[None, :]
    qz = p.z0[:, None] + (p.z1 - p.z0)[:, None] * _GL_X[None, :]
    w = p.length[:, None] * _GL_W[None, :]
    n, q = p.n, len(_GL_X)
    Er = np.empty((n, n)); Ez = np.empty((n, n))
    for s in range(0, n, 64):
        e = slice(s, min(s + 64, n))
        er, ez = _ring_field_full(rm[e, None, None], zm[e, None, None], qr[None], qz[None])
        Er[e] = np.einsum("ijq,jq->ij", er, w)
        Ez[e] = np.einsum("ijq,jq->ij", ez, w)
    # self panels: symmetric Gauss on both halves cancels the odd 1/s singularity
    tr = (p.r1 - p.r0) / p.length; tz = (p.z1 - p.z0) / p.length
    h = 0.5 * p.length
    er_s = np.zeros(n); ez_s = np.zeros(n)
    for sgn in (-1.0, 1.0):
        sq = h[:, None] * _GL16_X[None, :]
        a = rm[:, None] + sgn * sq * tr[:, None]
        zp = zm[:, None] + sgn * sq * tz[:, None]
        er, ez = _ring_field_full(rm[:, None], zm[:, None], a, zp)
        ww = h[:, None] * _GL16_W[None, :]
        er_s += np.sum(ww * er, axis=1); ez_s += np.sum(ww * ez, axis=1)
    Er[np.diag_indices(n)] = er_s
    Ez[np.diag_indices(n)] = ez_s
    return Er, Ez


def _ring_field_full(r, z, a, zp):
    """Field per unit (sigma ds) of rings at (r, z), elementwise (no sum)."""
    from scipy.special import ellipe, ellipk
    dz = z - zp
    rho2p = (r + a) ** 2 + dz ** 2
    rho2m = np.maximum((r - a) ** 2 + dz ** 2, 1e-300)
    m = np.clip(4 * r * a / rho2p, 0.0, 1.0 - 1e-15)
    K, E = ellipk(m), ellipe(m)
    sq = np.sqrt(rho2p)
    Ez = (a / np.pi) * dz * E / (rho2m * sq)
    with np.errstate(divide="ignore", invalid="ignore"):
        Er = a / (2 * np.pi * r * sq) * (K - (a**2 - r**2 + dz**2) / rho2m * E)
    Er = np.where(np.broadcast_to(r, Er.shape) > 1e-12, Er, 0.0)
    return Er, Ez


@dataclass
class Boundary:
    """A group of panels with one boundary condition.

    kind "conductor": phi = voltage.
    kind "interface": eps_in / eps_out = (eps_r, eps_z); the panel normal
    (right of travel direction, see Panels.normal) points from in to out.
    ``outer`` marks panels of the tip surface facing vacuum (their outward
    normal field is reported as the surface field).
    """
    panels: Panels
    kind: str
    eps_in: tuple = VACUUM
    eps_out: tuple = VACUUM
    outer: bool = False


@dataclass
class FieldSolutionMixed:
    panels: Panels
    sigma: np.ndarray
    voltage: float
    e_out_n: np.ndarray          # outward normal field on every panel (vacuum side for outer panels)
    outer_mask: np.ndarray

    @property
    def surface_field(self) -> np.ndarray:
        return self.e_out_n[self.outer_mask]

    def field(self, r, z):
        p = self.panels
        r = np.atleast_1d(np.asarray(r, float)); z = np.atleast_1d(np.asarray(z, float))
        qr = (p.r0[:, None] + (p.r1 - p.r0)[:, None] * _GL_X[None, :]).ravel()
        qz = (p.z0[:, None] + (p.z1 - p.z0)[:, None] * _GL_X[None, :]).ravel()
        w = ((p.length[:, None] * _GL_W[None, :]) * self.sigma[:, None]).ravel()
        Er = np.empty(len(r)); Ez = np.empty(len(r))
        for s in range(0, len(r), 512):
            Er[s:s + 512], Ez[s:s + 512] = _ring_field(r[s:s + 512, None], z[s:s + 512, None], qr[None], qz[None], w[None])
        return Er, Ez

    def potential(self, r, z):
        p = self.panels
        r = np.atleast_1d(np.asarray(r, float)); z = np.atleast_1d(np.asarray(z, float))
        qr = p.r0[:, None] + (p.r1 - p.r0)[:, None] * _GL_X[None, :]
        qz = p.z0[:, None] + (p.z1 - p.z0)[:, None] * _GL_X[None, :]
        w = (p.length[:, None] * _GL_W[None, :]) * self.sigma[:, None]
        k = _ring_kernel(r[:, None, None], z[:, None, None], qr[None], qz[None])
        return np.einsum("ijq,jq->i", k, w)


def solve_mixed(boundaries: list[Boundary], voltage: float = 1.0) -> FieldSolutionMixed:
    p = _concat([b.panels for b in boundaries])
    n = p.n
    kind = np.concatenate([[b.kind] * b.panels.n for b in boundaries])
    epi = np.concatenate([np.tile(b.eps_in, (b.panels.n, 1)) for b in boundaries])
    epo = np.concatenate([np.tile(b.eps_out, (b.panels.n, 1)) for b in boundaries])
    outer = np.concatenate([[b.outer] * b.panels.n for b in boundaries]).astype(bool)
    nr, nz = p.normal

    A = np.empty((n, n)); rhs = np.zeros(n)
    cond = kind == "conductor"
    Er, Ez = field_matrices(p)
    if cond.any():
        Phi = influence_matrix(p)
        A[cond] = Phi[cond]
        rhs[cond] = voltage
    itf = ~cond
    if itf.any():
        # (n.eps_out - n.eps_in) . Ebar + 0.5 (n.eps_out.n + n.eps_in.n) sigma = 0
        dr = (epo[:, 0] - epi[:, 0]) * nr
        dz = (epo[:, 1] - epi[:, 1]) * nz
        A_itf = dr[:, None] * Er + dz[:, None] * Ez
        nen = 0.5 * ((epo[:, 0] + epi[:, 0]) * nr**2 + (epo[:, 1] + epi[:, 1]) * nz**2)
        A_itf[np.diag_indices(n)] += nen
        A[itf] = A_itf[itf]
    sigma = np.linalg.solve(A, rhs)
    e_bar_n = (Er @ sigma) * nr + (Ez @ sigma) * nz
    e_out_n = e_bar_n + 0.5 * sigma
    return FieldSolutionMixed(p, sigma, float(voltage), e_out_n, outer)
