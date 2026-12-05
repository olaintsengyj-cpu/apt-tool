"""Axisymmetric boundary-element solver for a conducting tip.

The tip surface is a curve in the (r, z) half plane, revolved about the z axis.
It is cut into straight panels; each panel carries a uniform surface charge
density. Collocation at panel midpoints with the tip held at potential V
(free space, zero at infinity) gives a dense linear system.

Units: lengths in nm, potentials in V, and we solve for sigma / eps0, which on
a conductor *is* the normal surface field in V/nm. So ``solve`` directly returns
the surface field that drives field evaporation.

Kernel: potential at (r, z) of a ring of radius a at height z' carrying
sigma/eps0 per unit area over arc length ds:

    dphi = (sigma/eps0) * a * K(m) / (pi * rho_plus) ds,
    rho_plus^2 = (r + a)^2 + (z - z')^2,  m = 4 r a / rho_plus^2,

K the complete elliptic integral of the first kind (parameter m). The
log singularity of the self panel is integrated analytically.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ellipe, ellipk

_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)
_GL_X = 0.5 * (_GL_X + 1.0)   # map to [0, 1]
_GL_W = 0.5 * _GL_W


@dataclass
class Panels:
    """Straight panels between consecutive profile nodes."""
    r0: np.ndarray
    z0: np.ndarray
    r1: np.ndarray
    z1: np.ndarray

    @classmethod
    def from_profile(cls, r: np.ndarray, z: np.ndarray) -> "Panels":
        r = np.asarray(r, float); z = np.asarray(z, float)
        return cls(r[:-1], z[:-1], r[1:], z[1:])

    @property
    def n(self) -> int:
        return len(self.r0)

    @property
    def length(self) -> np.ndarray:
        return np.hypot(self.r1 - self.r0, self.z1 - self.z0)

    @property
    def mid(self) -> tuple[np.ndarray, np.ndarray]:
        return 0.5 * (self.r0 + self.r1), 0.5 * (self.z0 + self.z1)

    @property
    def normal(self) -> tuple[np.ndarray, np.ndarray]:
        """Unit normal (n_r, n_z) to the right of the travel direction.

        For a profile running from the apex (on the axis, top) outwards and down
        the shank, this points out of the tip into vacuum.
        """
        L = self.length
        tr, tz = (self.r1 - self.r0) / L, (self.z1 - self.z0) / L
        return -tz, tr

    @property
    def area(self) -> np.ndarray:
        rm, _ = self.mid
        return 2 * np.pi * rm * self.length


def _ring_kernel(r, z, a, zp):
    """a K(m) / (pi rho_plus); broadcasting."""
    rho2 = (r + a) ** 2 + (z - zp) ** 2
    m = np.clip(4 * r * a / rho2, 0.0, 1.0 - 1e-15)
    return a * ellipk(m) / (np.pi * np.sqrt(rho2))


def influence_matrix(p: Panels) -> np.ndarray:
    """A[i, j] = potential at midpoint i from unit sigma/eps0 on panel j."""
    rm, zm = p.mid
    # quadrature points on every panel: shape (n, q)
    qr = p.r0[:, None] + (p.r1 - p.r0)[:, None] * _GL_X[None, :]
    qz = p.z0[:, None] + (p.z1 - p.z0)[:, None] * _GL_X[None, :]
    w = p.length[:, None] * _GL_W[None, :]
    A = np.einsum("ijq,jq->ij", _ring_kernel(rm[:, None, None], zm[:, None, None], qr[None], qz[None]), w)
    # self panels: K(m) = [K + 0.5 ln(1-m)] - 0.5 ln(1-m); integrate the log part analytically
    A[np.diag_indices(p.n)] = _self_term(p)
    return A


def _self_term(p: Panels) -> np.ndarray:
    rm, zm = p.mid
    L = p.length
    # split the panel in two halves at the collocation point; on each half use
    # Gauss for the smooth part, analytic for -0.5*ln((s)^2/rho+^2) ~ -ln|s| + ln rho+
    out = np.zeros(p.n)
    for sgn in (-1.0, 1.0):
        s = 0.5 * L[:, None] * _GL_X[None, :]                    # distance from midpoint
        w = 0.5 * L[:, None] * _GL_W[None, :]
        tr = (p.r1 - p.r0) / L; tz = (p.z1 - p.z0) / L
        a = rm[:, None] + sgn * s * tr[:, None]
        zp = zm[:, None] + sgn * s * tz[:, None]
        rho2 = (rm[:, None] + a) ** 2 + (zm[:, None] - zp) ** 2
        m = np.clip(4 * rm[:, None] * a / rho2, 0.0, 1.0 - 1e-15)
        one_minus_m = np.maximum(1.0 - m, 1e-300)
        pref = a / (np.pi * np.sqrt(rho2))
        smooth = pref * (ellipk(m) + 0.5 * np.log(one_minus_m))
        # -0.5 ln(1-m) = -ln(s) + ln(rho+)   (since 1-m = s^2/rho+^2 on a straight panel)
        regular_log = pref * np.log(np.sqrt(rho2))
        out += np.sum(w * (smooth + regular_log), axis=1)
        # singular part: -pref(s) ln s ; take pref at s->0 analytically, remainder by Gauss
        pref0 = np.full(p.n, 1.0 / (2 * np.pi))               # a/(pi rho+) at s = 0
        h = 0.5 * L
        out += pref0 * -(h * np.log(h) - h)                   # -int_0^h ln s ds
        out += np.sum(w * -(pref - pref0[:, None]) * np.log(s), axis=1)
    return out


@dataclass
class FieldSolution:
    panels: Panels
    sigma: np.ndarray     # sigma/eps0 = normal surface field (V/nm) for the solved voltage
    voltage: float

    @property
    def surface_field(self) -> np.ndarray:
        return self.sigma

    def potential(self, r: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Potential at arbitrary points off the surface."""
        p = self.panels
        r = np.asarray(r, float); z = np.asarray(z, float)
        shape = np.broadcast(r, z).shape
        r = np.broadcast_to(r, shape).ravel(); z = np.broadcast_to(z, shape).ravel()
        qr = p.r0[:, None] + (p.r1 - p.r0)[:, None] * _GL_X[None, :]
        qz = p.z0[:, None] + (p.z1 - p.z0)[:, None] * _GL_X[None, :]
        w = (p.length[:, None] * _GL_W[None, :]) * self.sigma[:, None]
        out = np.empty(len(r))
        for s in range(0, len(r), 256):
            k = _ring_kernel(r[s:s + 256, None, None], z[s:s + 256, None, None], qr[None], qz[None])
            out[s:s + 256] = np.einsum("ijq,jq->i", k, w)
        return out.reshape(shape)

    def field(self, r: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Electric field (E_r, E_z) at points off the surface (analytic ring field)."""
        p = self.panels
        r = np.atleast_1d(np.asarray(r, float)); z = np.atleast_1d(np.asarray(z, float))
        qr = (p.r0[:, None] + (p.r1 - p.r0)[:, None] * _GL_X[None, :]).ravel()
        qz = (p.z0[:, None] + (p.z1 - p.z0)[:, None] * _GL_X[None, :]).ravel()
        w = ((p.length[:, None] * _GL_W[None, :]) * self.sigma[:, None]).ravel()
        Er = np.empty(len(r)); Ez = np.empty(len(r))
        for s in range(0, len(r), 512):
            Er[s:s + 512], Ez[s:s + 512] = _ring_field(r[s:s + 512, None], z[s:s + 512, None], qr[None], qz[None], w[None])
        return Er, Ez


def _ring_field(r, z, a, zp, w):
    """Field of rings (weights w = sigma/eps0 * ds) at (r, z): sum over last axis."""
    dz = z - zp
    rho2p = (r + a) ** 2 + dz ** 2
    rho2m = (r - a) ** 2 + dz ** 2
    m = np.clip(4 * r * a / rho2p, 0.0, 1.0 - 1e-15)
    K, E = ellipk(m), ellipe(m)
    sq = np.sqrt(rho2p)
    # ring potential a K(m) / (pi rho+) per unit sigma/eps0 ds; standard ring-charge field:
    Ez = (a / np.pi) * dz * E / (rho2m * sq)
    with np.errstate(divide="ignore", invalid="ignore"):
        Er = a / (2 * np.pi * r * sq) * (K - (a**2 - r**2 + dz**2) / rho2m * E)
        Er = np.where(r > 1e-12, Er, 0.0)
    return np.sum(w * Er, axis=-1), np.sum(w * Ez, axis=-1)


def solve(r: np.ndarray, z: np.ndarray, voltage: float = 1.0) -> FieldSolution:
    """Solve for the surface charge of a conducting tip held at ``voltage``.

    ``r, z``: profile nodes starting on the axis (r = 0) at the apex and running
    outward along the surface. Returns the normal field on every panel.
    """
    p = Panels.from_profile(r, z)
    A = influence_matrix(p)
    sigma = np.linalg.solve(A, np.full(p.n, float(voltage)))
    return FieldSolution(p, sigma, float(voltage))
