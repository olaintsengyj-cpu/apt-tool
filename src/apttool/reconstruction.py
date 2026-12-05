"""Point-projection reconstruction: Bas protocol and FaCt (facet-constrained).

Conventions (same as the original MoS2 notebooks)
------------------------------------------------
* Input table needs ``theta``, ``theta_x``, ``theta_y`` (emission angles from
  :mod:`apttool.detector`) and ``volume`` (atomic volume per ion, nm^3, from
  ranging), in evaporation order.
* ``icf`` multiplies tan(theta): lateral position = R * icf * tan(theta).
* ``z`` is depth measured *into* the specimen (positive), z = dz_apex + dz_sphere.
  Plot ``-z`` to have the tip apex on top.
* Radius evolution with shank angle alpha:  dR = dz * sin(a) / (1 - sin(a)).

Bas (global)
    dz_i = Omega_i / (eta * pi * icf^2 * tan^2(theta_max) * R_i^2)
    ion i is placed with the radius and depth *before* its own increment.

FaCt (per detector bin, Tseng et al.)
    The detector (tan theta_x, tan theta_y) plane is cut into bins; every bin
    has its own apex depth and radius, so a non-spherical, faceted surface can
    be followed. In bin (j, k)
    dz_i = Omega_i * para_bin / R_jk^2,
    para_bin = 1 / (eta * icf^2 * dtan_x * dtan_y)   (bin area in tan space),
    which for an n x n grid over [-t, t]^2 equals n^2 / (4 eta icf^2 t^2).
    The radius is incremented first and the ion is placed *after* its
    increment (as in the notebook).
    The initial surface comes from :func:`facet_initial_depth`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ._accel import njit


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def shank_factor(alpha_deg: float) -> float:
    s = np.sin(np.deg2rad(alpha_deg))
    return s / (1.0 - s)


def _place(R, dz_apex, theta, theta_x, theta_y, icf):
    """Ions on a spherical cap of radius R whose apex is at depth dz_apex."""
    rho = R * np.tan(theta) * icf
    phi = np.arctan2(np.tan(theta_y), np.tan(theta_x))
    x = rho * np.cos(phi)
    y = rho * np.sin(phi)
    dz_p = R * (1.0 - np.sqrt(np.clip(1.0 - (x * x + y * y) / (R * R), 0.0, None)))
    return x, y, dz_p + dz_apex, dz_p


# ----------------------------------------------------------------------------
# Bas protocol
# ----------------------------------------------------------------------------

@njit(cache=True)
def _bas_kernel(vol, r0, para, f_alpha):
    n = vol.shape[0]
    R = np.empty(n)
    dz = np.empty(n)
    r = r0
    z = 0.0
    for i in range(n):
        R[i] = r
        dz[i] = z
        step = para / (r * r) * vol[i]
        z += step
        r += f_alpha * step
    return R, dz


def bas_reconstruction(
    df: pd.DataFrame,
    r0: float,
    icf: float,
    eta: float,
    tan_max: float,
    alpha_deg: float = 0.0,
) -> pd.DataFrame:
    """Classic Bas reconstruction with radius evolution from the shank angle.

    Returns a DataFrame with columns x, y, z, R, dz_apex (same index as df).
    ``tan_max`` is tan(theta_max) of the detector ROI used (e.g. 0.35).
    """
    para = 1.0 / (eta * np.pi * icf**2 * tan_max**2)
    R, dz = _bas_kernel(df["volume"].to_numpy(np.float64), float(r0), para, shank_factor(alpha_deg))
    x, y, z, _ = _place(R, dz, df["theta"].to_numpy(), df["theta_x"].to_numpy(), df["theta_y"].to_numpy(), icf)
    return pd.DataFrame({"x": x, "y": y, "z": z, "R": R, "dz_apex": dz}, index=df.index)


# ----------------------------------------------------------------------------
# detector grid
# ----------------------------------------------------------------------------

@dataclass
class DetectorGrid:
    """Binning of the (tan theta_x, tan theta_y) detector plane.

    ``ix``/``iy`` index arrays have shape ``shape``; ``node_tan_x[i]`` and
    ``node_tan_y[j]`` give the tan coordinates of bin (i, j), used to evaluate
    the initial facet surface.
    """
    edges_x: np.ndarray
    edges_y: np.ndarray
    node_tan_x: np.ndarray
    node_tan_y: np.ndarray
    right: bool = True
    shape: tuple = field(init=False)

    def __post_init__(self):
        self.shape = (len(self.node_tan_x), len(self.node_tan_y))

    @classmethod
    def regular(cls, tan_max: float, n: int) -> "DetectorGrid":
        """n x n bins over [-tan_max, tan_max]^2, facet evaluated at bin centres.

        This is the recommended grid: bin index, facet position and bin area are
        all consistent, so para_bin follows from the real bin size.
        """
        e = np.linspace(-tan_max, tan_max, n + 1)
        c = 0.5 * (e[1:] + e[:-1])
        # digitize with interior edges -> 0..n-1
        return cls(e[1:-1], e[1:-1], c, c, right=False)

    @classmethod
    def notebook(cls, theta_x: np.ndarray, theta_y: np.ndarray, bins: int, tan_max: float) -> "DetectorGrid":
        """Exactly the binning of the original notebooks.

        Edges: ``linspace(min, max, bins)`` of the data, ``np.digitize(..., right=True)``;
        arrays of size (bins+1)^2; facet nodes ``linspace(-tan_max, tan_max, bins+1)``.
        Kept only to reproduce old results: the bin width ((max-min)/(bins-1)), the
        facet node spacing (2 tan_max / bins) and the notebook constant (bins+1)^2
        do not agree with each other. Use :meth:`regular` for new work.
        """
        tx, ty = np.tan(theta_x), np.tan(theta_y)
        ex = np.linspace(tx.min(), tx.max(), bins)
        ey = np.linspace(ty.min(), ty.max(), bins)
        nodes = np.linspace(-tan_max, tan_max, bins + 1)
        return cls(ex, ey, nodes, nodes.copy(), right=True)

    def assign(self, theta_x: np.ndarray, theta_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ix = np.digitize(np.tan(theta_x), self.edges_x, right=self.right)
        iy = np.digitize(np.tan(theta_y), self.edges_y, right=self.right)
        return ix.astype(np.int64), iy.astype(np.int64)

    @property
    def bin_area(self) -> float:
        """Bin area in tan space, from the actual bin edges (used for para_bin)."""
        dx = np.diff(self.edges_x).mean()
        dy = np.diff(self.edges_y).mean()
        return float(dx * dy)


# ----------------------------------------------------------------------------
# facet-constrained initial surface
# ----------------------------------------------------------------------------

@dataclass
class Facet:
    """One planar facet cutting the spherical cap (parameters as in the notebook).

    theta0   : offset angle of the facet plane (rad)          (notebook: theta_0)
    tilt     : tilt term, already multiplied by icf if wanted  (notebook: theta_tilt)
    phi0     : azimuth of the tilt direction (rad)             (notebook: phi_0)
    """
    theta0: float
    tilt: float
    phi0: float


def facet_sequence(grid: DetectorGrid, facets: list[Facet], R0: float, icf: float,
                   eta: float, tan_max: float, omega: float, legacy_icf3: bool = False) -> np.ndarray:
    """Number of ions evaporated in each bin before the facet is consumed.

    n_seq = b R0^3 [cos(th) - cos(th0) + (sin(th0) + sin(th) cos(phi - phi0)) * tilt],
    b = pi eta icf^2 tan_max^2 / omega, th = arctan(icf * tan_r), summed over facets,
    clipped at 0 and truncated to int.

    With this b the initial depth from :func:`facet_initial_depth` is purely
    geometric, z = R0 * [...], independent of omega. The original notebook
    used icf^3 in b (a mistake, confirmed by the author); ``legacy_icf3=True``
    reproduces it, which scales all facet depths by icf.
    """
    TX, TY = np.meshgrid(grid.node_tan_x, grid.node_tan_y, indexing="ij")
    th = np.arctan(np.hypot(TX, TY) * icf)
    ph = np.arctan2(TY, TX)
    b = np.pi * eta * icf ** (3 if legacy_icf3 else 2) * tan_max**2 / omega
    total = np.zeros(grid.shape, dtype=np.int64)
    for f in facets:
        n = b * R0**3 * (np.cos(th) - np.cos(f.theta0) + (np.sin(f.theta0) + np.sin(th) * np.cos(ph - f.phi0)) * f.tilt)
        total += np.maximum(0, n).astype(np.int64)
    return total


def facet_initial_depth(n_seq: np.ndarray, R0: float, icf: float, eta: float, tan_max: float,
                        omega: float) -> np.ndarray:
    """Initial apex depth per bin: z = n_seq * omega / (pi eta icf^2 tan_max^2 R0^2)."""
    para = 1.0 / (eta * np.pi * icf**2 * tan_max**2)
    return para / R0**2 * omega * n_seq


# ----------------------------------------------------------------------------
# FaCt reconstruction
# ----------------------------------------------------------------------------

@njit(cache=True)
def _fact_kernel(ix, iy, vol, R_grid, z_grid, para, f_alpha):
    n = vol.shape[0]
    R_out = np.empty(n)
    z_out = np.empty(n)
    for i in range(n):
        a = ix[i]
        b = iy[i]
        r = R_grid[a, b]
        r = r + f_alpha * para / (r * r) * vol[i]
        R_grid[a, b] = r
        z_grid[a, b] += para / (r * r) * vol[i]
        R_out[i] = r
        z_out[i] = z_grid[a, b]
    return R_out, z_out


def fact_reconstruction(
    df: pd.DataFrame,
    grid: DetectorGrid,
    r0: float,
    icf: float,
    eta: float,
    alpha_deg: float = 0.0,
    z_initial: np.ndarray | None = None,
    para: float | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Facet-constrained, per-bin reconstruction.

    ``z_initial``: initial apex depth per bin (from :func:`facet_initial_depth`),
    zeros if None. ``para`` overrides the per-bin constant; by default it is
    1 / (eta icf^2 bin_area) from the real bin size (recommended). To reproduce
    the original notebooks pass para=(bins+1)**2 / (4 eta icf^2 tan_max^2)
    together with ``DetectorGrid.notebook``.

    Returns (positions DataFrame with x, y, z, R, dz_apex, ix, iy; final state dict
    with ``R_grid`` and ``z_grid``).
    """
    if para is None:
        para = 1.0 / (eta * icf**2 * grid.bin_area)
    ix, iy = grid.assign(df["theta_x"].to_numpy(), df["theta_y"].to_numpy())
    R_grid = np.full(grid.shape, float(r0))
    z_grid = np.zeros(grid.shape) if z_initial is None else np.array(z_initial, dtype=np.float64, copy=True)
    R, dz = _fact_kernel(ix, iy, df["volume"].to_numpy(np.float64), R_grid, z_grid, float(para), shank_factor(alpha_deg))
    x, y, z, _ = _place(R, dz, df["theta"].to_numpy(), df["theta_x"].to_numpy(), df["theta_y"].to_numpy(), icf)
    out = pd.DataFrame({"x": x, "y": y, "z": z, "R": R, "dz_apex": dz, "ix": ix, "iy": iy}, index=df.index)
    return out, {"R_grid": R_grid, "z_grid": z_grid, "para": para}
