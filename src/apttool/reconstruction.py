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


# ----------------------------------------------------------------------------
# marker-layer self-calibration of the local imaged area
# ----------------------------------------------------------------------------

def marker_area_calibration(
    df: pd.DataFrame,
    grid: DetectorGrid,
    rec: pd.DataFrame,
    marker: np.ndarray,
    areal_volume: float,
    icf: float,
    eta: float,
    smooth: float = 1.5,
    min_ions: int = 3,
    window: tuple[float, float] = (0.02, 0.98),
    amount: np.ndarray | None = None,
    region: np.ndarray | None = None,
    s_range: tuple[float, float] = (0.0, np.inf),
    window_coarsen: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-bin area correction from a layer whose amount per unit area is known.

    A marker layer (e.g. a monolayer, or a film of known thickness) holds a known
    atomic volume per unit specimen area, ``areal_volume`` (nm^3 per nm^2 = its
    thickness in nm; for a MoS2 monolayer with per-atom volumes, 3 atoms x
    11.6 nm^-2 x Omega). The ion volume a detector bin collects from it,
    divided by ``eta``, gives the true specimen area that bin imaged while the
    layer passed; the reconstruction assumed icf^2 R^2 bin_area. Their ratio
    ``s`` is the local area magnification error (s > 1: the bin saw more area
    than assumed, e.g. over a flat facet).

    ``amount`` (optional, per ion, may be negative): what is summed instead of
    the marker ions' volume, e.g. the number of Mo atoms minus a per-ion
    background from overlapping peaks; ``areal_volume`` is then the marker
    amount per nm^2 (11.6 Mo per nm^2 for a MoS2 monolayer). ``marker`` still
    sets the sequence window.

    With ``amount``, each bin's sequence window is where the cumulative amount
    runs from ``window[0]`` to ``window[1]`` of its total (background-subtracted
    excess), on bins merged ``window_coarsen`` x ``window_coarsen`` for
    statistics; without it, the marker ions' sequence quantiles.

    ``region`` (bool per bin, optional): bins where the layer is known to be
    present and complete; s = 1 elsewhere (a layer that covers only part of the
    specimen would otherwise read as a magnification error). ``s_range`` clips s.

    ``rec`` is a first FaCt pass (its R column gives the radius in use).
    Returns (s per bin, corrected volume per ion): the volumes of all ions in
    a bin inside that bin's marker sequence window are divided by s, so a
    second :func:`fact_reconstruction` pass with them gives the marker layer its
    true thickness and puts everything below it at the right depth.
    """
    from scipy.ndimage import gaussian_filter

    ix, iy = grid.assign(df["theta_x"].to_numpy(), df["theta_y"].to_numpy())
    vol = df["volume"].to_numpy(np.float64)
    seq = np.arange(len(df)) if "seq" not in df else df["seq"].to_numpy()
    R = rec["R"].to_numpy()
    nb = grid.shape
    flat = ix * nb[1] + iy
    m = np.asarray(marker, bool)
    if amount is None:
        V = np.bincount(flat[m], weights=vol[m], minlength=nb[0] * nb[1]).reshape(nb)
    else:
        V = np.bincount(flat, weights=np.asarray(amount, float), minlength=nb[0] * nb[1]).reshape(nb)
    N = np.bincount(flat[m], minlength=nb[0] * nb[1]).reshape(nb)
    R2 = np.bincount(flat[m], weights=R[m] ** 2, minlength=nb[0] * nb[1]).reshape(nb)
    R2_all = np.bincount(flat, weights=R ** 2, minlength=nb[0] * nb[1]).reshape(nb)
    N_all = np.bincount(flat, minlength=nb[0] * nb[1]).reshape(nb)
    R2 = np.where(N > 0, R2 / np.maximum(N, 1), R2_all / np.maximum(N_all, 1))
    inside = N_all > 0
    A_assumed = np.where(inside, icf**2 * R2 * grid.bin_area, 0.0)
    # ratio of smoothed sums (bins hold few marker ions), only where the marker was seen
    Vs = gaussian_filter(V / eta, smooth)
    As = gaussian_filter(areal_volume * A_assumed, smooth)
    seen = gaussian_filter((N > 0).astype(float), smooth) > 0.5
    s_s = np.where(seen & (As > 0), Vs / np.maximum(As, 1e-300), 1.0)
    if region is not None:
        s_s = np.where(np.asarray(region, bool), s_s, 1.0)
    s_s = np.clip(s_s, *s_range)
    vol_new = vol.copy()
    nbins = nb[0] * nb[1]
    lo = np.full(nbins, np.inf); hi = np.full(nbins, -np.inf)
    if amount is None:
        # sequence window of the marker ions per bin
        order = np.argsort(flat[m], kind="stable")
        fm, sm = flat[m][order], seq[m][order]
        starts = np.searchsorted(fm, np.arange(nbins))
        ends = np.searchsorted(fm, np.arange(nbins), side="right")
        for b in np.nonzero(ends - starts >= min_ions)[0]:
            q = np.sort(sm[starts[b]:ends[b]])
            lo[b] = q[int(window[0] * (len(q) - 1))]; hi[b] = q[int(window[1] * (len(q) - 1))]
    else:
        # window from the cumulative excess amount, on coarsened bins
        a = np.asarray(amount, float)
        k = max(int(window_coarsen), 1)
        nc = (-(-nb[0] // k), -(-nb[1] // k))
        cflat = (ix // k) * nc[1] + (iy // k)
        use = a != 0
        order = np.lexsort((seq[use], cflat[use]))
        cf, sq, am = cflat[use][order], seq[use][order], a[use][order]
        starts = np.searchsorted(cf, np.arange(nc[0] * nc[1]))
        ends = np.searchsorted(cf, np.arange(nc[0] * nc[1]), side="right")
        clo = np.full(nc[0] * nc[1], np.inf); chi = np.full(nc[0] * nc[1], -np.inf)
        for c in range(nc[0] * nc[1]):
            if ends[c] - starts[c] < min_ions:
                continue
            cum = np.cumsum(am[starts[c]:ends[c]])
            if cum[-1] <= 0:
                continue
            q = sq[starts[c]:ends[c]]
            clo[c] = q[min(np.searchsorted(cum, window[0] * cum[-1]), len(q) - 1)]
            chi[c] = q[min(np.searchsorted(cum, window[1] * cum[-1]), len(q) - 1)]
        bi, bj = np.divmod(np.arange(nbins), nb[1])
        cb = (bi // k) * nc[1] + (bj // k)
        lo, hi = clo[cb], chi[cb]
    inwin = (seq >= lo[flat]) & (seq <= hi[flat])
    vol_new[inwin] = vol[inwin] / s_s.ravel()[flat[inwin]]
    return s_s, vol_new
