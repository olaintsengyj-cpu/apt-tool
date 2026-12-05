import numpy as np
import pandas as pd
import pytest

from apttool.reconstruction import (DetectorGrid, Facet, bas_reconstruction, fact_reconstruction,
                                    facet_initial_depth, facet_sequence, shank_factor)


def _ions(n=20000, seed=0, tan_max=0.3):
    rng = np.random.default_rng(seed)
    r = tan_max * np.sqrt(rng.random(n)); a = rng.random(n) * 2 * np.pi
    tx, ty = r * np.cos(a), r * np.sin(a)
    return pd.DataFrame({"theta_x": np.arctan(tx), "theta_y": np.arctan(ty),
                         "theta": np.arctan(np.hypot(tx, ty)), "volume": np.full(n, 0.02)})


def test_bas_constant_radius_linear_depth():
    df = _ions()
    out = bas_reconstruction(df, r0=50, icf=1.5, eta=0.5, tan_max=0.3, alpha_deg=0)
    step = 0.02 / (0.5 * np.pi * 1.5**2 * 0.3**2 * 50**2)
    np.testing.assert_allclose(out["dz_apex"], np.arange(len(df)) * step)
    assert np.allclose(out["R"], 50)


def test_bas_radius_grows_with_shank_angle():
    out = bas_reconstruction(_ions(), r0=50, icf=1.5, eta=0.5, tan_max=0.3, alpha_deg=10)
    dR = out["R"].iloc[-1] - 50
    dz = out["dz_apex"].iloc[-1]
    assert dR == pytest.approx(shank_factor(10) * dz, rel=1e-2)


def test_lateral_position():
    df = _ions(10)
    out = bas_reconstruction(df, r0=40, icf=1.3, eta=0.5, tan_max=0.3)
    rho = np.hypot(out.x, out.y)
    np.testing.assert_allclose(rho, 40 * 1.3 * np.tan(df.theta), rtol=1e-12)


def test_fact_uniform_flux_matches_bas_depth():
    # a flat initial surface and uniform hits: every bin advances like Bas on average
    df = _ions(200000, tan_max=0.3)
    grid = DetectorGrid.regular(0.3, 6)
    f, st = fact_reconstruction(df, grid, r0=50, icf=1.5, eta=0.5, alpha_deg=0)
    b = bas_reconstruction(df, r0=50, icf=1.5, eta=0.5, tan_max=0.3)
    centre = st["z_grid"][2:4, 2:4].mean()
    # each bin gets N * A_bin / (pi t^2) hits, so its depth equals the Bas depth
    assert centre == pytest.approx(b["dz_apex"].iloc[-1], rel=0.02)


def test_facet_initial_depth_shape_and_sign():
    grid = DetectorGrid.regular(0.35, 21)
    n = facet_sequence(grid, [Facet(0.04, 0.17 * 1.65, np.pi / 4)], 105, 1.65, 0.52, 0.35, 0.02)
    z = facet_initial_depth(n, 105, 1.65, 0.52, 0.35, 0.02)
    assert n.shape == (21, 21) and (n >= 0).all() and n.max() > 0
    assert np.all(z >= 0)
    # the facet is tilted towards phi = pi/4: that corner is consumed more
    assert z[11:, 11:].sum() > z[:10, :10].sum()


def test_facet_depth_is_geometric_and_omega_free():
    grid = DetectorGrid.regular(0.35, 31)
    f = [Facet(0.04, 0.17 * 1.65, np.pi / 4)]
    z = [facet_initial_depth(facet_sequence(grid, f, 105, 1.65, 0.52, 0.35, om), 105, 1.65, 0.52, 0.35, om)
         for om in (0.0085, 0.02)]
    np.testing.assert_allclose(z[0], z[1], atol=0.02)        # only int truncation differs
    TX, TY = np.meshgrid(grid.node_tan_x, grid.node_tan_y, indexing="ij")
    th = np.arctan(np.hypot(TX, TY) * 1.65); ph = np.arctan2(TY, TX)
    geo = 105 * np.maximum(0, np.cos(th) - np.cos(0.04) + (np.sin(0.04) + np.sin(th) * np.cos(ph - np.pi / 4)) * 0.17 * 1.65)
    np.testing.assert_allclose(z[0], geo, atol=0.01)
    legacy = facet_initial_depth(facet_sequence(grid, f, 105, 1.65, 0.52, 0.35, 0.0085, legacy_icf3=True),
                                 105, 1.65, 0.52, 0.35, 0.0085)
    np.testing.assert_allclose(legacy, 1.65 * geo, atol=0.02)


def test_volumes_from_atoms():
    import apttool as at
    r = pd.DataFrame({"lower": [1.0, 5.0, 9.0], "upper": [2.0, 6.0, 10.0], "volume": [0.1, 0.2, 0.3],
                      "ion": ["MoS2", "AlO", "Ga"], "composition": [{"Mo": 1, "S": 2}, {"Al": 1, "O": 1}, {"Ga": 1}],
                      "n_atoms": [3, 2, 1], "color": ["", "", ""]})
    out = at.volumes_from_atoms(r, at.ATOM_VOLUMES_MOS2_SAPPHIRE)
    np.testing.assert_allclose(out["volume"], [3 * 0.0175, 2 * 0.0085, 0.3])
    with pytest.raises(KeyError):
        at.volumes_from_atoms(r, at.ATOM_VOLUMES_MOS2_SAPPHIRE, keep_missing=False)
