import numpy as np
import pytest

from apttool.sim import (EvolutionConfig, LayeredSpecimen, Material, detector_mapping, run_evolution,
                         solve, synthesize, tip_profile)


def _sphere(n, R=10.0):
    t = np.linspace(0, np.pi, n + 1)
    r, z = R * np.sin(t), R * np.cos(t)
    r[0] = r[-1] = 0.0
    return r, z


@pytest.mark.parametrize("n", [100, 200])
def test_sphere_surface_field(n):
    sol = solve(*_sphere(n), voltage=2.0)
    np.testing.assert_allclose(sol.sigma, 0.2, rtol=2e-4)       # E = V / R


def test_sphere_far_field_and_potential():
    sol = solve(*_sphere(200), voltage=1.0)
    pr, pz = np.array([3.0, 12.0, 20.0]), np.array([15.0, 4.0, -9.0])
    d = np.hypot(pr, pz)
    np.testing.assert_allclose(sol.potential(pr, pz), 10 / d, rtol=1e-4)
    Er, Ez = sol.field(pr, pz)
    np.testing.assert_allclose(np.hypot(Er, Ez), 10 / d**2, rtol=1e-3)
    np.testing.assert_allclose(Er / np.hypot(Er, Ez), pr / d, atol=1e-3)


def test_tip_mapping_is_monotonic_and_compressed():
    r, z = tip_profile(30, 10, 600, n=240)
    sol = solve(r, z)
    s_mid = np.cumsum(sol.panels.length) - 0.5 * sol.panels.length
    ratio = np.where(s_mid < 40, sol.sigma / sol.sigma[0], 0.0)   # cap only
    m = detector_mapping(sol, ratio, n_traj=6)
    assert np.all(np.diff(m["theta_det"]) > 0)
    icf = m["theta_launch"][1:] / m["theta_det"][1:]
    assert np.all((icf > 1.0) & (icf < 2.0))


def test_evolution_resumes_identically(tmp_path):
    spec = LayeredSpecimen([Material("A", 20.0, 0.02), Material("B", 30.0, 0.01)], [-1.0])
    cfg = EvolutionConfig(radius=20, n_active=60, n_steps=6)
    run_evolution(spec, cfg, tmp_path / "full", trajectories=True, n_traj=4, traj_every=3, progress=False)
    cfg_short = EvolutionConfig(radius=20, n_active=60, n_steps=6)
    # simulate an interrupted run: run 6 steps, delete the last 2, run again
    run_evolution(spec, cfg_short, tmp_path / "res", trajectories=True, n_traj=4, traj_every=3, progress=False)
    for k in (4, 5):
        (tmp_path / "res" / f"step_{k:05d}.npz").unlink()
    run_evolution(spec, cfg_short, tmp_path / "res", trajectories=True, n_traj=4, traj_every=3, progress=False)
    a = np.load(tmp_path / "full" / "step_00005.npz"); b = np.load(tmp_path / "res" / "step_00005.npz")
    np.testing.assert_allclose(a["r_next"], b["r_next"]); np.testing.assert_allclose(a["z_next"], b["z_next"])
    df = synthesize(tmp_path / "full", fraction=0.2)
    assert {"theta", "theta_x", "theta_y", "volume", "x_true", "z_true", "seq"} <= set(df.columns)
    assert set(df["ion"].cat.categories) == {"A", "B"}


def test_settings_change_refused(tmp_path):
    spec = LayeredSpecimen([Material("A", 20.0, 0.02)])
    run_evolution(spec, EvolutionConfig(radius=20, n_active=40, n_steps=1), tmp_path, trajectories=False, progress=False)
    with pytest.raises(ValueError):
        run_evolution(spec, EvolutionConfig(radius=25, n_active=40, n_steps=1), tmp_path, trajectories=False, progress=False)
