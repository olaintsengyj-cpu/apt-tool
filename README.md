# apttool

Open-source atom probe tomography (APT) toolkit in Python.

Planned scope:

1. **File I/O and ranging** (done in 0.1): `.pos`, `.epos`, `.apt` (AP Suite), `.rrng`, `.rng`, AP Suite CSV exports; vectorised ranging and composition.
2. **Reconstruction** (0.2): Bas protocol with shank-angle radius evolution, and FaCt (facet-constrained initial surface + per detector-bin reconstruction). See `examples/fact_mos2.py`.
3. **Electrostatic field-evaporation simulation** (0.3, 2D axisymmetric): conducting tip, axisymmetric BEM field solver, layered phases with their own evaporation fields, shape evolution, ion trajectories and surface-to-detector mapping, synthetic APT data with ground truth (`apttool.sim`, `examples/sim_mos2_al2o3.py`). Next: dielectric phases, 3D, TAPSim-style atomistic evaporation.
4. **Simulation-informed correction and post-analysis** (clusters, proxigrams via existing open-source tools).

## Install

```bash
pip install -e .[fast,dev]
pytest
```

## Quick start

```python
import apttool as at

# from detector hits (ePOS / APT); reflectron correction hook is identity for now
df = at.load_detector_data("run.epos", flight_length=100.0, range_file="run.rrng")

# or from two AP Suite CSV exports (recon + ICF=1 with rTip), as in the MoS2 notebooks
df = at.load_apsuite_pair("recon_icf130.csv", "recon_icf100.csv", "run.rrng")
```

Columns: `mass, x, y, z, seq, theta, theta_x, theta_y, ion, n_atoms, volume`.
`seq` is the evaporation order (1-based) and is always preserved.

## Running heavy jobs on the laptop

See `CLAUDE.md`: everything memory-heavy or longer than about a minute goes through `mem_gate`.
