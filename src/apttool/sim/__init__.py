"""Field-evaporation simulation (2D axisymmetric, conducting tip)."""
from .bem_axisym import Panels, FieldSolution, solve
from .tip import Material, LayeredSpecimen, EvolutionConfig, tip_profile, evolve_step, run_evolution
from .trajectory import detector_mapping, trace
from .synthetic import synthesize, evaporation_sequence_map
from .bem_mixed import Boundary, FieldSolutionMixed, solve_mixed
