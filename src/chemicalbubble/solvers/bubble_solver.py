from dataclasses import replace

from chemicalbubble.solvers.physical_validity import physical_validity
from chemicalbubble.solvers.fluid.profile import profile
from chemicalbubble.solvers.profiles.deflagration import Deflagration
from chemicalbubble.solvers.profiles.detonation import Detonation
from chemicalbubble.solvers.profiles.hybrid import Hybrid
from chemicalbubble.solvers.roots.refine import refine
from chemicalbubble.solvers.roots.root_search import search_root
from chemicalbubble.solvers.solution import Solution

ROOT_TOL = 1e-7  # Error (total) below which a solve counts as converged
_PROFILE_SOLVERS = {"detonation": Detonation, "deflagration": Deflagration, "hybrid": Hybrid}


class BubbleSolver:
    """Stationary bubble-wall solutions for an `EoSSystem`.

    The solver holds no state: every call returns a `Solution`.

        solver = BubbleSolver(EoSSystem(eos_m, eos_p))
        solution = solver.solve("hybrid", dV, v_w, T_n, number_conservation=False)
        xi, v, T, mu = solver.profile(solution)
    """

    def __init__(self, system):
        self.system = system

    def solve(self, kind, dV, v_w, T_n, mu_n=0.0, *, number_conservation=True,
              use_constraints=True, bounds=None, refine_root=True, find_root=False) -> Solution:
        """Solve one bubble wall. The result's `physical_validity` says whether the state is in the range of `kind` (deflagration
        v_w < cs_m, hybrid v_w > cs_m, detonation cs_m < v_m <= v_w; see `physical_validity`); the solution is returned either way.

        Args:
            kind: "detonation", "deflagration" or "hybrid"
            dV: vacuum energy difference between the phases
            v_w: wall velocity
            T_n: nucleation temperature (far ahead of the wall)
            mu_n: chemical potential far ahead of the wall
            number_conservation: conserve the particle number across the wall and in the fluid
            use_constraints: SLSQP with physical constraints (True) or L-BFGS-B without
            refine_root: refine the result (default) to an exact root of the matching equations (see `refine`); the
                minimiser's solution is kept where that fails or leaves its branch
            find_root: if the result has Error (total) >= ROOT_TOL, search the matching equations for an exact root
                with winding numbers (see `root_search`); costs seconds per failed point
            bounds: bounds on the state behind the wall, keys "T-" and "mu-" as [low, high]
        """
        if kind not in _PROFILE_SOLVERS:
            raise ValueError(f"kind must be one of {sorted(_PROFILE_SOLVERS)}, got {kind!r}")
        profile_solver = _PROFILE_SOLVERS[kind](self.system, dV, v_w, T_n, mu_n, number_conservation, bounds)
        solution = replace(profile_solver.solve(use_constraints), method="minimiser")
        if refine_root:
            solution = refine(self.system, solution)
        if find_root and not solution.error < ROOT_TOL:
            root, stats = search_root(self.system, kind, dV, v_w, T_n, mu_n, number_conservation)
            solution = replace(root or solution, winding_status=stats["status"])
        return replace(solution, physical_validity=physical_validity(self.system, solution))

    def profile(self, solution, normalize=False, tau=(100, -100), accuracy=10_000):
        """Fluid profile (xi, v, T, mu) of a `Solution`; see `chemicalbubble.solvers.fluid.profile`."""
        return profile(self.system, solution, normalize, tau, accuracy)
