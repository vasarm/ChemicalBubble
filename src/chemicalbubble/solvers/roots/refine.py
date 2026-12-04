from dataclasses import replace

import numpy as np
import scipy as sc

from chemicalbubble.solvers.profiles.base import T_MIN
from chemicalbubble.solvers.roots.make_matching_equations import make_matching_equations
from chemicalbubble.solvers.solution import Solution

TOL = 1e-10          # max |F| of a refined root
FAR = 0.1            # relative distance of (v_free, T_m) from the minimiser's point beyond which the root is "refined_far_from_start"


def refine(system, solution, tol=TOL, far=FAR) -> Solution:
    """Newton-refine `solution` to an exact root of the matching equations.

    The minimiser stops at Error (total) ~ 1e-7; this solves F(v_free, T_m) = 0 (see `make_matching_equations`) starting from its result.
    Returns the refined solution, or `solution` itself if the refinement does not apply or fails. Either way the result's
    `refine_status` says which:
      "refined"                exact root, max |F| < tol, replaces the minimiser's result
      "refined_far_from_start" the same, but the root lies more than `far` (relative, in v_free or T_m) from the minimiser's
                               point: the minimiser may have stopped in a poor place, or the point has another physical
                               root; check these
      "not_available"          heat bath with number conservation: `make_matching_equations` is not defined
      "not_converged"          least squares did not reach max |F| < tol (a near-miss, no exact root nearby)
      "unphysical"             the root is unphysical (no shock wave, or v_m not supersonic behind a detonation)
      "no_improvement"         the solution was already exact (max |F| < tol, Error (total) = 0.5 |F|^2 < tol^2 / 2), or the
                               root's Error (total) is not smaller than the minimiser's
      "failed"                 an exception
    """
    kind, nc = solution.kind, solution.number_conservation
    mu_n = solution.mu_n if solution.mu_n == solution.mu_n else None  # None or NaN (from a table): no chemical potential
    try:
        F = make_matching_equations(system, kind, solution.dV, solution.v_w, solution.T_n, mu_n or 0.0, nc)
    except NotImplementedError:
        return replace(solution, refine_status="not_available")
    if solution.error is not None and solution.error < 0.5 * tol**2:
        # already exact: a second solve would only change the error by rounding, which differs between machines
        return replace(solution, refine_status="no_improvement")
    v_start = solution.v_m if kind == "detonation" else solution.v_p
    start = np.array([v_start, solution.T_m])

    def residual(point):
        try:
            return np.asarray(F(*point), dtype=float)
        except Exception:  # no shock wave at this trial point
            return np.full(2, 1e6)

    v_max = 1.0 if kind == "detonation" else solution.v_w
    try:
        root = sc.optimize.least_squares(residual, start, bounds=([0.0, T_MIN], [v_max, np.inf]), x_scale="jac",
                                         xtol=1e-15, ftol=1e-15, gtol=1e-15)
        v_free, T_m = root.x
        if not np.max(np.abs(root.fun)) < tol:
            return replace(solution, refine_status="not_converged")
        if not F.physical(v_free, T_m):
            return replace(solution, refine_status="unphysical")
        F(v_free, T_m)  # leaves the state at the root in F.profile_solver.result
        refined = F.profile_solver.finish()
    except Exception:
        return replace(solution, refine_status="failed")
    if not refined.error < solution.error:
        return replace(solution, refine_status="no_improvement")
    moved_far = not np.all(np.abs(root.x - start) <= far * np.abs(start))
    return replace(refined, method="refine", refine_status="refined_far_from_start" if moved_far else "refined")
