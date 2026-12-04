"""Whether a solution is in the range its kind belongs to: compares the wall velocity with cs_m, and with v_J if asked."""
import functools

import numpy as np

from chemicalbubble.solvers.jouguet import jouguet_velocity

BOUNDARY_TOL = 1e-9  # v_w within this of cs_m counts as on the boundary, which both ranges allow


def sound_speed_behind_wall(system, solution) -> float:
    """cs_m: sound speed of the broken vacuum at the state behind the wall, as the `Hybrid` and `Detonation` profile solvers define it."""
    if solution.number_conservation:
        return float(np.sqrt(system.eos_m.cs2(solution.T_m, solution.mu_m, number_conservation=True)))
    return float(np.sqrt(system.eos_m.cs2(solution.T_m, number_conservation=False)))


@functools.lru_cache(maxsize=None)
def _jouguet_velocity(system, dV, T_n, mu_n, number_conservation) -> float:
    """`jouguet_velocity`, cached: scan rows share (dV, T_n) and one solve takes 0.02 to 0.3 s."""
    return jouguet_velocity(system, dV, T_n, mu_n, number_conservation)


def physical_validity(system, solution, jouguet=False) -> str:
    """Whether the solution's own state is in the range its `kind` belongs to; compares v_w (v_m for a detonation) with cs_m.

      deflagration  v_w < cs_m
      hybrid        v_w > cs_m
      detonation    v_m > cs_m (the weak detonation; v_m = cs_m is the Jouguet detonation) and v_m <= v_w

    The ends belong to both neighbours (within BOUNDARY_TOL). Values:

      "physical"               in the range of its kind
      "deflagration_above_cs"  deflagration with v_w > cs_m: a deflagration needs a subsonic wall; the same wall velocity
                               belongs to a hybrid
      "hybrid_below_cs"        hybrid with v_w < cs_m: v_m = cs_m is then larger than v_w, so the fluid behind the wall moves
                               towards the centre of the bubble and there is no rarefaction wave
      "detonation_below_cs"    detonation with v_m < cs_m (a strong detonation)
      "detonation_inward"      detonation with v_m > v_w: the fluid speeds up through the wall (an expanding, deflagration-like
                               jump) and moves towards the centre of the bubble behind it; these states destroy entropy at the wall
      "not_available"          the state behind the wall is missing or not finite

    The solver does not reject these solutions; they are solutions of the matching equations.

    With `jouguet=True` the wall velocity is also compared with the Jouguet velocity v_J (`jouguet_velocity`, cached per (dV, T_n)):
    hybrids need v_w < v_J and detonations v_w > v_J (deflagrations are not compared, v_J is not computed for them), with three more
    values:

      "hybrid_above_jouguet"      hybrid with v_w > v_J: the same wall velocity belongs to a detonation
      "detonation_below_jouguet"  detonation with v_w < v_J: no detonation exists there
      "jouguet_not_available"     a hybrid or detonation whose v_J the solve did not find (nan), so that end is unknown

    This is off by default: one v_J takes 0.02 to 0.3 s, and the state alone does not show a solution beyond it, because the solver
    stops with Error (total) of 1e-6 or more there (no exact roots) and the state sits at v_m = cs_m, as the Jouguet detonation does.
    Converged solutions are inside; use `jouguet=True` for analysis, e.g. of scans.
    """
    try:
        cs = sound_speed_behind_wall(system, solution)
    except (TypeError, ValueError):
        return "not_available"
    if not np.isfinite(cs):
        return "not_available"
    if solution.kind == "deflagration":
        return "deflagration_above_cs" if solution.v_w > cs + BOUNDARY_TOL else "physical"
    if solution.kind == "hybrid" and solution.v_w < cs - BOUNDARY_TOL:
        return "hybrid_below_cs"
    if solution.kind == "detonation" and solution.v_m < cs - BOUNDARY_TOL:
        return "detonation_below_cs"
    if solution.kind == "detonation" and solution.v_m > solution.v_w + BOUNDARY_TOL:
        return "detonation_inward"
    if not jouguet:
        return "physical"
    mu_n = solution.mu_n if solution.mu_n is not None and np.isfinite(solution.mu_n) else 0.0  # rows read with Solution.from_dict hold NaN
    v_J = _jouguet_velocity(system, solution.dV, solution.T_n, mu_n, solution.number_conservation)
    if not np.isfinite(v_J):
        return "jouguet_not_available"
    if solution.kind == "hybrid":
        return "hybrid_above_jouguet" if solution.v_w > v_J + BOUNDARY_TOL else "physical"
    return "detonation_below_jouguet" if solution.v_w < v_J - BOUNDARY_TOL else "physical"
