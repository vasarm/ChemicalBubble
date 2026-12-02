import numpy as np
import scipy as sc

from chemicalbubble.solvers.fluid import shock_wave
from chemicalbubble.solvers.fluid.ode import ShockWaveNotFound
from chemicalbubble.solvers.solution import Solution

T_MIN = 1e-6  # lower bound on temperatures: the EoS diverges (mass / T) at T = 0
DEFAULT_BOUNDS = {
    "T-": [T_MIN, np.inf],
    "mu-": [None, None],
    "T+": [T_MIN, np.inf],
    "mu+": [None, None],
}
MAX_FLOAT = np.finfo(np.float64).max
PENALTY = 1e12  # objective value of a trial point that has no shock wave


def _infeasible_if_no_shock(function, value):
    """A trial point without a shock wave is not a solution: return `value` for it instead of failing."""
    def guarded(*args):
        try:
            return function(*args)
        except ShockWaveNotFound:
            return value
    return guarded


class ProfileSolver:
    """State of one bubble-wall solve: inputs, the current iterate and the result.

    A new profile solver is created for every solve, so it carries no state between solves.
    The objectives write the current iterate into `self.result`, which is also the
    argument of the matching equations.
    """
    kind = None

    def __init__(self, system, number_conservation, bounds):
        self.eos = system
        self.eos_m = system.eos_m
        self.eos_p = system.eos_p
        self.number_conservation = number_conservation
        self.bounds = {**DEFAULT_BOUNDS, **(bounds or {})}
        self.result = {
            "v_m": None, "T_m": None, "mu_m": None,
            "v_p": None, "T_p": None, "mu_p": None,
            "dV": None, "T_n": None, "mu_n": None,
            "xi_s": None, "v_s": None, "T_s": None, "mu_s": None,
            "v_w": None, "alpha": None, "Error (total)": None,
            "Error (ME1)": None, "Error (ME2)": None,
            "Error (ME3)": None,
            "type": self.kind,
            "conservation": "yes" if number_conservation else "no",
        }

    # --- helpers shared by the wall types ------------------------------------------
    @staticmethod
    def wall_frame_to_bubble_frame(v_w, v_p):
        return (v_w - v_p) / (1 - v_w * v_p)

    def shock(self, v_p_bubble_frame):
        """Fluid state just ahead of the wall, for the fluid velocity `v_p_bubble_frame` there.

        Also records the shock front in the result. Returns (T_p, mu_p); mu_p is None
        without number conservation.
        """
        r = self.result
        if self.number_conservation:
            sw = shock_wave.with_number_conservation(
                self.eos_p, r["v_w"], v_p_bubble_frame, r["T_n"], r["mu_n"])
        else:
            sw = shock_wave.without_number_conservation(
                self.eos_p, r["v_w"], v_p_bubble_frame, r["T_n"])
        for name, column in (("xi_sh", "xi_s"), ("v_sh", "v_s"), ("T_sh", "T_s")):   # result is keyed by table column
            if getattr(sw, name) is not None:
                r[column] = getattr(sw, name)
        return sw.T_p, sw.mu_p

    def matching_error(self):
        """0.5 * sum of the squared matching equations (ME3 only with number conservation)."""
        value = (self.eos.matching_equation1(**self.result)**2
                 + self.eos.matching_equation2(**self.result)**2)
        if self.number_conservation:
            value = value + self.eos.matching_equation3(**self.result)**2
        return 0.5 * value

    def shock_wave_constraint(self, v_p, v_w):
        """> 0 when the shock wave has a negative dxi/dv (the solution is physical)."""
        v_p = v_p[0]
        if self.number_conservation:
            if v_p == 0:
                return v_p
            assert 0 <= v_p <= v_w
            if v_p * v_w > 1 / 3:
                return -1
            T_p, mu_p = self.shock(self.wall_frame_to_bubble_frame(v_w, v_p))
            return self.eos_p.cs2(T_p, mu_p, number_conservation=True) - v_p**2
        assert 0 <= v_p <= v_w
        T_p, _ = self.shock(self.wall_frame_to_bubble_frame(v_w, v_p))
        return self.eos_p.cs2(T_p, number_conservation=False) - v_p**2

    # --- objectives for the broken-vacuum state -----------------------------------
    def false_vacuum_objective_with_number_conservation(self, T_mMu_m, v_m, v_p, T_p, mu_p):
        if T_mMu_m[0] == 0:
            return np.inf
        value = 0.5 * (
            self.eos.matching_equation1(v_m, v_p, T_mMu_m[0], T_p, T_mMu_m[1], mu_p)**2
            + self.eos.matching_equation3(v_m, v_p, T_mMu_m[0], T_p, T_mMu_m[1], mu_p)**2
        )
        return min(value, MAX_FLOAT)

    def false_vacuum_objective_without_number_conservation(self, T_m, v_m, v_p, T_p):
        if T_m == 0:
            return np.inf
        value = 0.5 * self.eos.matching_equation1(v_m, v_p, T_m[0], T_p)**2
        return min(value, MAX_FLOAT)

    # --- solving ---------------------------------------------------------------------
    def minimize(self, objective, x0, bounds, constraints, use_constraints):
        constraints = [{**c, "fun": _infeasible_if_no_shock(c["fun"], -1.0)} for c in constraints]
        return sc.optimize.minimize(
            _infeasible_if_no_shock(objective, PENALTY),
            x0,
            method="SLSQP" if use_constraints else "L-BFGS-B",
            bounds=bounds,
            constraints=constraints if use_constraints else [],
            tol=1e-12,
        )

    def finish(self) -> Solution:
        """Matching-equation errors of the current iterate, returned as a Solution."""
        r = self.result
        me1 = self.eos.matching_equation1(**r)
        me2 = self.eos.matching_equation2(**r)
        value = 0.5 * (me1**2 + me2**2)
        if self.number_conservation:
            r["Error (ME3)"] = self.eos.matching_equation3(**r)
            value = 0.5 * (me1**2 + me2**2 + r["Error (ME3)"]**2)
        r["Error (total)"], r["Error (ME1)"], r["Error (ME2)"] = value, me1, me2
        return Solution.from_dict(r)
