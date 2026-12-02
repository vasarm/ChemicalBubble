import numpy as np
import scipy as sc

from chemicalbubble.solvers.fluid.ode import ShockWaveNotFound
from chemicalbubble.solvers.profiles.base import ProfileSolver


class Deflagration(ProfileSolver):
    """Deflagration: shock wave ahead of the wall, fluid at rest behind it (v_m = v_w).

    The single unknown is v_p, the fluid velocity just ahead of the wall.
    """
    kind = "deflagration"

    def __init__(self, system, dV, v_w, T_n, mu_n, number_conservation, bounds):
        super().__init__(system, number_conservation, bounds)
        r = self.result
        r["alpha"] = dV / self.eos_p.rho(T_n, mu_n)
        r["mu_n"], r["dV"], r["T_n"] = mu_n, dV, T_n
        r["v_m"] = r["v_w"] = v_w

    def _analytic_T_m(self, v_p, T_p, mu_p):
        """T_m from matching equation 1 and 2, valid with `system.closed_form` (Boltzmann statistics, no heat bath)."""
        r = self.result
        v_m, T_n, mu_n, alpha = r["v_m"], r["T_n"], r["mu_n"], r["alpha"]
        gamma_m = 1 / np.sqrt(1 - v_m**2)
        gamma_p = 1 / np.sqrt(1 - v_p**2)
        return T_p * v_m * gamma_m * (
            4 * gamma_p * (v_p - v_m)
            + (1 - 3 * alpha * (T_n / T_p)**4 * np.exp(mu_n / T_n - mu_p / T_p)) / (v_p * gamma_p)
        ), gamma_m, gamma_p

    def objective(self, v_p):
        # velocities are given in the wall frame -> v_m = v_w
        # Given v_p: calculate T_m (w_m) and T_p (w_p)
        r = self.result
        v_m = v_w = r["v_m"]
        v_p = v_p[0]
        assert 0 <= v_p <= r["v_w"]
        T_p, mu_p = self.shock(self.wall_frame_to_bubble_frame(v_w, v_p))

        if self.number_conservation:
            if self.eos.closed_form:
                T_m, gamma_m, gamma_p = self._analytic_T_m(v_p, T_p, mu_p)
                if T_m < 0:
                    return 1e+6
                mu_m = np.log(self.eos_p.w(T_p, mu_p) * v_p * gamma_p**2
                              / (v_m * gamma_m**2 * self.eos_m.w(T_m, 0))) * T_m
            else:
                solver = self._minimize_false_vacuum([T_p, r["mu_n"]], v_m, v_p, T_p, mu_p)
                T_m, mu_m = solver.x
            r["mu_m"], r["mu_p"] = mu_m, mu_p
        else:
            solver = self._minimize_false_vacuum([T_p], v_m, v_p, T_p)
            T_m = float(np.ravel(solver.x)[0])

        r["v_p"], r["T_m"], r["T_p"] = v_p, T_m, T_p
        return self.matching_error()

    def _minimize_false_vacuum(self, x0, v_m, v_p, T_p, mu_p=None):
        """Solve matching equation 1 (and 3) for the state behind the wall."""
        if self.number_conservation:
            objective = self.false_vacuum_objective_with_number_conservation
            args, bounds = (v_m, v_p, T_p, mu_p), [self.bounds["T-"], self.bounds["mu-"]]
        else:
            objective = self.false_vacuum_objective_without_number_conservation
            args, bounds = (v_m, v_p, T_p), [self.bounds["T-"]]
        return sc.optimize.minimize(objective, x0, args=args, method="L-BFGS-B",
                                    tol=1e-12, bounds=bounds)

    def constraint(self, v_p):
        """> 0 when the shock wave is physical (and, with number conservation, T_m > 0)."""
        r = self.result
        if not self.number_conservation:
            return self.shock_wave_constraint(v_p, r["v_w"])
        v_w = r["v_w"]
        v_p = v_p[0]
        if v_p == 0:
            return v_p
        assert 0 <= v_p <= v_w
        if v_p * v_w > 1 / 3:
            return -1
        T_p, mu_p = self.shock(self.wall_frame_to_bubble_frame(v_w, v_p))
        cs2 = self.eos_p.cs2(T_p, mu_p, number_conservation=True)
        if not self.eos.closed_form:
            return cs2 - v_p**2
        T_m, _, _ = self._analytic_T_m(v_p, T_p, mu_p)
        return min(cs2 - v_p**2, T_m)

    def initial_v_p_guess(self, v_p, iteration=10):
        """Largest v_p in {v_w/2, v_w/4, ...} for which the analytic T_m is positive (without `system.closed_form`: for
        which there is a shock wave).

        After `iteration` halvings without a valid v_p, the last (smallest) one is returned as a
        starting point and the optimizer decides whether a solution exists.
        """
        r = self.result
        if iteration <= 0:
            return v_p
        if v_p * r["v_w"] > 1 / 3:
            return self.initial_v_p_guess(v_p / 2, iteration - 1)
        assert 0 <= v_p <= r["v_w"]
        try:
            T_p, mu_p = self.shock(self.wall_frame_to_bubble_frame(r["v_m"], v_p))
        except ShockWaveNotFound:
            return self.initial_v_p_guess(v_p / 2, iteration - 1)
        if not self.eos.closed_form:
            return v_p
        if not self.number_conservation:
            mu_p = r["mu_n"]
        T_m, _, _ = self._analytic_T_m(v_p, T_p, mu_p)
        if T_m > 0:
            return v_p
        return self.initial_v_p_guess(v_p / 2, iteration - 1)

    def solve(self, use_constraints):
        v_w = self.result["v_w"]
        upper_bound = min(1 / (3 * v_w) - 1e-10, v_w)
        check_upper_bound = upper_bound * v_w - 1 / 3
        if check_upper_bound >= 0:
            upper_bound -= check_upper_bound
        constraints = [{"type": "ineq", "fun": self.constraint}]
        self.minimize(self.objective, [self.initial_v_p_guess(v_w / 2)],
                      [(1e-10, upper_bound)], constraints, use_constraints)
        return self.finish()
