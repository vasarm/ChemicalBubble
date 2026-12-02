import numpy as np
import scipy as sc

from chemicalbubble.solvers.profiles.base import MAX_FLOAT, ProfileSolver


class Hybrid(ProfileSolver):
    """Hybrid: rarefaction wave behind the wall and shock wave ahead of it (v_m = cs_m).

    The single unknown is v_p, the fluid velocity just ahead of the wall; the state
    behind the wall follows from matching equation 1 (and 3) with v_m = cs_m.
    """
    kind = "hybrid"

    def __init__(self, system, dV, v_w, T_n, mu_n, number_conservation, bounds):
        super().__init__(system, number_conservation, bounds)
        r = self.result
        r["dV"], r["T_n"], r["v_w"] = dV, T_n, v_w
        r["alpha"] = dV / self.eos_p.rho(T_n, mu_n)
        if number_conservation:
            r["mu_n"] = mu_n

    # --- objectives for T_m (and mu_m) given v_p -----------------------------------------
    def _false_vacuum_objective_general(self, T_mMu_m, v_p, T_p, mu_p):
        if T_mMu_m[0] == 0:
            return np.inf
        v_m = np.sqrt(self.eos_m.cs2(T_mMu_m[0], T_mMu_m[1], number_conservation=True))
        return 0.5 * (
            self.eos.matching_equation1(v_m, v_p, T_mMu_m[0], T_p, T_mMu_m[1], mu_p)**2
            + self.eos.matching_equation3(v_m, v_p, T_mMu_m[0], T_p, T_mMu_m[1], mu_p)**2
        )

    def _false_vacuum_objective_analytic(self, T_m, v_p, T_p, mu_p):
        """Residual of the analytic T_m from the matching equations (valid with `system.closed_form`)."""
        if T_m[0] == 0:
            return np.inf
        T_m = T_m[0]
        r = self.result
        T_n, mu_n, alpha = r["T_n"], r["mu_n"], r["alpha"]
        v_m = np.sqrt(self.eos_m.cs2(T_m, number_conservation=True))
        gamma_m = 1 / np.sqrt(1 - v_m**2)
        gamma_p = 1 / np.sqrt(1 - v_p**2)
        return 0.5 * (T_p * v_m * gamma_m * (
            4 * gamma_p * (v_p - v_m)
            + (1 - 3 * alpha * (T_n / T_p)**4 * np.exp(mu_n / T_n - mu_p / T_p)) / (v_p * gamma_p)
        ) / T_m - 1)**2

    def _false_vacuum_objective_without_number_conservation(self, T_m, v_p, T_p):
        if T_m == 0:
            return np.inf
        T_m = T_m[0]
        v_m = np.sqrt(self.eos_m.cs2(T_m, number_conservation=False))
        value = 0.5 * self.eos.matching_equation1(v_m, v_p, T_m, T_p)**2
        return min(value, MAX_FLOAT)

    def objective(self, v_p):
        r = self.result
        v_p = v_p[0]
        v_w = r["v_w"]
        assert 0 <= v_p <= v_w, f"v_p must be: 0 < v_p={v_p} < {v_w}"

        if self.number_conservation:
            if v_p * v_w > 1 / 3:
                return 1e+12
            T_p, mu_p = self.shock(self.wall_frame_to_bubble_frame(v_w, v_p))
            T_m_prediction = r["T_n"]
            if self.eos.closed_form:
                solver = sc.optimize.minimize(
                    self._false_vacuum_objective_analytic,
                    [T_m_prediction],
                    args=(v_p, T_p, mu_p),
                    method="SLSQP",
                    tol=1e-12,
                    bounds=[self.bounds["T-"]],
                )
                T_m = solver.x[0]
                v_m = np.sqrt(self.eos_m.cs2(T_m, number_conservation=True))
                gamma_m = 1 / np.sqrt(1 - v_m**2)
                gamma_p = 1 / np.sqrt(1 - v_p**2)
                mu_m = np.log(self.eos_p.w(T_p, mu_p) * v_p * gamma_p**2
                              / (v_m * gamma_m**2 * self.eos_m.w(T_m, 0))) * T_m
            else:
                solver = sc.optimize.minimize(
                    self._false_vacuum_objective_general,
                    [T_m_prediction, r["mu_n"]],
                    args=(v_p, T_p, mu_p),
                    method="SLSQP",
                    tol=1e-12,
                    bounds=[self.bounds["T-"], self.bounds["mu-"]],
                    constraints=[{"type": "ineq", "fun": lambda x: v_w - np.sqrt(
                        self.eos_m.cs2(x[0], x[1], number_conservation=True))}],
                )
                T_m, mu_m = solver.x
            v_m = np.sqrt(self.eos_m.cs2(T_m, mu_m, number_conservation=True))
            r["mu_m"], r["mu_p"] = mu_m, mu_p
        else:
            T_p, _ = self.shock(self.wall_frame_to_bubble_frame(v_w, v_p))
            solver = sc.optimize.minimize(
                self._false_vacuum_objective_without_number_conservation,
                r["T_n"],
                args=(v_p, T_p),
                method="SLSQP",
                tol=1e-12,
                bounds=[self.bounds["T-"]],
                constraints=[{"type": "ineq", "fun": lambda x: v_w - np.sqrt(
                    self.eos_m.cs2(x, number_conservation=False))}],
            )
            T_m = float(np.ravel(solver.x)[0])
            v_m = np.sqrt(self.eos_m.cs2(T_m, number_conservation=False))

        r["v_p"], r["v_m"], r["T_m"], r["T_p"] = v_p, v_m, T_m, T_p
        return self.matching_error()

    def solve(self, use_constraints):
        v_w = self.result["v_w"]
        constraints = [
            {"type": "ineq", "fun": lambda x: 1 / 3 - x * v_w},  # shock wave condition
            {"type": "ineq", "fun": lambda x: v_w - x},
            {"type": "ineq", "fun": lambda x: self.shock_wave_constraint(x, v_w)},
        ]
        upper_bound = min(1 / (3 * v_w) - 1e-10, v_w)
        self.minimize(self.objective, [1 / (6 * v_w)], [(1e-10, upper_bound)],
                      constraints, use_constraints)
        return self.finish()
