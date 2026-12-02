from chemicalbubble.solvers.profiles.base import ProfileSolver


class Detonation(ProfileSolver):
    """Detonation: undisturbed fluid ahead of the wall, rarefaction wave behind it.

    Needs v_p = v_w (bubble frame: the fluid ahead is at rest) and T_p = T_n.
    The unknowns are v_m, T_m (and mu_m with number conservation).
    """
    kind = "detonation"

    def __init__(self, system, dV, v_w, T_n, mu_n, number_conservation, bounds):
        super().__init__(system, number_conservation, bounds)
        r = self.result
        r["dV"], r["T_n"], r["v_w"] = dV, T_n, v_w
        r["v_p"], r["T_p"] = v_w, T_n
        r["alpha"] = dV / self.eos_p.rho(T_n, mu_n)
        if number_conservation:
            r["mu_n"] = r["mu_p"] = mu_n

    def objective(self, x):
        r = self.result
        if self.number_conservation:
            r["v_m"], r["T_m"], r["mu_m"] = x
        else:
            if x[1] == 0:
                return float("inf")
            r["v_m"], r["T_m"] = x
        return self.matching_error()

    def constraint(self, x):
        """> 0 when the velocity behind the wall is supersonic relative to the fluid."""
        if self.number_conservation:
            vt_m, T_m, mu_m = x
            return vt_m**2 - self.eos_m.cs2(T_m, mu_m, number_conservation=True)
        vt_m, T_m = x
        return vt_m**2 - self.eos_m.cs2(T_m, number_conservation=False)

    def solve(self, use_constraints):
        r = self.result
        v_w, T_n = r["v_w"], r["T_n"]
        if self.number_conservation:
            x0 = [v_w / 1.3, T_n, r["mu_n"]]
            bounds = [(0, v_w), self.bounds["T-"], self.bounds["mu-"]]
        else:
            x0 = [v_w / 1.3, T_n]
            bounds = [(0, v_w), self.bounds["T-"]]
        constraints = [{"type": "ineq", "fun": self.constraint}]
        self.minimize(self.objective, x0, bounds, constraints, use_constraints)
        return self.finish()
