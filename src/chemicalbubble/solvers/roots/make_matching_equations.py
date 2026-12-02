"""`make_matching_equations` builds the function F(v_free, T_m) that evaluates the matching equations of a bubble wall.
F has two unknowns and returns two residuals:

  nnc: F = (ME1, ME2), unknowns (v_free, T_m)
  nc:  F = (ME2, ME3), unknowns (v_free, T_m); mu_m is eliminated through ME1, which fixes it: in closed form with
       `system.closed_form` (w_m(T, mu) = exp(mu/T) w_m(T, 0)), else by a 1D root solve (the quantum EoS; not the heat bath)
v_free is the one velocity the kind of wall does not fix: v_m for a detonation (v_p = v_w is given), v_p for a
deflagration or hybrid (v_m = v_w for a deflagration, v_m = cs_m for a hybrid).
"""
import math

import numpy as np
import scipy as sc

from chemicalbubble.solvers.profiles.base import ProfileSolver


class BoseCondensation(ValueError):
    """Matching equation 1 needs mu_m >= m for a Bose gas behind the wall: a condensate, which the EoS does not describe."""


def mu_from_matching_equation1(me1, eos_m, T_m):
    """mu_m with me1(mu_m) = 0; me1 (matching equation 1) grows with mu_m through w_m. Solved in eta = (mu_m - m)/T_m.
    Bosons need mu_m < m, else BoseCondensation."""
    mass, sigma = getattr(eos_m, "mass", 0.0), getattr(eos_m, "sigma", 0)
    g = lambda eta: me1(mass + eta * T_m)
    if sigma == 1:
        hi = -1e-12
        if not g(hi) > 0:
            raise BoseCondensation(f"matching equation 1 needs mu_m >= m at T_m = {T_m}")
    else:
        hi = 1.0
        while not g(hi) > 0:
            hi = 2 * hi + 1
            if hi > 1e6:
                raise ValueError("no mu_m solves matching equation 1")
    lo = min(hi, 0.0) - 1.0
    while not g(lo) < 0:
        lo = 2 * lo - 1
        if lo < -1e4:
            raise ValueError("no mu_m solves matching equation 1")
    return mass + sc.optimize.brentq(g, lo, hi, xtol=1e-14, rtol=4 * np.finfo(float).eps) * T_m


def make_matching_equations(system, kind, dV, v_w, T_n, mu_n=0.0, number_conservation=False):
    """F(v_free, T_m) for the bubble wall `kind`, see the module docstring for the unknowns and residuals.

    F.physical(v_free, T_m) is the solver's own feasibility check, F.profile_solver the profile solver whose `result` F fills in."""
    from chemicalbubble.solvers.bubble_solver import _PROFILE_SOLVERS  # here: bubble_solver imports refine, which imports this

    profile_solver = _PROFILE_SOLVERS[kind](system, dV, v_w, T_n, mu_n, number_conservation, None)
    eos, eos_m, eos_p, r = profile_solver.eos, profile_solver.eos_m, profile_solver.eos_p, profile_solver.result
    if number_conservation and eos_m.heat_bath:
        raise NotImplementedError("eliminating mu_m through ME1 is not implemented with a heat bath")

    def F(v_free, T_m):
        if not (T_m > 0 and 0 < v_free < 1):
            raise ValueError("outside the physical range")
        if kind == "detonation":
            v_m, v_p, T_p, mu_p = v_free, v_w, T_n, mu_n
        else:
            v_p = v_free
            if not 0 < v_p <= v_w:
                raise ValueError("v_p outside (0, v_w]")
            T_p, mu_p = profile_solver.shock(ProfileSolver.wall_frame_to_bubble_frame(v_w, v_p))
            v_m = v_w if kind == "deflagration" else math.sqrt(eos_m.cs2(T_m, number_conservation=number_conservation))
        r.update(v_m=v_m, v_p=v_p, T_m=T_m, T_p=T_p, mu_p=mu_p)
        if number_conservation and eos.closed_form:
            gamma_m, gamma_p = 1 / math.sqrt(1 - v_m**2), 1 / math.sqrt(1 - v_p**2)
            ratio = eos_p.w(T_p, mu_p) * v_p * gamma_p**2 / (v_m * gamma_m**2 * eos_m.w(T_m, 0))
            r["mu_m"] = math.log(ratio) * T_m  # ME1 = 0
            return eos.matching_equation2(**r), eos.matching_equation3(**r)
        if number_conservation:
            def me1(mu_m):  # leaves mu_m (and a hybrid's v_m = cs_m(T_m, mu_m)) in r
                r["mu_m"] = mu_m
                if kind == "hybrid":
                    r["v_m"] = math.sqrt(eos_m.cs2(T_m, mu_m, number_conservation=True))
                return eos.matching_equation1(**r)
            me1(mu_from_matching_equation1(me1, eos_m, T_m))
            return eos.matching_equation2(**r), eos.matching_equation3(**r)
        return eos.matching_equation1(**r), eos.matching_equation2(**r)

    def physical(v_free, T_m):
        """The solver's own constraints at a root: supersonic behind a detonation wall, a shock wave ahead otherwise."""
        try:
            F(v_free, T_m)
            if kind == "detonation":
                return v_free**2 - eos_m.cs2(T_m, r["mu_m"], number_conservation=number_conservation) > 0
            return profile_solver.shock_wave_constraint(np.array([v_free]), v_w) > 0
        except Exception:
            return False

    F.physical = physical
    F.profile_solver = profile_solver
    return F
