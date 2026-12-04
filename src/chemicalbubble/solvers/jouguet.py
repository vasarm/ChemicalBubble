"""The Jouguet velocity v_J: the slowest detonation, with v_m = cs_m just behind the wall."""
import itertools

import numpy as np
import scipy as sc

ROOT_TOL = 1e-10  # max |residual| of an accepted root
T_M_RATIOS = (0.5, 0.8, 1.0, 1.5, 2.0, 3.0)  # starting T_m / T_n; at low T_n the root has T_m/T_n of about 2, so ratios above 1 are needed


def jouguet_velocity(system, dV, T_n, mu_n=0.0, number_conservation=True) -> float:
    """Wall velocity of the Jouguet detonation: the slowest detonation, with v_m = cs_m just behind the wall.

    A detonation has the undisturbed fluid ahead (v_p = v_w, T_p = T_n, mu_p = mu_n). At v_J the fluid behind the wall moves at the
    sound speed of the broken vacuum, v_m = cs_m(T_m, mu_m), and the matching equations hold: three equations for (v_w, T_m, mu_m) with
    number conservation, matching equations 1 and 2 for (v_w, T_m) without it. Detonations need v_w >= v_J (and v_J > cs_p, the sound
    speed ahead of the wall).

    Returns the root with the smallest v_w above cs_p, or nan if the solve finds none. Solved with `scipy.optimize.root` from a grid of
    starting points (the equations can have several roots).
    """
    eos = system
    cs_p = float(np.sqrt(system.eos_p.cs2(T_n, mu_n, number_conservation=number_conservation)))

    def residuals(z):
        if number_conservation:
            v_w, T_m, mu_m = z
            mu_p = mu_n
            v_m = np.sqrt(system.eos_m.cs2(T_m, mu_m, number_conservation=True))
        else:
            v_w, T_m = z
            mu_m = mu_p = None
            v_m = np.sqrt(system.eos_m.cs2(T_m, number_conservation=False))
        args = (v_m, v_w, T_m, T_n, mu_m, mu_p)
        out = [eos.matching_equation1(*args), eos.matching_equation2(dV, *args)]
        if number_conservation:
            out.append(eos.matching_equation3(*args))
        return out

    roots = []
    mus = (-0.5, 0.0, 0.5) if number_conservation else (None,)
    for v_w, ratio, mu_m in itertools.product((0.6, 0.75, 0.9), T_M_RATIOS, mus):
        z0 = [v_w, ratio * T_n] + ([mu_m] if number_conservation else [])
        try:
            with np.errstate(invalid="ignore"):   # trial points with cs2 < 0 or v >= 1 give nan, which the solver steps away from
                sol = sc.optimize.root(residuals, z0, method="hybr", tol=1e-14)
                ok = sol.success and np.max(np.abs(residuals(sol.x))) < ROOT_TOL and sol.x[1] > 0 and cs_p < sol.x[0] < 1
            if ok:
                roots.append(float(sol.x[0]))
        except Exception:
            continue
    return min(roots) if roots else float("nan")
