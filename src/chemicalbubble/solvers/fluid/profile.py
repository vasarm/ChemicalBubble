import numpy as np
import scipy as sc

from chemicalbubble.solvers.fluid import ode
from chemicalbubble.solvers.fluid.ode import boosted_velocity

CS2_P = 1 / 3  # sound speed squared ahead of the wall


def _rarefaction_end(xi, v):
    """Number of points of the rarefaction behind the wall to keep: up to the first point where the solution leaves the wave, i.e.
    where xi stops decreasing (it turns around near the sound-speed point (c_s, 0)) or v is no longer positive; all points if
    neither happens. With loose ODE tolerances the solution always overshot, so both conditions were met somewhere; with tight
    ones it approaches v -> 0 smoothly and may meet neither."""
    candidates = [len(xi)]
    turning = np.flatnonzero(np.diff(xi) > 0)
    if turning.size:
        candidates.append(turning[0] + 1)
    nonpositive = np.flatnonzero(v <= 0)
    if nonpositive.size:
        candidates.append(nonpositive[0])
    return max(int(min(candidates)), 1)


def _shock_wave_profile(eos_p, v_w, v_p, T_p, number_conservation, mu_p, tau, accuracy):
    """Fluid profile ahead of the wall, from the wall up to (just before) the shock front."""
    v_pb = boosted_velocity(v_w, v_p)
    assert boosted_velocity(v_w, v_pb) * v_w - CS2_P <= 0  # For the solution to exist
    tau = np.linspace(tau[0], tau[1], accuracy)
    if number_conservation:
        rhs, y0 = ode.rhs_with_number_conservation, [v_w, v_pb, T_p, mu_p]
    else:
        rhs, y0 = ode.rhs_without_number_conservation, [v_w, v_pb, T_p]

    def integrate(t_eval):
        return sc.integrate.solve_ivp(
            rhs, t_span=[t_eval[0], t_eval[-1]], y0=y0, args=(eos_p,), t_eval=t_eval,
            atol=1e-12, rtol=1e-12, dense_output=True, method="DOP853")

    # 1) Solve the fluid equations, 2) find the shock front: vt(xi, v) * xi == cs2
    sol = integrate(tau)
    index = np.argmax(CS2_P <= (boosted_velocity(sol.y[0], sol.y[1]) * sol.y[0]))
    if (index == 0) and (boosted_velocity(sol.y[0][0], sol.y[1][0]) * sol.y[0][0] > CS2_P):
        raise ValueError("Solution does not exist.")

    def root_find_wavefront(_tau):
        _xi, _v = sol.sol(_tau)[:2]
        return boosted_velocity(_xi, _v) * _xi - CS2_P

    tau_sh = sc.optimize.root(root_find_wavefront, x0=tau[index - 1], tol=1e-15).x[0]
    tau = np.concatenate([np.linspace(tau[0], tau_sh, accuracy), [tau_sh - 1e-12]])
    sol = integrate(tau)
    return sol.y


def profile(system, solution, normalize=False, tau=(100, -100), accuracy=10_000):
    """Fluid profile (xi, v, T, mu) through the whole bubble for a `Solution`.

    The profile runs from xi = 0 (bubble centre) to xi = 1 and contains, where present,
    the rarefaction wave behind the wall, the wall, and the shock wave ahead of it.
    `mu` is an empty array without number conservation. With `normalize`, T and mu are
    divided by T_n.
    """
    eos_m, eos_p = system.eos_m, system.eos_p
    s = solution
    nc = s.number_conservation
    v_m_bubble = boosted_velocity(s.v_w, s.v_m)
    v_p_bubble = boosted_velocity(s.v_w, s.v_p)

    # Broken-vacuum profile
    if s.kind in ["hybrid", "detonation"]:
        if nc:
            xi_t, v_t, T_t, mu_t = ode.profile_with_number_conservation(
                eos_m, s.v_w, v_m_bubble, s.T_m, s.mu_m, tau, accuracy)
            start_idx = len(xi_t)
            mu_t = np.append(mu_t[:start_idx], mu_t[start_idx - 1])
        else:
            xi_t, v_t, T_t = ode.profile_without_number_conservation(
                eos_m, s.v_w, v_m_bubble, s.T_m, tau, accuracy)
            start_idx = _rarefaction_end(xi_t, v_t)

        # It oscillates around the (cs, 0) point so eliminate the oscillation: take the next
        # point from the last dxi/dtau < 0 point. Broken-vacuum results are reversed.
        xi_t = np.append(xi_t[:start_idx], [0])
        v_t = np.append(v_t[:start_idx], [0])
        # In a rarefaction wave the velocity gradient can only be negative, cut the rest off
        T_t = np.append(T_t[:start_idx], T_t[start_idx - 1])
        if len(v_t[:-1]) > 3:
            not_working = np.where(np.gradient(v_t[:-1]) > 0)
            if len(not_working[0]) > 0:
                loc_end = not_working[0][0]
                xi_t = np.append(xi_t[:loc_end], [0])
                v_t = np.append(v_t[:loc_end], [0])
                T_t = np.append(T_t[:loc_end], T_t[loc_end - 1])
                if nc:
                    mu_t = np.append(mu_t[:loc_end], mu_t[loc_end - 1])
    else:
        xi_t = [s.v_w, 0]
        v_t = [v_m_bubble, v_m_bubble]
        T_t = [s.T_m, s.T_m]
        if nc:
            mu_t = [s.mu_m, s.mu_m]

    # Symmetric-vacuum profile
    if s.kind in ["deflagration", "hybrid"]:
        if nc:
            xi_f, v_f, T_f, mu_f = _shock_wave_profile(
                eos_p, s.v_w, s.v_p, s.T_p, True, s.mu_p, tau, accuracy)
        else:
            xi_f, v_f, T_f = _shock_wave_profile(
                eos_p, s.v_w, s.v_p, s.T_p, False, None, tau, accuracy)
        xi_f = np.append(xi_f, [xi_f[-1], 1])
        v_f = np.append(v_f, [0, 0])
        T_f = np.append(T_f, [s.T_n, s.T_n])
        if nc:
            mu_f = np.append(mu_f, [s.mu_n, s.mu_n])
    else:
        xi_f = [s.v_w, 1]
        v_f = [0, 0]
        T_f = [s.T_p, s.T_p]
        if nc:
            mu_f = [s.mu_n, s.mu_n]

    xi = np.concat([xi_t[::-1], xi_f])
    v = np.concat([v_t[::-1], v_f])
    T = np.concat([T_t[::-1], T_f])
    mu = np.concat([mu_t[::-1], mu_f]) if nc else np.array([])
    if normalize:
        return xi, v, T / s.T_n, (mu / s.T_n if nc else mu)
    return xi, v, T, mu
