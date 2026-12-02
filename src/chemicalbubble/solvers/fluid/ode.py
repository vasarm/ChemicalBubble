import numpy as np
import scipy as sc


class ShockWaveNotFound(ValueError):
    """The fluid equations never reach the shock front, so this state has no shock wave."""


WEAK_SHOCK_TOLERANCE = 1e-6  # |v_tilde * xi - cs2| at the end of the integration that still counts as a shock


def boosted_velocity(xi, v):
    return (xi - v) / (1 - xi * v)


def rhs_with_number_conservation(tau, xivTMu, eos):
    """Hydrodynamic fluid equations solved for v, T, mu using auxiliary parameter tau.

    Returns:
        [float, float, float, float]: derivatives dxi/dtau, dv/dtau, dT/dtau, dmu/dtau
    """
    xi, v, T, mu = xivTMu

    vt = boosted_velocity(xi, v)

    pT = eos.pT(T=T, mu=mu)
    pMu = eos.pMu(T=T, mu=mu)
    pTMu = eos.pTMu(T=T, mu=mu)
    pTT = eos.pTT(T=T, mu=mu)
    pMuMu = eos.pMuMu(T=T, mu=mu)
    cs2 = float(eos.cs2(T=T, mu=mu, number_conservation=True))

    numerator_T = pMu * pTMu - pT * pMuMu
    numerator_Mu = pT * pTMu - pMu * pTT
    denominator = pTMu**2 - pTT * pMuMu

    dxidtau = xi * (1 - xi * v) * (vt**2 - cs2)
    dvdtau = 2 * v * cs2 * (1 - v**2)
    dTdtau = numerator_T / denominator * 2 * v * vt
    dMudtau = numerator_Mu / denominator * 2 * v * vt
    return [dxidtau, dvdtau, dTdtau, dMudtau]


def rhs_without_number_conservation(tau, xivT, eos):
    """Hydrodynamic fluid equations solved for v, T using auxiliary parameter tau.

    Returns:
        [float, float, float]: derivatives dxi/dtau, dv/dtau, dT/dtau
    """
    xi, v, T = xivT

    vt = boosted_velocity(xi, v)

    w = eos.w(T=T)
    pT = eos.pT(T=T)
    cs2 = eos.cs2(T=T, number_conservation=False)

    dxidtau = xi * (1 - xi * v) * (vt**2 - cs2)
    dvdtau = 2 * v * cs2 * (1 - v**2)
    dTdtau = 2 * w * v * vt * cs2 / pT
    return [dxidtau, dvdtau, dTdtau]


def integrate_to_shock(rhs, eos_p, y0, method, cs2=1 / 3):
    """Integrate the fluid equations outward from the wall until the shock front.

    The shock is where the boosted velocity times xi equals cs2; it is found as a
    terminal event, so the integration stops there. Returns [xi, v, T, ...] at the shock.
    """
    def reached_shock(tau, y, eos):
        return boosted_velocity(y[0], y[1]) * y[0] - cs2
    reached_shock.terminal = True
    reached_shock.direction = 1

    sol = sc.integrate.solve_ivp(
        rhs,
        t_span=[100.0, -100.0],
        y0=y0,
        args=(eos_p,),
        events=reached_shock,
        atol=1e-12,
        rtol=1e-12,
        method=method,
    )
    if sol.t_events[0].size:
        return sol.y_events[0][0]
    # A weak shock (v -> 0) only reaches xi = cs asymptotically, so the condition is never crossed;
    # v1.0 took the last grid point as the shock front, which is what this does.
    y_end = sol.y[:, -1]
    if abs(reached_shock(sol.t[-1], y_end, eos_p)) < WEAK_SHOCK_TOLERANCE:
        return y_end
    raise ShockWaveNotFound("Solution does not exist.")


def profile_with_number_conservation(eos, vw, v0, T0, mu0, tau=(100, -100), accuracy=10_000):
    """Fluid equations on a fixed tau grid (DOP853, rtol = atol = 1e-12 as in integrate_to_shock). Returns xi, v, T, mu."""
    nd_tau = np.linspace(tau[0], tau[1], accuracy)
    solution = sc.integrate.solve_ivp(
        rhs_with_number_conservation,
        t_span=[tau[0], tau[-1]],
        y0=[vw, v0, T0, mu0],
        args=(eos,),
        t_eval=nd_tau,
        atol=1e-12,
        rtol=1e-12,
        method="DOP853",
    )
    return solution.y[0], solution.y[1], solution.y[2], solution.y[3]


def profile_without_number_conservation(eos, vw, v0, T0, tau=(100, -100), accuracy=10_000):
    """Fluid equations on a fixed tau grid (DOP853, rtol = atol = 1e-12 as in integrate_to_shock). Returns xi, v, T.
    With the default tolerances (RK45, rtol = 1e-3) kappa of the bag model was off by up to 0.6% behind the wall."""
    nd_tau = np.linspace(tau[0], tau[1], accuracy)
    solution = sc.integrate.solve_ivp(
        rhs_without_number_conservation,
        t_span=[tau[0], tau[-1]],
        y0=[vw, v0, T0],
        args=(eos,),
        t_eval=nd_tau,
        atol=1e-12,
        rtol=1e-12,
        method="DOP853",
    )
    return solution.y[0], solution.y[1], solution.y[2]
