from dataclasses import dataclass

import mpmath as mp
import numpy as np
import scipy as sc

from chemicalbubble.solvers.fluid import ode
from chemicalbubble.solvers.fluid.ode import boosted_velocity

CS2 = 1 / 3  # sound speed squared ahead of the wall (massless fluid)
BOSE_ROUNDING = 1e-9  # relative excess of n/w^(3/4) over its mu = 0 value that a massless Bose gas still takes as mu = 0


@dataclass(frozen=True)
class ShockWave:
    """Fluid state just ahead of the wall (`T_p`, `mu_p`) and, if there is a shock, at its front."""
    T_p: float
    mu_p: float = None
    xi_sh: float = None
    v_sh: float = None
    T_sh: float = None


def _massless_state(eos_p, w, n, c_start):
    """(T, mu) of a massless gas with enthalpy w and number density n, for the quantum EoS (Newton from mu_n steps to
    mu > 0, where bosons are not defined). w = T^4 W(mu/T) and n = T^3 N(mu/T), so c = mu/T solves the increasing
    N(c)/W(c)^(3/4) = n/w^(3/4), bracketed (bosons: c <= 0); then T = (w/W(c))^(1/4)."""
    target = n / w**0.75
    ratio = lambda c: eos_p.n(1.0, c) / eos_p.w(1.0, c)**0.75 - target
    if getattr(eos_p, "sigma", 0) == 1:
        hi = 0.0
        if ratio(hi) < 0:
            # a weak shock produces almost no entropy (third order in its strength), so mu/T stays 0 up to rounding
            if -ratio(hi) <= BOSE_ROUNDING * target:
                return float((w / eos_p.w(1.0, 0.0))**0.25), 0.0
            raise ode.ShockWaveNotFound("the state ahead of the wall needs mu > 0 for a massless Bose gas")
    else:
        hi = c_start + 1
        while ratio(hi) < 0:
            hi = 2 * hi + 1
    lo = min(hi, c_start) - 1
    while ratio(lo) > 0:
        lo = 2 * lo - 1
    c = sc.optimize.brentq(ratio, lo, hi, xtol=1e-15)
    T = (w / eos_p.w(1.0, c))**0.25
    return float(T), float(c * T)


def with_number_conservation(eos_p, v_w, v_pb, T_n, mu_n) -> ShockWave:
    """Shock wave ahead of the wall, with number conservation.

    In the symmetric vacuum the fluid is massless, so the sound speed is temperature
    independent (cs^2 = 1/3). The matching equations give v_- v_+ = cs^2 across the shock front,
    which fixes where the front is; w_sh / w_n = (xi_sh^2 - cs2^2) / (cs2 (1 - xi_sh^2)) then
    gives w_p (and the number density gives n_p).

    Args: v_w, v_pb (fluid velocity just ahead of the wall, bubble frame), T_n, mu_n
    """
    if np.isclose(v_pb, 0, rtol=0, atol=1e-5):  # velocity is zero, there is no shock wave
        return ShockWave(T_n, mu_n)

    assert boosted_velocity(v_w, v_pb) * v_w - CS2 <= 0  # For the solution to exist

    xi_sh, v_sh, T_sh, mu_sh = ode.integrate_to_shock(
        ode.rhs_with_number_conservation, eos_p, [v_w, v_pb, T_n, mu_n], method="DOP853",
    )

    w_sh_w_n = (xi_sh**2 - CS2**2) / (CS2 * (1 - xi_sh**2))
    w_p_w_sh = eos_p.w(T=T_n, mu=mu_n) / eos_p.w(T=T_sh, mu=mu_sh)

    n_sh_n_n = xi_sh * np.sqrt(xi_sh**2 - CS2**2) / (CS2 * np.sqrt(1 - xi_sh**2))
    n_p_n_sh = eos_p.n(T=T_n, mu=mu_n) / eos_p.n(T=T_sh, mu=mu_sh)

    w_p = w_p_w_sh * w_sh_w_n * eos_p.w(T=T_n, mu=mu_n)
    n_p = n_p_n_sh * n_sh_n_n * eos_p.n(T=T_n, mu=mu_n)

    if not getattr(eos_p, "boltzmann", True):
        T_p, mu_p = _massless_state(eos_p, w_p, n_p, mu_n / T_n)
        return ShockWave(T_p, mu_p, xi_sh=xi_sh, v_sh=boosted_velocity(xi_sh, v_sh))
    T_p, mu_p = mp.findroot(
        f=[
            lambda _T, _mu: eos_p.w(T=float(_T), mu=float(_mu)) - w_p,
            lambda _T, _mu: eos_p.n(T=float(_T), mu=float(_mu)) - n_p,
        ],
        x0=(T_n, mu_n),
        J=lambda _T, _mu: [
            [eos_p.wT(float(_T), float(_mu)), eos_p.wMu(float(_T), float(_mu))],
            [eos_p.nT(float(_T), float(_mu)), eos_p.nMu(float(_T), float(_mu))],
        ],
        tol=1e-12,
    )
    return ShockWave(float(T_p), float(mu_p), xi_sh=xi_sh, v_sh=boosted_velocity(xi_sh, v_sh))


def without_number_conservation(eos_p, v_w, v_pb, T_n) -> ShockWave:
    """Shock wave ahead of the wall, without number conservation (see `with_number_conservation`)."""
    if np.isclose(v_pb, 0, rtol=0, atol=1e-5) or v_pb == 0:
        return ShockWave(T_n)

    assert boosted_velocity(v_w, v_pb) * v_w - CS2 <= 0  # For the solution to exist

    xi_sh, v_sh, T_sh = ode.integrate_to_shock(
        ode.rhs_without_number_conservation, eos_p, [v_w, v_pb, T_n], method="RK45",
    )

    # w_p / w_n = (w_p / w_sh) (w_sh / w_n), with w_sh / w_n fixed by the shock front
    w_sh_w_n = (xi_sh**2 - CS2**2) / (CS2 * (1 - xi_sh**2))
    w_p_w_sh = eos_p.w(T=T_n) / eos_p.w(T=T_sh)
    w_p = w_p_w_sh * w_sh_w_n * eos_p.w(T=T_n)

    T_p = mp.findroot(
        f=lambda _T: eos_p.w(T=float(_T)) - w_p,
        x0=(T_n,),
        J=lambda _T: eos_p.wT(float(_T)),
        tol=1e-12,
    )
    return ShockWave(float(T_p), xi_sh=xi_sh, v_sh=boosted_velocity(xi_sh, v_sh), T_sh=T_sh)
