"""Accuracy of the fluid profile behind the wall (the rarefaction of hybrids and detonations).

For a conformal plasma, p = w/4 (EoSTemplate(1/3)), the flow v(xi) and the enthalpy w(xi) do not depend on whether the particle
number is conserved: the number current only splits w into T and mu. So the two profiles must agree. With solve_ivp's default
tolerances (rtol = 1e-3, before 2026-12-01) they differed by ~0.5% in the rarefaction.
"""
import numpy as np
import pytest

from chemicalbubble import BubbleSolver, EoSSystem
from chemicalbubble.eos.quantum import EoSQuantumMassless
from chemicalbubble.eos.template import EoSTemplate


@pytest.mark.parametrize("kind, alpha, v_w", [("detonation", 0.5, 0.9), ("detonation", 0.05, 0.8), ("hybrid", 0.5, 0.8)])
def test_bag_profile_independent_of_number_conservation(kind, alpha, v_w):
    outside, T_n = EoSQuantumMassless(0), 1.0
    solver = BubbleSolver(EoSSystem(EoSTemplate.matched(outside, T_n), outside))
    profiles = []
    for nc in (False, True):
        sol = solver.solve(kind, alpha * outside.rho(T_n, 0.0), v_w, T_n, number_conservation=nc)
        assert sol.error < 1e-8
        xi, v, T, mu = solver.profile(sol)
        mu = mu if nc and len(mu) else np.zeros_like(T)
        behind = xi <= v_w + 1e-12
        order = np.argsort(xi[behind])
        x = xi[behind][order]
        w = np.array([solver.system.eos_m.w(t, m) for t, m in zip(T[behind][order], mu[behind][order])])
        profiles.append((x, v[behind][order], w))
    grid = np.linspace(0.6, v_w - 1e-3, 50)
    (x0, v0, w0), (x1, v1, w1) = profiles
    assert np.interp(grid, x1, v1) == pytest.approx(np.interp(grid, x0, v0), rel=1e-5, abs=1e-8)
    assert np.interp(grid, x1, w1) == pytest.approx(np.interp(grid, x0, w0), rel=1e-5)


def test_rarefaction_end_without_overshoot():
    """With tight tolerances the rarefaction approaches (c_s, 0) monotonically: xi never turns around and v never goes negative.
    The whole wave must be kept (the old rule cut at index 0, so the profile was empty or wrong)."""
    from chemicalbubble.solvers.fluid.profile import _rarefaction_end
    xi = np.linspace(0.55, 0.30, 100)
    v = np.linspace(0.29, 1e-9, 100)
    assert _rarefaction_end(xi, v) == 100
    v_over = v.copy(); v_over[60:] = -1e-6
    assert _rarefaction_end(xi, v_over) == 60
    xi_turn = xi.copy(); xi_turn[70:] = xi[70] + np.linspace(0, 0.01, 30)
    assert _rarefaction_end(xi_turn, v) == 71
