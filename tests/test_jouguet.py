"""jouguet_velocity: the slowest detonation, v_m = cs_m just behind the wall."""
import numpy as np
import pytest

from chemicalbubble import BubbleSolver
from chemicalbubble.eos import EoSMassive, EoSMassless, EoSSystem
from chemicalbubble.solvers.jouguet import jouguet_velocity


@pytest.fixture(scope="module")
def system():
    return EoSSystem(EoSMassive(1, 0, heat_bath=False), EoSMassless(0, heat_bath=False))


@pytest.mark.parametrize("number_conservation", [True, False])
def test_jouguet_detonation_is_sonic_behind_the_wall(system, number_conservation):
    T_n = 1.0
    dV = 0.5 * system.eos_p.rho(T_n, 0.0)
    v_J = jouguet_velocity(system, dV, T_n, 0.0, number_conservation)
    assert 1 / np.sqrt(3) < v_J < 1
    solver = BubbleSolver(system)
    at = solver.solve("detonation", dV, v_J, T_n, 0.0, number_conservation=number_conservation)
    above = solver.solve("detonation", dV, v_J + 0.02, T_n, 0.0, number_conservation=number_conservation)
    assert at.error < 1e-7
    assert above.v_m > at.v_m - 1e-3 and above.v_m > np.sqrt(system.eos_m.cs2(above.T_m, above.mu_m, number_conservation=number_conservation))

