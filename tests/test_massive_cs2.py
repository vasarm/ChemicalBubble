"""EoSMassive.cs2 against numerical derivatives of the equation of state.

Without number conservation the sound speed is dp/drho at fixed mu; with it, dp/drho at fixed entropy per particle s/n.
Checked with and without a radiation heat bath (g_* = 0 with the bath must agree with no bath).
"""
import numpy as np
import pytest

from chemicalbubble import EoSMassive

H = 1e-5


def numerical_cs2(eos, T, mu, number_conservation):
    if not number_conservation:
        return (eos.p(T + H, mu) - eos.p(T - H, mu)) / (eos.rho(T + H, mu) - eos.rho(T - H, mu))

    def s_over_n(T, mu):
        return (eos.w(T, mu) - mu * eos.n(T, mu)) / (T * eos.n(T, mu))

    dmu = -(s_over_n(T + H, mu) - s_over_n(T - H, mu)) / (s_over_n(T, mu + H) - s_over_n(T, mu - H)) * H   # keeps s/n fixed
    return (eos.p(T + H, mu + dmu) - eos.p(T - H, mu - dmu)) / (eos.rho(T + H, mu + dmu) - eos.rho(T - H, mu - dmu))


CASES = [(g, bath) for g in (0, 1, 100) for bath in (False, True) if bath or g == 0]


@pytest.mark.parametrize("gstar, heat_bath", CASES)
@pytest.mark.parametrize("number_conservation", [False, True])
@pytest.mark.parametrize("T, mu", [(0.3, 0.0), (0.65, 0.0), (1.0, 0.0), (0.6, -0.3)])
def test_cs2_matches_numerical_derivative(gstar, heat_bath, number_conservation, T, mu):
    eos = EoSMassive(1, gstar, heat_bath=heat_bath)
    if not number_conservation:
        mu = 0.0   # without number conservation the fluid sits at mu = 0
    expected = numerical_cs2(eos, T, mu, number_conservation)
    assert eos.cs2(T, mu, number_conservation=number_conservation) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("number_conservation", [False, True])
def test_empty_bath_equals_no_bath(number_conservation):
    with_bath, without = EoSMassive(1, 0, heat_bath=True), EoSMassive(1, 0, heat_bath=False)
    for T in np.linspace(0.2, 2.0, 7):
        assert with_bath.cs2(T, 0.0, number_conservation=number_conservation) == pytest.approx(
            without.cs2(T, 0.0, number_conservation=number_conservation), rel=1e-10)
