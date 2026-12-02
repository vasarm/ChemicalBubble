"""EoSTemplate: derivatives against finite differences, constant speed of sound from the derivatives, the bag limit nu = 4,
and the matching to another EoS at T_n."""
import numpy as np
import pytest

from chemicalbubble import EoSMassless
from chemicalbubble.eos.quantum import EoSQuantumMassive
from chemicalbubble.eos.template import EoSTemplate

POINTS = [(0.3, 0.0), (1.0, 0.0), (1.0, -0.7), (2.5, 0.4)]
TEMPLATES = [EoSTemplate(1 / 3), EoSTemplate(0.27, a=0.3, eps=0.05), EoSTemplate(0.2, a=2.0, eps=-0.1)]


def _d(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


@pytest.mark.parametrize("eos", TEMPLATES)
@pytest.mark.parametrize("T, mu", POINTS)
def test_derivatives(eos, T, mu):
    h = 1e-5
    for name, (fun, var) in {"pT": ("p", "T"), "pMu": ("p", "mu"), "pTMu": ("pT", "mu"), "pTT": ("pT", "T"),
                             "pMuMu": ("pMu", "mu"), "rhoT": ("rho", "T"), "rhoMu": ("rho", "mu"), "wT": ("w", "T"),
                             "wMu": ("w", "mu"), "nT": ("n", "T"), "nMu": ("n", "mu")}.items():
        g = getattr(eos, fun)
        fd = _d(lambda x: g(x, mu), T, h) if var == "T" else _d(lambda x: g(T, x), mu, h)
        assert getattr(eos, name)(T, mu) == pytest.approx(fd, rel=1e-7, abs=1e-12), name
    # thermodynamic identities: e = T s + mu n - p, w = T s + mu n
    assert eos.rho(T, mu) == pytest.approx(T * eos.pT(T, mu) + mu * eos.pMu(T, mu) - eos.p(T, mu), rel=1e-12)
    assert eos.w(T, mu) == pytest.approx(eos.rho(T, mu) + eos.p(T, mu), rel=1e-12)


@pytest.mark.parametrize("eos", TEMPLATES)
@pytest.mark.parametrize("T, mu", POINTS)
def test_constant_sound_speed(eos, T, mu):
    # without number conservation (mu fixed): p_T / e_T; with it (s/n fixed): the Jacobian form of dp/de at constant s/n
    assert eos.pT(T, mu) / eos.rhoT(T, mu) == pytest.approx(eos.cs2(T, mu), rel=1e-12)
    s, n = eos.pT(T, mu), eos.pMu(T, mu)
    sT, sM, nT, nM = eos.pTT(T, mu), eos.pTMu(T, mu), eos.nT(T, mu), eos.nMu(T, mu)
    dT, dM = n * sM - s * nM, -(n * sT - s * nT)   # direction of constant s/n in (T, mu)
    dp = eos.pT(T, mu) * dT + eos.pMu(T, mu) * dM
    de = eos.rhoT(T, mu) * dT + eos.rhoMu(T, mu) * dM
    assert dp / de == pytest.approx(eos.cs2(T, mu, number_conservation=True), rel=1e-10)


@pytest.mark.parametrize("T, mu", POINTS)
def test_bag_limit(T, mu):
    bag, massless = EoSTemplate(1 / 3), EoSMassless(0)
    for name in "p pT pMu pTMu pTT pMuMu rho rhoT rhoMu w wT wMu n nT nMu".split():
        assert getattr(bag, name)(T, mu) == pytest.approx(getattr(massless, name)(T, mu), rel=1e-12), name


@pytest.mark.parametrize("sigma", [1, 0, -1])
@pytest.mark.parametrize("m_over_T", [0.5, 2.0])
def test_matched(sigma, m_over_T):
    eos, T = EoSQuantumMassive(1.0, sigma), 1 / m_over_T
    t = EoSTemplate.matched(eos, T)
    assert t.p(T, 0.0) == pytest.approx(eos.p(T, 0.0), rel=1e-12)
    assert t.rho(T, 0.0) == pytest.approx(eos.rho(T, 0.0), rel=1e-12)
    assert t.cs2(T) == pytest.approx(eos.cs2(T, 0.0, number_conservation=False), rel=1e-12)
