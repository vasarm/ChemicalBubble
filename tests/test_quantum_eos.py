"""EoSQuantumMassive / EoSQuantumMassless: sigma = 0 against the Boltzmann classes, sigma = +-1 against direct quadrature,
derivatives against finite differences, and the massless and degenerate limits."""
import numpy as np
import pytest
import scipy as sc

from chemicalbubble import EoSMassive, EoSMassless
from chemicalbubble.eos.quantum import EoSQuantumMassive, EoSQuantumMassless

NAMES = "p pT pMu pTMu pTT pMuMu rho rhoT rhoMu w wT wMu n nT nMu".split()
TEMPERATURES = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0]
MUS = [-2.0, -0.5, 0.0, 0.5, 0.99, 1.5]


@pytest.mark.parametrize("T", TEMPERATURES)
@pytest.mark.parametrize("mu", MUS)
def test_sigma_zero_is_boltzmann(T, mu):
    for quantum, boltzmann in ((EoSQuantumMassive(1, 0), EoSMassive(1, 0)), (EoSQuantumMassless(0), EoSMassless(0))):
        for name in NAMES:
            assert getattr(quantum, name)(T, mu) == pytest.approx(getattr(boltzmann, name)(T, mu), rel=1e-10), name


@pytest.mark.parametrize("T", TEMPERATURES)
@pytest.mark.parametrize("nc", [True, False])
def test_sigma_zero_sound_speed(T, nc):
    # EoSMassive clamps to 1/3 and uses a series below T/m = 0.05; neither changes the value beyond 1e-8
    for mu in MUS:
        assert EoSQuantumMassive(1, 0).cs2(T, mu, number_conservation=nc) == pytest.approx(
            EoSMassive(1, 0).cs2(T, mu, number_conservation=nc), rel=1e-8)


def _direct(mass, sigma, T, mu):
    """n, rho, p by adaptive quadrature over k (g = 1)."""
    def f(k):
        return 1 / (np.exp((np.sqrt(k**2 + mass**2) - mu) / T) - sigma)
    k_F = np.sqrt(max(mu**2 - mass**2, 0))
    k_max = np.sqrt((max(mu, mass) + 70 * T)**2 - mass**2)
    points = [k_F] if 0 < k_F < k_max else None
    integral = lambda g: sc.integrate.quad(g, 0, k_max, points=points, epsabs=0, epsrel=1e-13, limit=500)[0] / (2 * np.pi**2)
    E = lambda k: np.sqrt(k**2 + mass**2)
    return (integral(lambda k: k**2 * f(k)), integral(lambda k: k**2 * E(k) * f(k)),
            integral(lambda k: k**4 / (3 * E(k)) * f(k)))


STATES = [(1, 0.05, 0.5), (1, 0.3, 0.5), (1, 1.0, -1.0), (1, 0.02, 1.4), (1, 3.0, 0.9), (0, 1.0, -0.3), (0, 0.5, 0.0)]


@pytest.mark.parametrize("sigma", [1, -1])
@pytest.mark.parametrize("mass, T, mu", STATES)
def test_against_direct_quadrature(sigma, mass, T, mu):
    if sigma == 1 and mu > mass:
        pytest.skip("bosons need mu <= m")
    eos = EoSQuantumMassive(mass, sigma) if mass else EoSQuantumMassless(sigma)
    n, rho, p = _direct(mass, sigma, T, mu)
    assert eos.n(T, mu) == pytest.approx(n, rel=1e-10)
    assert eos.rho(T, mu) == pytest.approx(rho, rel=1e-10)
    assert eos.p(T, mu) == pytest.approx(p, rel=1e-10)


@pytest.mark.parametrize("sigma", [1, 0, -1])
@pytest.mark.parametrize("mass, T, mu", STATES + [(1, 0.1, 0.999)])
def test_derivatives_against_finite_differences(sigma, mass, T, mu):
    if sigma == 1 and mu > mass - 1e-3:
        pytest.skip("bosons need mu <= m")
    eos = EoSQuantumMassive(mass, sigma) if mass else EoSQuantumMassless(sigma)
    hT, hmu = 1e-5 * T, 1e-5 * T

    def dT(name):
        return (getattr(eos, name)(T + hT, mu) - getattr(eos, name)(T - hT, mu)) / (2 * hT)

    def dmu(name):
        return (getattr(eos, name)(T, mu + hmu) - getattr(eos, name)(T, mu - hmu)) / (2 * hmu)

    for derivative, fd in [("pT", dT("p")), ("pMu", dmu("p")), ("pTT", dT("pT")), ("pTMu", dmu("pT")), ("pTMu", dT("pMu")),
                           ("pMuMu", dmu("pMu")), ("rhoT", dT("rho")), ("rhoMu", dmu("rho")), ("wT", dT("w")), ("wMu", dmu("w"))]:
        assert getattr(eos, derivative)(T, mu) == pytest.approx(fd, rel=1e-6), derivative
    # entropy identity s = (rho + p - mu n) / T
    assert eos.pT(T, mu) == pytest.approx((eos.rho(T, mu) + eos.p(T, mu) - mu * eos.n(T, mu)) / T, rel=1e-9)


@pytest.mark.parametrize("sigma", [1, 0, -1])
@pytest.mark.parametrize("T, mu", [(0.1, 0.5), (0.3, -0.5), (1.0, 0.9), (0.05, 1.3)])
def test_sound_speed_with_number_conservation(sigma, T, mu):
    """cs2 = dp/drho along s/n = const: step (T, mu) along the adiabat and difference p and rho."""
    if sigma == 1 and mu > 1:
        pytest.skip("bosons need mu <= m")
    eos = EoSQuantumMassive(1, sigma)
    s, n = eos.pT(T, mu), eos.n(T, mu)
    # d(s/n) = 0  ->  (n sT - s nT) dT + (n sMu - s nMu) dmu = 0, with sT = pTT, sMu = nT = pTMu, nMu = pMuMu
    tangent = np.array([-(n * eos.pTMu(T, mu) - s * eos.pMuMu(T, mu)), n * eos.pTT(T, mu) - s * eos.pTMu(T, mu)])
    step = 1e-5 * T * tangent / np.linalg.norm(tangent)
    up, down = (T + step[0], mu + step[1]), (T - step[0], mu - step[1])
    fd = (eos.p(*up) - eos.p(*down)) / (eos.rho(*up) - eos.rho(*down))
    assert eos.cs2(T, mu, number_conservation=True) == pytest.approx(fd, rel=1e-6)


def test_massless_limits():
    T = 0.7
    p_mb = EoSQuantumMassless(0).p(T, 0)
    assert EoSQuantumMassless(1).p(T, 0) / p_mb == pytest.approx(np.pi**4 / 90, rel=1e-12)
    assert EoSQuantumMassless(-1).p(T, 0) / p_mb == pytest.approx(7 / 8 * np.pi**4 / 90, rel=1e-12)
    for sigma in (1, -1):
        eos = EoSQuantumMassless(sigma)
        assert eos.rho(T, -0.2) == pytest.approx(3 * eos.p(T, -0.2), rel=1e-12)
        assert eos.cs2(T, -0.2) == 1 / 3


def test_degenerate_fermions():
    """T -> 0: p -> (2/5) n E_F with E_F = (6 pi^2 n)^(2/3) / (2m) (g = 1), up to O(E_F/m) and O((T/E_F)^2)."""
    eos = EoSQuantumMassive(1, -1)
    mu, T = 1.001, 1e-6
    n, p = eos.n(T, mu), eos.p(T, mu)
    E_F = (6 * np.pi**2 * n)**(2 / 3) / 2
    assert p == pytest.approx(2 / 5 * n * E_F, rel=5e-3)
    assert np.isfinite(eos.cs2(T, mu))


def test_bosons_above_mass_are_nan():
    assert np.isnan(EoSQuantumMassive(1, 1).p(0.1, 1.01))
    assert np.isnan(EoSQuantumMassless(1).n(0.1, 0.01))


def test_mpmath_beyond_double_range():
    """exp((mu - m)/T) below the double range: mpmath=True still gives the value."""
    eos = EoSQuantumMassive(1, -1)
    ratio = eos.n(1e-3, 0.0, mpmath=True) / eos.n(1e-3, 0.0 + 1e-3, mpmath=True)
    assert float(ratio) == pytest.approx(np.exp(-1), rel=1e-9)


@pytest.mark.parametrize("T", TEMPERATURES)
@pytest.mark.parametrize("mu", MUS)
def test_heat_bath_sigma_zero_is_boltzmann(T, mu):
    for quantum, boltzmann in ((EoSQuantumMassive(1, 0, gstar=100, heat_bath=True), EoSMassive(1, 100, heat_bath=True)),
                               (EoSQuantumMassless(0, gstar=100, heat_bath=True), EoSMassless(100, heat_bath=True))):
        for name in NAMES:
            assert getattr(quantum, name)(T, mu) == pytest.approx(getattr(boltzmann, name)(T, mu), rel=1e-10), name


@pytest.mark.parametrize("T", [0.1, 0.3, 1.0, 3.0, 10.0])
def test_heat_bath_sound_speed(T):
    quantum, boltzmann = EoSQuantumMassive(1, 0, gstar=100, heat_bath=True), EoSMassive(1, 100, heat_bath=True)
    for mu in (-1.0, 0.0, 0.5):  # with number conservation the same as EoSMassive
        assert quantum.cs2(T, mu, number_conservation=True) == pytest.approx(boltzmann.cs2(T, mu, number_conservation=True), rel=1e-8)
    # without: dp/drho at mu = 0 (EoSMassive's heat-bath formula there is 1/3 for every T)
    h = 1e-5 * T
    for sigma in (-1, 0, 1):
        eos = EoSQuantumMassive(1, sigma, gstar=100, heat_bath=True)
        slope = (eos.p(T + h, 0) - eos.p(T - h, 0)) / (eos.rho(T + h, 0) - eos.rho(T - h, 0))
        assert eos.cs2(T, 0.0, number_conservation=False) == pytest.approx(slope, rel=1e-6)


def test_heat_bath_adds_the_same_radiation_for_every_sigma():
    for sigma in (-1, 1):
        bath, plain = EoSQuantumMassive(1, sigma, gstar=100, heat_bath=True), EoSQuantumMassive(1, sigma)
        for T in (0.2, 1.0):
            assert bath.rho(T, -0.5) - plain.rho(T, -0.5) == pytest.approx(100 * np.pi**2 / 30 * T**4, rel=1e-10)
            assert bath.n(T, -0.5) == plain.n(T, -0.5)
