"""Ideal gas with quantum statistics: f = 1 / (exp((E - mu)/T) - sigma), sigma = +1 (Bose-Einstein), -1 (Fermi-Dirac)
or 0 (Maxwell-Juttner, the same EoS as `EoSMassive` / `EoSMassless`). Degeneracy g = 1. With `heat_bath` radiation with `gstar`
degrees of freedom is added (as `EoSMassive`: p_r = gstar pi^2/90 T^4, no number, no statistics), so the fluid species is
one of the species of a larger plasma; the heat bath is the same radiation for every sigma.

Every quantity is a momentum integral, done by Gauss-Legendre quadrature over x = k/T on panels placed around the
features of the integrand (the Fermi surface, the k = 0 pole of a nearly condensed Bose gas), so it holds for degenerate
fermions (mu > m), where the series in exp(k mu/T) K_2(k m/T) diverges. With a = (E - m)/T and eta = (mu - m)/T,
f = exp(s) f~ with s = eta (s = 0 for degenerate fermions), so the integrals are O(1) for any eta and exp(s) is applied last.

    p      = int k^2/(3E) f              n     = int f              rho  = int E f
    pT     = int k^2/(3E) (E - mu) h/T^2 pMuMu = int h/T            h    = f (1 + sigma f) = exp((E - mu)/T) f^2
    pTMu   = int (E - mu) h/T^2          pTT   = int (E - mu)^2 h/T^3
"""
import mpmath as mp
import numpy as np

from chemicalbubble.eos.base import EoS

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(32)
_TAIL = 60.0  # kinetic energy / T at which the integrals are cut, exp(-60) ~ 1e-26
_FERMI_WIDTH = 10.0  # panels of this many T on each side of the Fermi surface
BOSE_ROUNDING = 1e-9  # largest (mu - m)/T of a Bose gas that counts as mu = m


def _breakpoints(b, eta, sigma):
    """Panel ends in a = (E - m)/T."""
    a_F = max(eta, 0.0) if sigma == -1 else 0.0
    points = [0.0, a_F + 3.0, a_F + 15.0, a_F + _TAIL]
    if a_F > 0:
        points += [a_F, max(a_F - _FERMI_WIDTH, 0.0), a_F + _FERMI_WIDTH]
    if sigma == 1 and not (b == 0 and eta > -1e-10):  # f ~ 1/(a - eta) near a = 0: geometric panels resolve the pole at a = eta < 0
        # (massless: x^2 f and x^2 h stay finite, a feature of width -eta changes them by O(-eta), negligible below 1e-10)
        a = max(-eta, 1e-14)
        while a < 3.0:
            points.append(a)
            a *= 4
    if 0 < b < 1:  # E = sqrt(x^2 + b^2) has branch points at x = +-ib, close to the real axis
        x = b
        while x < 3.0:
            points.append(np.sqrt(x**2 + b**2) - b)
            x *= 4
    return np.unique(points)


def _moments(b, eta, sigma):
    """Integrals over x = k/T, divided by exp(s): returns s and
    (int x^2 f, int x^2 e f, int x^4/(3e) f, int x^4/(3e) d h, int x^2 h, int x^2 d h, int x^2 d^2 h) with e = E/T, d = (E - mu)/T."""
    a_points = _breakpoints(b, eta, sigma)
    x_points = np.sqrt(a_points * (a_points + 2 * b))
    lo, hi = x_points[:-1, None], x_points[1:, None]
    x = (0.5 * (hi - lo) * _NODES + 0.5 * (hi + lo)).ravel()
    dx = (0.5 * (hi - lo) * _WEIGHTS).ravel()
    e = np.sqrt(x**2 + b**2)
    a = x**2 / (e + b)
    d = a - eta
    with np.errstate(over="ignore", under="ignore"):
        if sigma == -1 and eta > 0:  # degenerate fermions: f <= 1, no scaling
            s = 0.0
            f = 1 / (np.exp(d) + 1)
            h = np.exp(d) * f**2
        else:  # f exp(-eta) = exp(-a) g and h exp(-eta) = exp(-a) g^2, g = 1/(1 - sigma exp(-d)) (expm1: d -> 0 for bosons)
            s = eta
            g = -1 / np.expm1(-d) if sigma == 1 else 1 / (1 - sigma * np.exp(-d))
            f = np.exp(-a) * g
            h = f * g
    x2 = x**2 * dx
    x4_3e = x**4 / (3 * e) * dx
    return s, (x2 @ f, x2 @ (e * f), x4_3e @ f, x4_3e @ (d * h), x2 @ h, x2 @ (d * h), x2 @ (d**2 * h))


class _EoSQuantum(EoS):
    boltzmann = False  # the solver's closed forms (w(T, mu) = exp(mu/T) w(T, 0), p = n T) do not hold

    def __init__(self, mass, sigma, mu=0.0, gstar=0.0, heat_bath=False):
        if sigma not in (-1, 0, 1):
            raise ValueError(f"sigma must be +1, -1 or 0, got {sigma!r}")
        self.mass = mass
        self.sigma = sigma
        self.mu = mu
        self.heat_bath = heat_bath
        self.gstar = gstar if heat_bath else 0
        self.name = {1: "Bose-Einstein", -1: "Fermi-Dirac", 0: "Maxwell-Juttner"}[sigma]
        self._cache_key = None

    def __repr__(self) -> str:
        if self.heat_bath:
            return f"Name: {self.name}, Mass: {self.mass}, g*: {self.gstar}, Mu: {self.mu}"
        return f"Name: {self.name}, Mass: {self.mass}, Mu: {self.mu}"

    def _radiation(self, T, mpmath, power, coefficient):
        """coefficient * gstar * pi^2 * T^power: 0 without the heat bath."""
        if not self.heat_bath:
            return 0.0
        pi = mp.pi if mpmath else np.pi
        return coefficient * self.gstar * pi**2 * T**power

    def _thermo(self, T, mu, mpmath):
        """(n, rho, p, pT, pMuMu, pTMu, pTT) at (T, mu); nan for bosons with mu > m (a condensate). Bosons with
        0 < (mu - m)/T <= BOSE_ROUNDING are taken at mu = m: the flow of a massless gas keeps mu/T = 0 only up to rounding."""
        if mu is None:
            mu = self.mu
        T, mu = float(T), float(mu)
        key = (T, mu)
        if key != self._cache_key:
            eta = (mu - self.mass) / T
            if self.sigma == 1 and 0 < eta <= BOSE_ROUNDING:
                eta = 0.0
            if self.sigma == 1 and eta > 0:
                s, moments = 0.0, (np.nan,) * 7
            else:
                s, moments = _moments(self.mass / T, eta, self.sigma)
            jn, jrho, jp, kd, h0, h1, h2 = moments
            c = 1 / (2 * np.pi**2)
            self._cache_key = key
            self._cache_s = s
            self._cache_val = (c * T**3 * jn, c * T**4 * jrho, c * T**4 * jp, c * T**3 * kd,
                               c * T**2 * h0, c * T**2 * h1, c * T**2 * h2)
        if not mpmath:
            with np.errstate(over="ignore", under="ignore"):
                scale = np.exp(self._cache_s)
            return tuple(v * scale for v in self._cache_val)
        scale = mp.exp(mp.mpf(self._cache_s))
        return tuple(mp.mpf(v) * scale for v in self._cache_val)

    def p(self, T, mu=None, mpmath=False):
        return self._thermo(T, mu, mpmath)[2] + self._radiation(T, mpmath, 4, 1 / 90)
    def pT(self, T, mu=None, mpmath=False):
        return self._thermo(T, mu, mpmath)[3] + self._radiation(T, mpmath, 3, 2 / 45)
    def pMu(self, T, mu=None, mpmath=False):
        return self._thermo(T, mu, mpmath)[0]
    def pTMu(self, T, mu=None, mpmath=False):
        return self._thermo(T, mu, mpmath)[5]
    def pTT(self, T, mu=None, mpmath=False):
        return self._thermo(T, mu, mpmath)[6] + self._radiation(T, mpmath, 2, 2 / 15)
    def pMuMu(self, T, mu=None, mpmath=False):
        return self._thermo(T, mu, mpmath)[4]
    def rho(self, T, mu=None, mpmath=False):
        return self._thermo(T, mu, mpmath)[1] + self._radiation(T, mpmath, 4, 1 / 30)
    def rhoT(self, T, mu=None, mpmath=False):
        mu = self.mu if mu is None else mu
        return T * self.pTT(T, mu, mpmath) + mu * self.pTMu(T, mu, mpmath)
    def rhoMu(self, T, mu=None, mpmath=False):
        mu = self.mu if mu is None else mu
        return T * self.pTMu(T, mu, mpmath) + mu * self.pMuMu(T, mu, mpmath)
    def w(self, T, mu=None, mpmath=False):
        return self.rho(T, mu, mpmath) + self.p(T, mu, mpmath)
    def wT(self, T, mu=None, mpmath=False):
        return self.rhoT(T, mu, mpmath) + self.pT(T, mu, mpmath)
    def wMu(self, T, mu=None, mpmath=False):
        return self.rhoMu(T, mu, mpmath) + self.pMu(T, mu, mpmath)
    def n(self, T, mu=None, mpmath=False):
        return self.pMu(T, mu, mpmath)
    def nT(self, T, mu=None, mpmath=False):
        return self.pTMu(T, mu, mpmath)
    def nMu(self, T, mu=None, mpmath=False):
        return self.pMuMu(T, mu, mpmath)

    def cs2(self, T, mu=None, mpmath=False, number_conservation=True):
        """dp/drho along s/n = const (number conservation), else along mu = 0."""
        if isinstance(T, np.ndarray) and T.size == 1:
            T = T.item()
        if isinstance(mu, np.ndarray) and mu.size == 1:
            mu = mu.item()
        if self.heat_bath:  # total p(T, mu): the formulas below, with the radiation in s, pTT, rho and p
            mu = self.mu if mu is None else mu
            n, s, rho, p = self.n(T, mu), self.pT(T, mu), self.rho(T, mu), self.p(T, mu)
            pTT, pTMu, pMuMu = self.pTT(T, mu), self.pTMu(T, mu), self.pMuMu(T, mu)
            if not ((number_conservation and isinstance(number_conservation, bool)) or number_conservation == "yes"):
                return float(self.pT(T, 0.0) / (T * self.pTT(T, 0.0)))
            return float((n**2 * pTT - 2 * s * n * pTMu + s**2 * pMuMu) / ((rho + p) * (pTT * pMuMu - pTMu**2)))
        if not ((number_conservation and isinstance(number_conservation, bool)) or number_conservation == "yes"):
            self._thermo(T, 0.0, False)
            n, rho, p, s, _, _, pTT = self._cache_val  # without the factor exp(s), which cancels and may underflow
            return float(s / (T * pTT))
        self._thermo(T, mu, False)
        n, rho, p, s, pMuMu, pTMu, pTT = self._cache_val
        return float((n**2 * pTT - 2 * s * n * pTMu + s**2 * pMuMu) / ((rho + p) * (pTT * pMuMu - pTMu**2)))


class EoSQuantumMassive(_EoSQuantum):
    """Massive species with statistics `sigma` (+1 bosons, -1 fermions, 0 Boltzmann). sigma = 0 is `EoSMassive(mass, 0)`."""
    def __init__(self, mass: float, sigma: int, mu: float = 0.0, gstar: float = 0.0, heat_bath: bool = False):
        super().__init__(mass, sigma, mu, gstar, heat_bath)


class EoSQuantumMassless(_EoSQuantum):
    """Massless species with statistics `sigma`; p = rho/3, so cs2 = 1/3 for any statistics. sigma = 0 is `EoSMassless(0)`.
    Bosons need mu <= 0."""
    def __init__(self, sigma: int, mu: float = 0.0, gstar: float = 0.0, heat_bath: bool = False):
        super().__init__(0.0, sigma, mu, gstar, heat_bath)

    def cs2(self, T, mu=None, mpmath=False, number_conservation=True):
        return 1 / 3
