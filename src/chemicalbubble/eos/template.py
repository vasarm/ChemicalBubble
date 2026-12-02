"""Template equation of state: a constant speed of sound (Leitao & Megevand 2015; Giese, Konstandin, van de Vis 2020, the "nu-mu model").

    p(T, mu) = a T^nu exp(mu/T) - eps,    c_s^2 = 1/(nu - 1)

f = p + eps is homogeneous of degree nu in (T, mu), so T s + mu n = nu f and e = T s + mu n - p = (nu - 1) f + eps,
w = nu f, and c_s^2 = dp/de = 1/(nu - 1) along every path: with and without number conservation, at every T and mu.
nu = 4 is the bag model (a = g/pi^2 for one Boltzmann species, as EoSMassless). eps is a constant vacuum term on top of the dV
of the matching equations.

`EoSTemplate.matched(eos, T, number_conservation=False)` builds the template that agrees with `eos` at temperature T and mu = 0 in
p, e and c_s^2: then the pseudotrace thetabar = e - p/c_s^2 and so alpha_thetabar are the same, and a solve with the template
isolates what a constant c_s and the same alpha_thetabar give.
"""
import mpmath as mp
import numpy as np

from chemicalbubble.eos.base import EoS


class EoSTemplate(EoS):
    boltzmann = False   # no closed forms of the profile solvers: they assume the Boltzmann EoS classes
    heat_bath = False

    def __init__(self, cs2: float, a: float = 1 / np.pi**2, eps: float = 0.0, mu: float = 0.0):
        if not 0 < cs2 <= 1:
            raise ValueError(f"cs2 must be in (0, 1], got {cs2}")
        self._cs2 = float(cs2)
        self.nu = 1 + 1 / self._cs2
        self.a = float(a)
        self.eps = float(eps)
        self.mu = mu
        self.name = "Template"

    @classmethod
    def matched(cls, eos, T, number_conservation=False):
        """The template with the p, e and c_s^2 of `eos` at (T, mu = 0)."""
        cs2 = float(eos.cs2(T, 0.0, number_conservation=number_conservation))
        nu = 1 + 1 / cs2
        f = float(eos.w(T, 0.0)) / nu    # w = nu f
        return cls(cs2, a=f / T**nu, eps=f - float(eos.p(T, 0.0)))

    def __repr__(self) -> str:
        return f"Name: {self.name}, cs2: {self._cs2:.6g}, nu: {self.nu:.6g}, a: {self.a:.6g}, eps: {self.eps:.6g}"

    def _mu(self, mu):
        return self.mu if mu is None else mu

    def _f(self, T, mu, mpmath):
        exp = mp.exp if mpmath else np.exp
        return self.a * T**self.nu * exp(mu / T)

    # pressure and its derivatives
    def p(self, T, mu=None, mpmath=False):
        return self._f(T, self._mu(mu), mpmath) - self.eps

    def pT(self, T, mu=None, mpmath=False):
        mu = self._mu(mu)
        return self._f(T, mu, mpmath) * (self.nu * T - mu) / T**2

    def pMu(self, T, mu=None, mpmath=False):
        mu = self._mu(mu)
        return self._f(T, mu, mpmath) / T

    def pTMu(self, T, mu=None, mpmath=False):
        mu = self._mu(mu)
        return self._f(T, mu, mpmath) * ((self.nu - 1) * T - mu) / T**3

    def pTT(self, T, mu=None, mpmath=False):
        mu = self._mu(mu)
        return self._f(T, mu, mpmath) * ((self.nu * T - mu) ** 2 - self.nu * T**2 + 2 * T * mu) / T**4

    def pMuMu(self, T, mu=None, mpmath=False):
        mu = self._mu(mu)
        return self._f(T, mu, mpmath) / T**2

    # e = (nu - 1) f + eps, w = nu f, n = p_mu
    def rho(self, T, mu=None, mpmath=False):
        return (self.nu - 1) * self._f(T, self._mu(mu), mpmath) + self.eps

    def rhoT(self, T, mu=None, mpmath=False):
        return (self.nu - 1) * self.pT(T, mu, mpmath)

    def rhoMu(self, T, mu=None, mpmath=False):
        return (self.nu - 1) * self.pMu(T, mu, mpmath)

    def w(self, T, mu=None, mpmath=False):
        return self.nu * self._f(T, self._mu(mu), mpmath)

    def wT(self, T, mu=None, mpmath=False):
        return self.nu * self.pT(T, mu, mpmath)

    def wMu(self, T, mu=None, mpmath=False):
        return self.nu * self.pMu(T, mu, mpmath)

    def n(self, T, mu=None, mpmath=False):
        return self.pMu(T, mu, mpmath)

    def nT(self, T, mu=None, mpmath=False):
        return self.pTMu(T, mu, mpmath)

    def nMu(self, T, mu=None, mpmath=False):
        return self.pMuMu(T, mu, mpmath)

    def cs2(self, T, mu=None, mpmath=False, number_conservation=True):
        return self._cs2
