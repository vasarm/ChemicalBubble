import mpmath as mp
import numpy as np

from chemicalbubble.eos.base import EoS


class EoSMassless(EoS):
    boltzmann = True  # Maxwell-Juttner statistics, see EoSMassive
    def __init__(self, gstar:float, heat_bath:bool=False, mu:float=0, cs2: float = 1/3):
        self.gstar = gstar
        self.mu = mu
        self.heat_bath = heat_bath
        self._cs2 = cs2
        self.name = "Boltzmann"

    def __repr__(self) -> str:
        if self.heat_bath:
            return f"Name: {self.name}, g*: {self.gstar}, Mu: {self.mu}, cs2: {self._cs2}"
        else:
            return f"Name: {self.name}, Mu: {self.mu}, cs2: {self._cs2}"

    ###############################################################################
    # ------------------------------  Dark matter  ------------------------------ #
    ###############################################################################
    
    def _p_b(self, T, mu, mpmath=False):
        pi = mp.pi if mpmath else np.pi
        expMuT = mp.exp(mu/T) if mpmath else np.exp(mu/T)
        return T**4 / pi**2 * expMuT
    def _pT_b(self, T, mu, mpmath=False):
        pi = mp.pi if mpmath else np.pi
        expMuT = mp.exp(mu/T) if mpmath else np.exp(mu/T)
        return T**2 * (4 * T - mu) / pi**2 * expMuT
    def _pMu_b(self, T, mu, mpmath=False):
        pi = mp.pi if mpmath else np.pi
        expMuT = mp.exp(mu/T) if mpmath else np.exp(mu/T)
        return T**3 / pi**2 * expMuT
    def _pTMu_b(self, T, mu, mpmath=False):
        pi = mp.pi if mpmath else np.pi
        expMuT = mp.exp(mu/T) if mpmath else np.exp(mu/T)
        return T * (3 * T - mu) / pi**2 * expMuT
    def _pTT_b(self, T, mu, mpmath=False):
        pi = mp.pi if mpmath else np.pi
        expMuT = mp.exp(mu/T) if mpmath else np.exp(mu/T)
        return (12 * T**2 - 6 * T * mu + mu**2) / pi**2 * expMuT
    def _pMuMu_b(self, T, mu, mpmath=False):
        pi = mp.pi if mpmath else np.pi
        expMuT = mp.exp(mu/T) if mpmath else np.exp(mu/T)
        return T**2 / pi**2 * expMuT
    def _rho_b(self, T, mu, mpmath=False):
        return 3 * self._p_b(T, mu, mpmath)
    def _rhoT_b(self, T, mu, mpmath=False):
        return 3 * self._pT_b(T, mu, mpmath)
    def _rhoMu_b(self, T, mu, mpmath=False):
        return 3 * self._pMu_b(T, mu, mpmath)
    def _n_b(self, T, mu, mpmath=False):
        return self._pMu_b(T, mu, mpmath)
    def _nT_b(self, T, mu, mpmath=False):
        return self._pTMu_b(T, mu, mpmath)
    def _nMu_b(self, T, mu, mpmath=False):
        return self._pMuMu_b(T, mu, mpmath)
    def _w_b(self, T, mu, mpmath=False):
        return self._p_b(T, mu, mpmath) + self._rho_b(T, mu, mpmath)
    def _wT_b(self, T, mu, mpmath=False):
        return self._pT_b(T, mu, mpmath) + self._rhoT_b(T, mu, mpmath)
    def _wMu_b(self, T, mu, mpmath=False):
        return self._pMu_b(T, mu, mpmath) + self._rhoMu_b(T, mu, mpmath)
    
    #############################################################################
    # ------------------------------  Radiation  ------------------------------ #
    #############################################################################
    def _p_r(self, T, mpmath=False):
        pi = mp.pi if mpmath else np.pi
        return self.gstar * pi**2 / 90 * T**4
    def _pT_r(self, T=0, mpmath=False):
        pi = mp.pi if mpmath else np.pi
        return 2 * self.gstar * pi**2 / 45 * T**3
    def _pTT_r(self, T, mpmath=False):
        pi = mp.pi if mpmath else np.pi
        return 2 * self.gstar * pi**2 / 15 * T**2
    def _rho_r(self, T, mpmath=False):
        pi = mp.pi if mpmath else np.pi
        return self.gstar * pi**2 / 30 * T**4
    def _rhoT_r(self, T, mpmath=False):
        pi = mp.pi if mpmath else np.pi
        return 2 * self.gstar * pi**2 / 15 * T**3
    def _w_r(self, T, mpmath=False):
        return self._p_r(T, mpmath) + self._rho_r(T, mpmath)
    def _wT_r(self, T, mpmath=False):
        return self._pT_r(T, mpmath) + self._rhoT_r(T, mpmath)
    
    #########################################################################
    # ------------------------------  Fluid  ------------------------------ #
    #########################################################################
    def p(self, T, mu=None, mpmath=False):
        if mu is None:
            mu = self.mu
        return self._p_b(T, mu, mpmath) + self._p_r(T, mpmath)
    def pT(self, T, mu=None, mpmath=False):
        if mu is None:
            mu = self.mu
        return self._pT_b(T, mu, mpmath) + self._pT_r(T, mpmath)
    def pMu(self, T, mu=None, mpmath=False):
        if mu is None:
            mu = self.mu
        return self._pMu_b(T, mu, mpmath)
    def pTMu(self, T, mu=None, mpmath=False):
        if mu is None:
            mu = self.mu
        return self._pTMu_b(T, mu, mpmath)
    def pTT(self, T, mu=None, mpmath=False):
        if mu is None:
            mu = self.mu
        return self._pTT_b(T, mu, mpmath) + self._pTT_r(T, mpmath)
    def pMuMu(self, T, mu=None, mpmath=False):
        if mu is None:
            mu = self.mu
        return self._pMuMu_b(T, mu, mpmath)
    def rho(self, T, mu=None, mpmath=False):
        if mu is None:
            mu = self.mu
        return self._rho_b(T, mu, mpmath) + self._rho_r(T, mpmath)
    def rhoT(self, T, mu=None, mpmath=False):
        if mu is None:
            mu = self.mu
        return self._rhoT_b(T, mu, mpmath) + self._rhoT_r(T, mpmath)
    def rhoMu(self, T, mu=None, mpmath=False):
        if mu is None:
            mu = self.mu
        return self._rhoMu_b(T, mu, mpmath)
    def w(self, T, mu=None, mpmath=False):
        if mu is None:
            mu = self.mu
        return self._w_b(T, mu, mpmath) + self._w_r(T, mpmath)
    def wT(self, T, mu=None, mpmath=False):
        if mu is None:
            mu = self.mu
        return self._wT_b(T, mu, mpmath) + self._wT_r(T, mpmath)
    def wMu(self, T, mu=None, mpmath=False):
        if mu is None:
            mu = self.mu
        return self._wMu_b(T, mu, mpmath)
    def n(self, T, mu=None, mpmath=False):
        if mu is None:
            mu = self.mu
        return self._n_b(T, mu, mpmath)
    def nT(self, T, mu=None, mpmath=False):
        if mu is None:
            mu = self.mu
        return self._nT_b(T, mu, mpmath)
    def nMu(self, T, mu=None, mpmath=False):
        if mu is None:
            mu = self.mu
        return self._nMu_b(T, mu, mpmath)
    def cs2(self, T, mu=None, mpmath=False, number_conservation=True):
        if mu is None:
            mu = self.mu
        return self._cs2
