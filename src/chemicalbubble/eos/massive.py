import mpmath as mp
import numpy as np
import scipy as sc

from chemicalbubble.eos.base import EoS


class EoSMassive(EoS):
    """
    If m/T > 590 -> use asymptote
    """
    boltzmann = True  # Maxwell-Juttner statistics: w(T, mu) = exp(mu/T) w(T, 0) and p = n T (without the heat bath)
    def __init__(self, mass:float, gstar:float, heat_bath:bool=False, mu:float=0):
        self.mass = mass
        self.gstar = gstar
        self.mu = mu
        self.heat_bath = heat_bath
        if self.heat_bath is False:
            self.gstar = 0
        self.name = "Boltzmann"
        
    def __repr__(self) -> str:
        if self.heat_bath:
            return f"Name: {self.name}, Mass: {self.mass},  g*: {self.gstar}, Mu: {self.mu}"
        else:
            return f"Name: {self.name}, Mass: {self.mass}, Mu: {self.mu}"
    
    def f_besselk_exp(self, n, T, mu, mpmath=False):
        """K_n(m/T) * exp(mu/T), evaluated as kve(n, m/T) * exp((mu - m)/T).

        The exponentially scaled kve avoids overflow and underflow of K_n, so double
        precision is used whenever the result is representable. mpmath is used when
        requested, or when exp((mu - m)/T) is outside the double range.
        """
        if not mpmath:
            exponent = (mu - self.mass) / T
            if -700 < exponent < 700:
                return sc.special.kve(n, self.mass / T) * np.exp(exponent)
        mT = mp.mpf(str(self.mass))/mp.mpf(str(T))
        muT = mp.mpf(str(mu))/mp.mpf(str(T))
        besselk_exp = mp.besselk(n, mT)*mp.exp(muT)
        if not mpmath:
            besselk_exp = float(besselk_exp)
            assert besselk_exp != 0, f"{n}, {T}, {mu}"
        return besselk_exp

    ###############################################################################
    # ------------------------------  Dark matter  ------------------------------ #
    ###############################################################################
    
    def _p_b(self, T, mu, mpmath=False):
        besselk_exp = self.f_besselk_exp(2, T, mu, mpmath)
        pi = mp.pi if mpmath else np.pi
        return (
            self.mass**2
            * T**2
            / (2 * pi**2)*besselk_exp
        )
        
    def _pT_b(self, T, mu, mpmath=False):
        besselk_exp1 = self.f_besselk_exp(1, T, mu, mpmath)
        besselk_exp2 = self.f_besselk_exp(2, T, mu, mpmath)
        pi = mp.pi if mpmath else np.pi
        return (
            self.mass**2
            / (2 * pi**2)
            * ((4 * T - mu) * besselk_exp2 + self.mass * besselk_exp1)
        )
        
    def _pMu_b(self, T, mu, mpmath=False):
        besselk_exp2 = self.f_besselk_exp(2, T, mu, mpmath)
        pi = mp.pi if mpmath else np.pi
        return (
            self.mass**2
            * T
            / (2 * pi**2)
            * besselk_exp2
        )


    def _pTMu_b(self, T, mu, mpmath=False):
        besselk_exp1 = self.f_besselk_exp(1, T, mu, mpmath)
        besselk_exp2 = self.f_besselk_exp(2, T, mu, mpmath)
        pi = mp.pi if mpmath else np.pi
        return (
            self.mass**2
            / (2 * pi**2)
            * ((3 * T - mu) * besselk_exp2 + self.mass * besselk_exp1)
        ) / T
        
    def _pTT_b(self, T, mu, mpmath=False):
        besselk_exp1 = self.f_besselk_exp(1, T, mu, mpmath)
        besselk_exp2 = self.f_besselk_exp(2, T, mu, mpmath)
        pi = mp.pi if mpmath else np.pi
        return (
            self.mass**2
            / (2 * pi**2)
            / T**2
            * (
                self.mass * (3 * T - 2 * mu) * besselk_exp1
                + (self.mass**2 + 12 * T**2 - 6 * T * mu + mu**2) * besselk_exp2
            )
        )
        
    def _pMuMu_b(self, T, mu, mpmath=False):
        besselk_exp2 = self.f_besselk_exp(2, T, mu, mpmath)
        pi = mp.pi if mpmath else np.pi
        return (
            self.mass**2
            / (2 * pi**2)
            * besselk_exp2
        )
        
    def _rho_b(self, T, mu, mpmath=False):
        besselk_exp1 = self.f_besselk_exp(1, T, mu, mpmath)
        pi = mp.pi if mpmath else np.pi
        return self.mass**3 * T * besselk_exp1 / (
            2 * pi**2
        ) + 3 * self._p_b(T, mu, mpmath)
        
    def _rhoT_b(self, T, mu, mpmath=False):
        besselk_exp0 = self.f_besselk_exp(0, T, mu, mpmath)
        besselk_exp1 = self.f_besselk_exp(1, T, mu, mpmath)
        besselk_exp2 = self.f_besselk_exp(2, T, mu, mpmath)
        pi = mp.pi if mpmath else np.pi
        return (
            self.mass**3
            / (2 * pi**2)
            * (
                (1 - mu / T) * besselk_exp1
                + self.mass / (2 * T) * (besselk_exp0 + besselk_exp2)
            )
            + 3 * self._pT_b(T, mu, mpmath)
        )
        
    def _rhoMu_b(self, T, mu, mpmath=False):
        besselk_exp1 = self.f_besselk_exp(1, T, mu, mpmath)
        pi = mp.pi if mpmath else np.pi
        return self.mass**3 * besselk_exp1 / (
            2 * pi**2
        ) + 3 * self._pMu_b(T, mu, mpmath)
        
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
        if isinstance(T, np.ndarray) and T.size == 1:
            T = T.item()  # optimizers pass 1-element arrays; numpy >= 2.5 refuses float() on them
        if np.ndim(T) > 0:
            raise TypeError(f"EoSMassive.cs2 takes a scalar T, got an array of shape {np.shape(T)}; call it once per temperature")
        if self.heat_bath: # If other fluid is present
            if mu is None:
                mu = self.mu
                
            if (self.mass/T > 300 or -300 > mu/T or mu/T > 300 ):
                mpmath = True
            
            w_chi = self._w_b(T, mu, mpmath)
            p_chi = self._p_b(T, mu, mpmath)
            p_r = self._p_r(T, mpmath)
            wp_chi = w_chi / p_chi
            pp_chi = p_r / p_chi
            if (number_conservation and isinstance(number_conservation, bool)) or (number_conservation=="yes" and isinstance(number_conservation, str)):
                _cs2 =  (
                    1 / (wp_chi + 4 * pp_chi)
                    * (
                        1
                        - (1 + 4 * pp_chi) ** 2
                        / (1 - 5 * wp_chi + wp_chi**2 - (self.mass / T) ** 2 - 12 * pp_chi)
                    )
                )
            else:
                # c_s^2 = s / (T ds/dT) at mu = 0, s = (w_chi + 4 p_r) / T, T ds/dT = (3 w_chi + (m/T)^2 p_chi + 12 p_r) / T
                _cs2 = 1 / (3 + (self.mass / T)**2 / (wp_chi + 4 * pp_chi))
        else:
            if T/self.mass < 0.05 and number_conservation:
                y = T/self.mass
                return 5/3 * y - 35*y**2/6 + 145*y**3/8 - 1345*y**4/24 + 69875*y**5/384-19775/32*y**6+6516275/3072*y**7-341575*y**8/48
            if (self.mass/T > 300):
                # Use mpmath
                _m = mp.mpf(str(self.mass))
                _T = mp.mpf(str(T))
                _mT = _m/_T
                omega_m1 = _mT*mp.besselk(3,_mT)/mp.besselk(2, _mT) -1
            else:
                _mT = self.mass/T
                omega_m1 = _mT*sc.special.kn(3,_mT)/sc.special.kn(2, _mT) -1

            if (number_conservation and isinstance(number_conservation, bool)) or (number_conservation=="yes" and isinstance(number_conservation, str)):
                _cs2 =  float(1/(1+omega_m1)*(1-1/(omega_m1**2-3*omega_m1-3-_mT**2)))
            else:
                _cs2 = float(1/(3+_mT**2/(1+omega_m1)))
        return min(float(_cs2), 1/3)
