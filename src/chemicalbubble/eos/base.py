from abc import ABC, abstractmethod


class EoS(ABC):
    @abstractmethod
    def p(self, T, mu=None, mpmath=False):
        pass
    @abstractmethod
    def pT(self, T, mu=None, mpmath=False):
        pass
    @abstractmethod
    def pMu(self, T, mu=None, mpmath=False):
        pass
    @abstractmethod
    def pTMu(self, T, mu=None, mpmath=False):
        pass
    @abstractmethod
    def pTT(self, T, mu=None, mpmath=False):
        pass
    @abstractmethod
    def pMuMu(self, T, mu=None, mpmath=False):
        pass
    @abstractmethod
    def rho(self, T, mu=None, mpmath=False):
        pass
    @abstractmethod
    def rhoT(self, T, mu=None, mpmath=False):
        pass
    @abstractmethod
    def rhoMu(self, T, mu=None, mpmath=False):
        pass
    @abstractmethod
    def w(self, T, mu=None, mpmath=False):
        pass
    @abstractmethod
    def wT(self, T, mu=None, mpmath=False):
        pass
    @abstractmethod
    def wMu(self, T, mu=None, mpmath=False):
        pass
    @abstractmethod
    def n(self, T, mu=None, mpmath=False):
        pass
    @abstractmethod
    def nT(self, T, mu=None, mpmath=False):
        pass
    @abstractmethod
    def nMu(self, T, mu=None, mpmath=False):
        pass
    @abstractmethod
    def cs2(self, T, mu=None, mpmath=False, number_conservation=True):
        pass
