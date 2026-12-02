import mpmath as mp
import numpy as np


class EoSSystem:
    def __init__(self, eos_m, eos_p):
        self.eos_m = eos_m
        self.eos_p = eos_p
        # the profile solvers' closed forms for the state behind the wall (number conservation) hold only for Boltzmann
        # statistics on both sides and no heat bath behind the wall; otherwise they solve the matching equations numerically
        self.closed_form = getattr(eos_m, "boltzmann", False) and getattr(eos_p, "boltzmann", False) and not eos_m.heat_bath

    def _exponent_out_of_range(self, T_m, T_p, mu_m, mu_p):
        """True if exp((mu - m)/T) of either phase is outside the double range. The quantum EoS scale out only negative
        exponents (f <= 1 for fermions with mu > m), so a large positive one is not out of range for them."""
        for eos, T, mu in ((self.eos_m, T_m, mu_m), (self.eos_p, T_p, mu_p)):
            exponent = (mu - getattr(eos, "mass", 0)) / T
            if not getattr(eos, "boltzmann", True):
                exponent = min(exponent, 0)
            if not -700 < exponent < 700:
                return True
        return False

    def _resolve_mu(self, mu_m, mu_p):
        if mu_m is None:
            mu_m = self.eos_m.mu
        if mu_p is None:
            mu_p = self.eos_p.mu
        return mu_m, mu_p

    def matching_equation1(self, v_m, v_p, T_m, T_p, mu_m=None, mu_p=None, mpmath=False, **kwargs):
        mu_m, mu_p = self._resolve_mu(mu_m, mu_p)
        if not (mpmath or self._exponent_out_of_range(T_m, T_p, mu_m, mu_p)):
            wm_wp = self.eos_m.w(T_m, mu_m) / self.eos_p.w(T_p, mu_p)
            return wm_wp * v_m / (1 - v_m**2) - v_p / (1 - v_p**2)
        T_m, T_p, mu_m, mu_p, v_m, v_p = (mp.mpf(str(x)) for x in (T_m, T_p, mu_m, mu_p, v_m, v_p))
        wm = self.eos_m.w(T_m, mu_m, mpmath=True)
        wp = self.eos_p.w(T_p, mu_p, mpmath=True)
        return float(wm / wp * v_m / (1 - v_m**2) - v_p / (1 - v_p**2))

    def matching_equation2(self, dV, v_m, v_p, T_m, T_p, mu_m=None, mu_p=None, mpmath=False, **kwargs):
        mu_m, mu_p = self._resolve_mu(mu_m, mu_p)
        if not (mpmath or self._exponent_out_of_range(T_m, T_p, mu_m, mu_p)):
            wp = self.eos_p.w(T_p, mu_p)
            wm_wp = self.eos_m.w(T_m, mu_m) / wp
            pmppdV_wp = (self.eos_m.p(T_m, mu_m) - self.eos_p.p(T_p, mu_p) + dV) / wp
            return wm_wp * v_m**2 / (1 - v_m**2) - v_p**2 / (1 - v_p**2) + pmppdV_wp
        T_m, T_p, mu_m, mu_p, v_m, v_p = (mp.mpf(str(x)) for x in (T_m, T_p, mu_m, mu_p, v_m, v_p))
        wm = self.eos_m.w(T_m, mu_m, mpmath=True)
        wp = self.eos_p.w(T_p, mu_p, mpmath=True)
        pmppdV_wp = (self.eos_m.p(T_m, mu_m, mpmath=True) - self.eos_p.p(T_p, mu_p, mpmath=True) + dV) / wp
        return float(wm / wp * v_m**2 / (1 - v_m**2) - v_p**2 / (1 - v_p**2) + pmppdV_wp)

    def matching_equation3(self, v_m, v_p, T_m, T_p, mu_m=None, mu_p=None, mpmath=False, **kwargs):
        assert mu_m is not None and mu_p is not None
        if not (mpmath or self._exponent_out_of_range(T_m, T_p, mu_m, mu_p)):
            nm_np = self.eos_m.n(T_m, mu_m) / self.eos_p.n(T_p, mu_p)
            return nm_np * v_m / np.sqrt(1 - v_m**2) - v_p / np.sqrt(1 - v_p**2)
        T_m, T_p, mu_m, mu_p, v_m, v_p = (mp.mpf(str(x)) for x in (T_m, T_p, mu_m, mu_p, v_m, v_p))
        nm_np = self.eos_m.n(T_m, mu_m, mpmath=True) / self.eos_p.n(T_p, mu_p, mpmath=True)
        return float(nm_np * v_m / mp.sqrt(1 - v_m**2) - v_p / mp.sqrt(1 - v_p**2))
