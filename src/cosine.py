"""Cosine inversion of the occupation transform on [0, 1] (paper Section 4.5, Eqs. 36-42).

Public signatures
-----------------
AccrualLaw(phi, p0, p1, T=1.0, fit_endpoints=True, n_fit_terms=2) -> object with methods
    price_call(K_A), price_digital(K_A), price_linear(), price_capped(c), cdf(a), price(payoff_name, level)
    eta (cosine moments of the continuous part after subtraction), coeffs (fitted endpoint amplitudes)
    cdf_diagnostics(n_grid) -> (largest CDF decrease, smallest density value)
cosine_moments_endpoint_terms(F) -> (4, F+1) moments of a^-1/2, a^1/2, (1-a)^-1/2, (1-a)^1/2
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial import legendre

# Exponents of the leading endpoint terms a^p near 0 and (1-a)^p near 1 (inverse square-root
# singularity and its next term); the paper fits "two leading terms at each end".
END_POWERS = (-0.5, 0.5)


def _moments_at_zero_end(power: float, F: int, panels: int = 256, nodes: int = 48) -> np.ndarray:
    """phi(n) = int_0^1 a^power cos(n pi a) da, n = 0..F, via a = u^2 and composite Gauss-Legendre."""
    z, wz = legendre.leggauss(nodes)
    edges = np.linspace(0.0, 1.0, panels + 1)
    u = (0.5 * (edges[1:] - edges[:-1])[:, None] * z[None, :] + 0.5 * (edges[1:] + edges[:-1])[:, None]).ravel()
    w = (0.5 * (edges[1:] - edges[:-1])[:, None] * wz[None, :]).ravel()
    n = np.arange(F + 1)
    integrand_w = w * 2.0 * u ** (2 * power + 1.0)       # a^power da = u^(2 power) 2u du
    return np.cos(np.pi * n[:, None] * u[None, :] ** 2) @ integrand_w


def cosine_moments_endpoint_terms(F: int) -> np.ndarray:
    """Cosine moments of the four endpoint terms; end-at-one terms use cos(n pi (1-b)) = (-1)^n cos(n pi b)."""
    sign = (-1.0) ** np.arange(F + 1)
    zero_end = [_moments_at_zero_end(p, F) for p in END_POWERS]
    return np.array(zero_end + [sign * m for m in zero_end])


def _pow_int(power: float, lo: float, hi: float) -> float:
    """int_lo^hi x^power dx for x >= 0, power > -1."""
    return (hi ** (power + 1.0) - lo ** (power + 1.0)) / (power + 1.0)


def _term_integrals(p: float, end: int, lo: float, hi: float, shift: float = 0.0, slope: float = 1.0) -> float:
    """int_lo^hi (slope*a - shift) g(a) da for g = a^p (end 0) or (1-a)^p (end 1); shift in a units."""
    if end == 0:
        return slope * _pow_int(p + 1.0, lo, hi) - shift * _pow_int(p, lo, hi)
    # x = 1 - a, a = 1 - x: (slope*(1-x) - shift) = (slope - shift) - slope*x; limits swap
    xlo, xhi = 1.0 - hi, 1.0 - lo
    return (slope - shift) * _pow_int(p, xlo, xhi) - slope * _pow_int(p + 1.0, xlo, xhi)


class AccrualLaw:
    """Accrued-fraction measure nu = p0 delta_0 + p1 delta_1 + q(a) da from transform values phi_n, n = 0..F.

    ``phi`` holds Phi(n pi / T) for n = 0..F (complex); eta_n = Re phi_n - p0 - (-1)^n p1 (Section 4.5).
    With ``fit_endpoints`` the two leading terms at each end are fitted by least squares to eta_n for
    F/2 <= n <= F, their cosine moments removed before the expansion and their payoff integrals
    restored analytically (the endpoint masses are kept fixed).
    """

    def __init__(self, phi: np.ndarray, p0: float, p1: float, T: float = 1.0,
                 fit_endpoints: bool = True, n_fit_terms: int = 2):
        phi = np.asarray(phi)
        self.F = len(phi) - 1
        n = np.arange(self.F + 1)
        self.p0, self.p1, self.T = p0, p1, T
        self.eta_raw = phi.real - p0 - (-1.0) ** n * p1
        self.fit = fit_endpoints
        self.powers = list(END_POWERS[:n_fit_terms])
        if fit_endpoints:
            mom = cosine_moments_endpoint_terms(self.F)
            idx = [j for j in range(2 * len(END_POWERS)) if END_POWERS[j % len(END_POWERS)] in self.powers]
            self._ends = [(j // len(END_POWERS), END_POWERS[j % len(END_POWERS)]) for j in idx]
            basis = mom[idx]
            win = slice(self.F // 2, self.F + 1)
            scale = np.linalg.norm(basis[:, win], axis=1)
            coef, *_ = np.linalg.lstsq((basis[:, win] / scale[:, None]).T, self.eta_raw[win], rcond=None)
            self.coeffs = coef / scale
            self.eta = self.eta_raw - self.coeffs @ basis
        else:
            self._ends, self.coeffs = [], np.zeros(0)
            self.eta = self.eta_raw.copy()

    def _coef_sum(self, fn) -> float:
        return float(sum(c * fn(p, end) for c, (end, p) in zip(self.coeffs, self._ends)))

    def _expand(self, H: np.ndarray) -> float:
        return float(self.eta[0] * H[0] + 2.0 * np.sum(self.eta[1:] * H[1:]))

    def price_call(self, K_A: float) -> float:
        n = np.arange(1, self.F + 1)
        H = np.concatenate([[0.5 * (1 - K_A) ** 2], ((-1.0) ** n - np.cos(n * np.pi * K_A)) / (n * np.pi) ** 2])
        sing = self._coef_sum(lambda p, e: _term_integrals(p, e, K_A, 1.0, shift=K_A))
        return self.p1 * (1.0 - K_A) + self._expand(H) + sing

    def price_digital(self, K_A: float) -> float:
        n = np.arange(1, self.F + 1)
        H = np.concatenate([[1.0 - K_A], -np.sin(n * np.pi * K_A) / (n * np.pi)])
        sing = self._coef_sum(lambda p, e: _term_integrals(p, e, K_A, 1.0, shift=-1.0, slope=0.0))
        return self.p1 + self._expand(H) + sing

    def price_linear(self) -> float:
        """E[alpha 1_{tau>T}] (or E[alpha]): payoff h(a) = a, H_0 = 1/2, H_n = ((-1)^n - 1)/(n pi)^2."""
        n = np.arange(1, self.F + 1)
        H = np.concatenate([[0.5], ((-1.0) ** n - 1.0) / (n * np.pi) ** 2])
        sing = self._coef_sum(lambda p, e: _term_integrals(p, e, 0.0, 1.0))
        return self.p1 + self._expand(H) + sing

    def price_capped(self, c: float) -> float:
        """min(a, c) = a - (a - c)^+."""
        return self.price_linear() - self.price_call(c)

    def price(self, payoff: str, level: float) -> float:
        return {"call": self.price_call, "digital": self.price_digital, "cap": self.price_capped}[payoff](level)

    def cdf(self, a: float) -> float:
        """F_F(a) = p0 + eta_0 a + 2 sum eta_n sin(n pi a)/(n pi) + fitted-term integrals, Eq. (42)."""
        n = np.arange(1, self.F + 1)
        series = self.eta[0] * a + 2.0 * np.sum(self.eta[1:] * np.sin(n * np.pi * a) / (n * np.pi))
        sing = self._coef_sum(lambda p, e: _term_integrals(p, e, 0.0, a, slope=0.0, shift=-1.0))
        return self.p0 + series + sing

    def density(self, a: np.ndarray) -> np.ndarray:
        """Continuous part q(a) = eta_0 + 2 sum eta_n cos(n pi a) + fitted terms."""
        a = np.asarray(a, float)
        n = np.arange(1, self.F + 1)
        q = self.eta[0] + 2.0 * (np.cos(np.pi * np.outer(a, n)) @ self.eta[1:])
        for c, (end, p) in zip(self.coeffs, self._ends):
            q = q + c * (a**p if end == 0 else (1.0 - a) ** p)
        return q

    def cdf_diagnostics(self, n_grid: int = 2001) -> tuple[float, float]:
        """Largest CDF decrease and smallest density value on a grid (positivity/monotonicity monitor)."""
        grid = np.linspace(0.0, 1.0, n_grid)[1:-1]
        vals = np.array([self.cdf(a) for a in grid])
        dec = float(max(0.0, -np.min(np.diff(vals))))
        return dec, float(np.min(self.density(grid)))
