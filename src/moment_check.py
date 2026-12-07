"""Independent series checks for the space-uniform two-bucket model (Section 5.1, Eq. 44).

With volatility varsigma_0 a(t) uniform in space, the killed semigroup on (B-, B+) is diagonalised by
Dirichlet sines e_n(s) = sqrt(2/L) sin(n pi (s - B-)/L), with decay exp(-lambda_n theta), lambda_n = varsigma_0^2 (n pi / L)^2 / 2
and theta = Theta(t) = int_0^t a^2(u) du.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial import legendre


def _sine_data(barriers: tuple[float, float], base_vol: float, n_terms: int) -> tuple[np.ndarray, np.ndarray, float]:
    L = barriers[1] - barriers[0]
    n = np.arange(1, n_terms + 1)
    return n, 0.5 * base_vol**2 * (n * np.pi / L) ** 2, L


def _e_at(n: np.ndarray, L: float, s0: float, B: float) -> np.ndarray:
    return np.sqrt(2.0 / L) * np.sin(n * np.pi * (s0 - B) / L)


def _integral_one(n: np.ndarray, L: float) -> np.ndarray:
    """int_D e_n ds."""
    return np.sqrt(2.0 / L) * L * (1.0 - (-1.0) ** n) / (n * np.pi)


def _corridor_gram(n: np.ndarray, L: float, B: float, corridor: tuple[float, float]) -> np.ndarray:
    """W_{nm} = int_C e_n e_m ds (closed form)."""
    a, b = (corridor[0] - B) * np.pi / L, (corridor[1] - B) * np.pi / L
    k = n[:, None] * 1.0
    m = n[None, :] * 1.0
    diff = k - m
    summ = k + m
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(diff == 0, b - a, (np.sin(diff * b) - np.sin(diff * a)) / diff)
    s = (np.sin(summ * b) - np.sin(summ * a)) / summ
    return (2.0 / L) * (L / np.pi) * 0.5 * (d - s)


def exact_survival_series(barriers, base_vol: float, theta_total: float, s0: float, n_terms: int = 2500) -> float:
    """P(tau > T) = sum_m <1, e_m> exp(-lambda_m Theta(T)) e_m(S_*) (killed homogeneous diffusion)."""
    n, lam, L = _sine_data(barriers, base_vol, n_terms)
    return float(np.sum(_integral_one(n, L) * np.exp(-lam * theta_total) * _e_at(n, L, s0, barriers[0])))


def _time_kernel(lam: np.ndarray, theta_lo: float, theta_hi: float, theta_total: float, a2: float, dt: float) -> np.ndarray:
    """K_{nm} = int_bucket exp(-lam_n theta(t) - lam_m (Theta(T) - theta(t))) dt with theta linear in t (slope a2)."""
    d = lam[:, None] - lam[None, :]
    x = d * a2 * dt
    a_lo = -lam[:, None] * theta_lo - lam[None, :] * (theta_total - theta_lo)
    a_hi = -lam[:, None] * theta_hi - lam[None, :] * (theta_total - theta_hi)
    small = np.abs(x) < 1e-12
    xs = np.where(small, 1.0, x)
    with np.errstate(over="ignore", invalid="ignore"):
        pos = -np.expm1(-np.abs(xs)) / np.abs(xs) * np.exp(a_lo)
        neg = np.expm1(-np.abs(xs)) / (-np.abs(xs)) * np.exp(a_hi)
    return dt * np.where(small, np.exp(a_lo), np.where(x > 0, pos, neg))


def semigroup_first_moment(barriers, corridor, base_vol: float, a2: tuple[float, ...], dt: tuple[float, ...],
                           s0: float, n_terms: int = 2500) -> float:
    """E[A_T 1_{tau>T}] by Eq. (44): int_0^T [P_{Theta(t)} {1_C P_{Theta(T)-Theta(t)} 1}](S_*) dt.

    The double sine series has ``n_terms`` terms per index; the time integral is done analytically per bucket.
    """
    n, lam, L = _sine_data(barriers, base_vol, n_terms)
    W = _corridor_gram(n, L, barriers[0], corridor)
    c = _integral_one(n, L)
    e0 = _e_at(n, L, s0, barriers[0])
    theta_total = float(np.dot(a2, dt))
    total, theta_lo = 0.0, 0.0
    for a2_k, dt_k in zip(a2, dt):
        theta_hi = theta_lo + a2_k * dt_k
        K = _time_kernel(lam, theta_lo, theta_hi, theta_total, a2_k, dt_k)
        total += float(e0 @ ((W * K) @ c))
        theta_lo = theta_hi
    return total


def exact_terminal_series(barriers, base_vol: float, theta_total: float, s0: float, payoff, kink: float,
                          n_terms: int = 2500, n_quad: int = 4000) -> float:
    """E[g(S_T) 1_{tau>T}] = sum_m <g, e_m> exp(-lambda_m Theta(T)) e_m(S_*), <g, e_m> by Gauss-Legendre on both sides of ``kink``."""
    n, lam, L = _sine_data(barriers, base_vol, n_terms)
    z, wz = legendre.leggauss(n_quad)
    proj = np.zeros(n_terms)
    for lo, hi in ((barriers[0], kink), (kink, barriers[1])):
        s = 0.5 * (hi - lo) * (z + 1.0) + lo
        w = 0.5 * (hi - lo) * wz
        proj += np.sin(np.outer(n, s - barriers[0]) * np.pi / L) @ (w * payoff(s)) * np.sqrt(2.0 / L)
    return float(np.sum(proj * np.exp(-lam * theta_total) * _e_at(n, L, s0, barriers[0])))
