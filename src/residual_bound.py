"""Computable residual bound of Section 4.2 (Eqs. 30-33) and the H1-norm error of the transformed solution.

Public signatures
-----------------
bucket_trajectory_bound(model, k, xi, g_nodes, n_time=12) -> float             # right side of Eq. (30), d_k(xi)
residual_bound(model, xi) -> float                                              # Eq. (33), survival transform, g = 1 at T
first_bucket_function(model, xi) -> ndarray                                    # w_M(0) at the nodes of bucket 1
hnorm_error(model, ref_model, xi) -> float                                     # speed-measure norm of w_M(0) - w_ref(0)
h1_error(model, ref_model, xi) -> float                                        # H1 norm of w_M(0) - w_ref(0) in bucket 1
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial import legendre as leg
from scipy.linalg import expm

from src.layered_basis import EDGE_POWERS
from src.spectral import SpectralModel


def _psi_nodes(model: SpectralModel) -> np.ndarray:
    """Explicit edge sources psi_{c,p} at the nodes, in the order of the edge functions (Appendix A)."""
    quad = model.bases[0].quad
    width = model.corridor[1] - model.corridor[0]
    out = []
    for y in model.corridor:
        for p in EDGE_POWERS:
            out.append(np.where(quad.x > y, ((quad.x - y) / width) ** p, 0.0))
    return np.array(out)


def _residual_norm(model: SpectralModel, k: int, xi: float, z: np.ndarray, psi: np.ndarray) -> float:
    """||r_xi||_H for the trial-space coefficients z of bucket k, Eqs. (31)-(32)."""
    b = model.bases[k]
    M = b.n_modes
    wr = b.weight()
    w = z @ b.E
    f = 1j * xi * np.where(b.in_corridor, w, 0.0)
    if b.n_edge:
        beta = b.T @ z[M:]  # G w_M = -sum mu_n(...) e_n - sum beta_{c,p} psi_{c,p}; the eigen part lies in V
        f = f - beta @ psi
    proj = b.E @ (wr * np.conj(f))
    sq = np.sum(wr * np.abs(f) ** 2) - np.sum(np.abs(proj) ** 2)
    return float(np.sqrt(max(sq, 0.0)))


def bucket_trajectory_bound(model: SpectralModel, k: int, xi: float, g_nodes: np.ndarray, n_time: int = 12) -> float:
    """d_k(xi): right side of Eq. (30) for the terminal function ``g_nodes`` (values at the nodes) of bucket k."""
    b = model.bases[k]
    wr = b.weight()
    coeff = b.E @ (wr * g_nodes)
    proj_err = np.sqrt(max(np.sum(wr * np.abs(g_nodes) ** 2) - np.sum(np.abs(coeff) ** 2), 0.0))
    mu1 = b.mu[0]
    delta = model.dt[k]
    H = -model.Lam[k] + 1j * xi * model.Cm[k]
    psi = _psi_nodes(model) if b.n_edge else None
    s_nodes, s_w = leg.leggauss(n_time)
    s_nodes, s_w = 0.5 * delta * (s_nodes + 1), 0.5 * delta * s_w
    integral = 0.0
    for s, w in zip(s_nodes, s_w):
        zs = expm(s * H) @ coeff
        integral += w * np.exp(-mu1 * (delta - s)) * _residual_norm(model, k, xi, zs, psi)
    return float(np.exp(-mu1 * delta) * proj_err + integral)


def residual_bound(model: SpectralModel, xi: float, n_time: int = 12) -> float:
    """Bound E_1 <= sum_k (prod_{j<k} a_j gamma_j) d_k of Eq. (33) for the survival transform."""
    K = model.n_buckets
    total, prefactor = 0.0, 1.0
    g_nodes = np.ones(len(model.bases[-1].quad.x))
    d = [0.0] * K
    # backward pass: terminal function of bucket k is the reconstruction from bucket k+1
    for k in range(K - 1, -1, -1):
        d[k] = bucket_trajectory_bound(model, k, xi, g_nodes, n_time)
        b = model.bases[k]
        coeff = b.E @ (b.weight() * g_nodes)
        z0 = expm(model.dt[k] * (-model.Lam[k] + 1j * xi * model.Cm[k])) @ coeff
        g_nodes = z0 @ b.E
        # the next (earlier) bucket k-1 receives this function in its own speed measure and basis
    for k in range(K):
        total += prefactor * d[k]
        if k < K - 1:
            gamma = np.max(model.sig_tiles[k + 1] / model.sig_tiles[k])
            prefactor *= np.exp(-model.bases[k].mu[0] * model.dt[k]) * gamma
    return float(total)


def first_bucket_function(model: SpectralModel, xi: float) -> np.ndarray:
    """Transformed solution w_M(0, .) of bucket 1 at its quadrature nodes."""
    g_nodes = np.ones(len(model.bases[-1].quad.x))
    for k in range(model.n_buckets - 1, -1, -1):
        b = model.bases[k]
        coeff = b.E @ (b.weight() * g_nodes)
        z0 = expm(model.dt[k] * (-model.Lam[k] + 1j * xi * model.Cm[k])) @ coeff
        g_nodes = z0 @ b.E
    return g_nodes


def first_bucket_derivative(model: SpectralModel, xi: float) -> np.ndarray:
    """Derivative of the transformed solution w_M(0, .) at the nodes of bucket 1."""
    g_nodes = np.ones(len(model.bases[-1].quad.x))
    for k in range(model.n_buckets - 1, -1, -1):
        b = model.bases[k]
        coeff = b.E @ (b.weight() * g_nodes)
        z0 = expm(model.dt[k] * (-model.Lam[k] + 1j * xi * model.Cm[k])) @ coeff
        g_nodes = z0 @ b.E
        dg = z0 @ b.dE
    return dg


def hnorm_error(model: SpectralModel, ref_model: SpectralModel, xi: float) -> float:
    """Speed-measure norm sqrt(int |f|^2 m_1(ds)) of f = w_M(0) - w_ref(0), the norm in which Eq. (33) bounds E_1."""
    assert np.allclose(model.bases[0].quad.x, ref_model.bases[0].quad.x)
    b = model.bases[0]
    f = first_bucket_function(model, xi) - first_bucket_function(ref_model, xi)
    return float(np.sqrt(np.sum(b.weight() * np.abs(f) ** 2)))


def h1_error(model: SpectralModel, ref_model: SpectralModel, xi: float) -> float:
    """sqrt(int |f'|^2 ds + int |f|^2 m_1(ds)) of f = w_M(0) - w_ref(0); both models must share the nodes."""
    assert np.allclose(model.bases[0].quad.x, ref_model.bases[0].quad.x)
    b = model.bases[0]
    f = first_bucket_function(model, xi) - first_bucket_function(ref_model, xi)
    df = first_bucket_derivative(model, xi) - first_bucket_derivative(ref_model, xi)
    return float(np.sqrt(np.sum(b.quad.w * np.abs(df) ** 2) + np.sum(b.weight() * np.abs(f) ** 2)))
