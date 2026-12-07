"""Bucket vegas by Frechet derivatives of the bucket propagators (paper Section 4.3, Eq. 35).

Public signatures
-----------------
bucket_vega_transforms(model, xi, buckets) -> dict[int, (len(xi),) complex array]
    d Xi_M(xi) / d eps_k for a proportional shift of all layer volatilities of bucket k.
bucket_vega_laws(model, xi, buckets, corridor_masses_derivative) -> dict[int, AccrualLaw]
    laws whose payoff functionals give d price / d eps_k (the price is linear in (Xi, p_1)).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from src.cosine import AccrualLaw
from src.spectral import SpectralModel, killed_value


def corridor_mass_derivative(model: SpectralModel, start: float, bucket: int) -> float:
    """d p_1 / d eps_k: the stay-in-corridor probability uses the killed propagators on the corridor layers."""
    lo, hi = model.corridor
    sel = (model.breaks[:-1] >= lo - 1e-12) & (model.breaks[1:] <= hi + 1e-12)
    sub = model.breaks[np.r_[sel, False] | np.r_[False, sel]]
    return float(killed_value(sub, model.sig_tiles[:, sel], model.dt, model.n_modes,
                              lambda s: np.ones_like(s), [start], d_bucket=bucket)[0])


def bucket_vega_transforms(model: SpectralModel, xi: np.ndarray, buckets: list[int]) -> dict[int, np.ndarray]:
    """Analytic d Xi_M / d eps_k, Eq. (35): at eps = 0, dH_k/d eps = -2 Lambda_k.

    Z = exp(dt [[H, D], [0, H]]) = [[E, dE], [0, E]] (Van Loan) gives the Frechet derivative dE of the bucket
    exponential; the transfer matrices, the terminal projection and the evaluation at the start cancel in the
    price and are untouched, so the otherwise unchanged recursion is differentiated bucket by bucket.
    """
    K = model.n_buckets
    out = {k: np.empty(len(xi), complex) for k in buckets}
    first = []                          # buckets with identical generators share one block exponential
    for k in range(K):
        same = [q for q in first if model.dt[q] == model.dt[k] and np.array_equal(model.Lam[q], model.Lam[k])
                and np.array_equal(model.Cm[q], model.Cm[k])]
        first.append(same[0] if same else k)
    for j, x in enumerate(xi):
        x = float(x)
        done: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for k in sorted(set(first)):
            H = -model.Lam[k] + 1j * x * model.Cm[k]
            n = H.shape[0]
            blk = np.zeros((2 * n, 2 * n), complex)
            blk[:n, :n] = H
            blk[n:, n:] = H
            blk[:n, n:] = -2.0 * model.Lam[k]
            Z = expm(model.dt[k] * blk)
            done[k] = (Z[:n, :n], Z[:n, n:])
        E = [done[first[k]][0] for k in range(K)]
        dE = [done[first[k]][1] for k in range(K)]
        u = [None] * K                     # u_k: input of bucket k, u_K = b_K, u_k = R_k z_{k+1}
        u[K - 1] = model.bK.astype(complex)
        for k in range(K - 2, -1, -1):
            u[k] = model.R[k] @ (E[k + 1] @ u[k + 1])
        left = model.e_start[:, 0].astype(complex)          # row vector e_1(S_*)^T E_1 R_1 ... (forward)
        for k in range(K):
            if k in out:
                out[k][j] = left @ (dE[k] @ u[k])
            if k < K - 1:
                left = (left @ E[k]) @ model.R[k]
    return out


def bucket_vega_laws(model: SpectralModel, xi: np.ndarray, buckets: list[int], start: float, T: float
                     ) -> dict[int, AccrualLaw]:
    """Derivative laws: the cosine inversion is linear in (Xi, p_1) (p_0 = 0 for a start in the corridor),
    so pricing the derivative law with the payoff coefficients gives the bucket vega."""
    dphi = bucket_vega_transforms(model, xi, buckets)
    return {k: AccrualLaw(dphi[k], 0.0, corridor_mass_derivative(model, start, k), T) for k in buckets}
