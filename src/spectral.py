"""Spectral occupation-transform propagation across volatility buckets (paper Sections 3-4).

Public signatures
-----------------
build_model(breaks, sig_tiles, dt, corridor, n_modes, starts=(), use_edge=True, nq_extra=40) -> SpectralModel
transform_survival(model, xi) -> complex ndarray (len(xi), len(starts))        # Eq. (21)-(22)
transform_retained(model, xi) -> complex ndarray (len(xi), len(starts))        # Eq. (24)-(25)
transform_survival_vector(model, xi, g_nodes) -> complex ndarray (Mbar_1,)    # Eq. (10), coefficients z_1
first_moment_galerkin(model) -> float ndarray (len(starts),)                  # Eq. (D.1), survival convention
killed_value(sub_breaks, sub_sig, dt, n_modes, terminal, starts) -> ndarray    # ordinary killed bucket operators
endpoint_masses(breaks, sig_tiles, dt, corridor, n_modes, start, convention) -> (p0, p1)   # Section 4.4
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm
from threadpoolctl import threadpool_limits

from src.layered_basis import (BucketBasis, build_bucket_basis, default_quadrature_sizes,
                               make_quadrature)

# Dense matrices of order ~100 are fastest on one BLAS thread (multi-threading is ~30x slower here);
# a single core also matches the timing conditions of the comparison in Section 5.3.
threadpool_limits(1)


@dataclass
class SpectralModel:
    """Per-bucket spectral data of a tiled local-volatility model."""

    breaks: np.ndarray
    sig_tiles: np.ndarray       # (K, N) tile volatilities
    dt: np.ndarray              # (K,) bucket lengths
    corridor: tuple
    n_modes: int
    starts: np.ndarray
    bases: list                 # BucketBasis per bucket
    Lam: list                   # (Mbar, Mbar) energy matrices
    Cm: list                    # (Mbar, Mbar) corridor matrices, Eq. (17)
    cvec: list                  # corridor source vectors, Eq. (23)
    R: list                     # transfer matrices R_k (k = 0..K-2), Eq. (19)
    bK: np.ndarray              # terminal projection of one, Eq. (20)
    e_start: np.ndarray         # (Mbar_1, n_starts) first-bucket basis at the starting points
    wrho_last: np.ndarray       # speed-measure weights of the last bucket at the nodes

    @property
    def n_buckets(self) -> int:
        return len(self.dt)


def build_model(breaks, sig_tiles, dt, corridor, n_modes: int, starts=(), use_edge: bool = True,
                nq_extra: int = 40, nq_modes: int | None = None) -> SpectralModel:
    """Build bases and Galerkin matrices (Eqs. 17, 19, 20, 23) for every bucket.

    ``nq_modes`` sizes the quadrature for that many modes (to share nodes between models of different M).
    """
    breaks = np.asarray(breaks, float)
    sig_tiles = np.atleast_2d(np.asarray(sig_tiles, float))
    dt = np.asarray(dt, float)
    assert sig_tiles.shape == (len(dt), len(breaks) - 1)
    starts = np.asarray(starts, float)
    nq = default_quadrature_sizes(breaks, list(sig_tiles), n_modes if nq_modes is None else nq_modes, nq_extra)
    quad = make_quadrature(breaks, nq, tuple(starts))
    bases = [build_bucket_basis(breaks, s, corridor, n_modes, quad, use_edge) for s in sig_tiles]
    wr = [b.weight() for b in bases]
    Lam = [b.Lam for b in bases]
    Cm = [b.corridor_matrix() for b in bases]
    cvec = [b.corridor_vector() for b in bases]
    R = [(bases[k].E * wr[k]) @ bases[k + 1].E.T for k in range(len(bases) - 1)]
    bK = bases[-1].E @ wr[-1]
    e_start = bases[0].E[:, quad.point_index] if len(starts) else np.zeros((bases[0].mbar, 0))
    return SpectralModel(breaks, sig_tiles, dt, corridor, n_modes, starts, bases, Lam, Cm, cvec, R,
                         bK, e_start, wr[-1])


def _one_frequency_survival(model: SpectralModel, xi: float, zK: np.ndarray | None = None) -> np.ndarray:
    """Backward recursion Eq. (21) for one frequency; returns z_1."""
    z = model.bK.astype(complex) if zK is None else zK.astype(complex)
    for k in range(model.n_buckets - 1, -1, -1):
        H = -model.Lam[k] + 1j * xi * model.Cm[k]
        z = expm(model.dt[k] * H) @ z
        if k > 0:
            z = model.R[k - 1] @ z
    return z


def transform_survival(model: SpectralModel, xi: np.ndarray) -> np.ndarray:
    """Survival occupation transform Xi_M(xi) at every starting point, Eq. (22)."""
    out = np.empty((len(xi), model.e_start.shape[1]), complex)
    for j, x in enumerate(xi):
        out[j] = _one_frequency_survival(model, float(x)) @ model.e_start
    return out


def transform_survival_vector(model: SpectralModel, xi: float, g_nodes: np.ndarray) -> np.ndarray:
    """Coefficients z_1 of Eq. (10) for a terminal function g given at the nodes."""
    zK = model.bases[-1].E @ (model.wrho_last * g_nodes)
    return _one_frequency_survival(model, float(xi), zK)


def transform_retained(model: SpectralModel, xi: np.ndarray) -> np.ndarray:
    """Retained-accrual transform chi_M(xi) at every starting point, Eqs. (24)-(25)."""
    out = np.empty((len(xi), model.e_start.shape[1]), complex)
    for j, x in enumerate(xi):
        y = np.zeros(model.bases[-1].mbar, complex)
        for k in range(model.n_buckets - 1, -1, -1):
            H = -model.Lam[k] + 1j * x * model.Cm[k]
            n = H.shape[0]
            aug = np.zeros((n + 1, n + 1), complex)
            aug[:n, :n] = H
            aug[:n, n] = 1j * x * model.cvec[k]
            v = expm(model.dt[k] * aug) @ np.concatenate([y, [1.0]])
            z = v[:n]
            y = model.R[k - 1] @ z if k > 0 else z
        out[j] = 1.0 + z @ model.e_start
    return out


def first_moment_galerkin(model: SpectralModel) -> np.ndarray:
    """E[A_T 1_{tau>T}] from the Galerkin moment recursion Eq. (D.1) (m_1' = -Lam m_1 + C m_0)."""
    m0 = model.bK.copy()
    m1 = np.zeros_like(m0)
    for k in range(model.n_buckets - 1, -1, -1):
        n = len(m0)
        blk = np.zeros((2 * n, 2 * n))
        blk[:n, :n] = -model.Lam[k]
        blk[n:, n:] = -model.Lam[k]
        blk[n:, :n] = model.Cm[k]
        v = expm(model.dt[k] * blk) @ np.concatenate([m0, m1])
        m0, m1 = v[:n], v[n:]
        if k > 0:
            m0, m1 = model.R[k - 1] @ m0, model.R[k - 1] @ m1
    return m1 @ model.e_start


def killed_value(sub_breaks, sub_sig, dt, n_modes: int, terminal, starts, d_bucket: int | None = None) -> np.ndarray:
    """Value of E[g(S_T) 1_{no exit of the sub-domain}] by ordinary killed bucket operators.

    With ``d_bucket`` the derivative with respect to a proportional shift of all volatilities of that bucket
    is returned (the killed propagator exp(-dt mu) has Frechet derivative -2 dt mu exp(-dt mu), cf. Eq. 35).

    ``terminal`` is a callable of the price; ``sub_sig`` has shape (K, layers).
    """
    sub_breaks = np.asarray(sub_breaks, float)
    sub_sig = np.atleast_2d(np.asarray(sub_sig, float))
    starts = np.asarray(starts, float)
    nq = default_quadrature_sizes(sub_breaks, list(sub_sig), n_modes, 40)
    quad = make_quadrature(sub_breaks, nq, tuple(starts))
    bases = [build_bucket_basis(sub_breaks, s, None, n_modes, quad, False) for s in sub_sig]
    wr = [b.weight() for b in bases]
    z = bases[-1].E @ (wr[-1] * terminal(quad.x))
    for k in range(len(bases) - 1, -1, -1):
        z = np.exp(-dt[k] * bases[k].mu) * (-2.0 * dt[k] * bases[k].mu if k == d_bucket else 1.0) * z
        if k > 0:
            z = (bases[k - 1].E * wr[k - 1]) @ bases[k].E.T @ z
    return z @ bases[0].E[:, quad.point_index]


def endpoint_masses(breaks, sig_tiles, dt, corridor, n_modes: int, start: float,
                    convention: str = "survival") -> tuple[float, float]:
    """Endpoint masses (p0, p1) of the accrued-fraction law, Section 4.4.

    p1: whole-interval stay in the corridor (start inside); p0: survival in the exterior
    component of D minus the closed corridor (survival measure), or, for retained accrual,
    avoidance of the corridor until T or contractual exit (value one on the exit boundary).
    """
    assert convention in ("survival", "retained")
    breaks = np.asarray(breaks, float)
    sig_tiles = np.atleast_2d(np.asarray(sig_tiles, float))
    lo_c, hi_c = corridor
    if lo_c < start < hi_c:
        sel = (breaks[:-1] >= lo_c - 1e-12) & (breaks[1:] <= hi_c + 1e-12)
        sub = breaks[np.r_[sel, False] | np.r_[False, sel]]
        p1 = killed_value(sub, sig_tiles[:, sel], dt, n_modes, lambda s: np.ones_like(s), [start])[0]
        return 0.0, float(p1)
    if start in (lo_c, hi_c):
        return 0.0, 0.0
    lower = start < lo_c
    if lower:
        sel = breaks[1:] <= lo_c + 1e-12
        ell = lambda s: (lo_c - s) / (lo_c - breaks[0])
    else:
        sel = breaks[:-1] >= hi_c - 1e-12
        ell = lambda s: (s - hi_c) / (breaks[-1] - hi_c)
    sub = breaks[np.r_[sel, False] | np.r_[False, sel]]
    if convention == "survival":
        p0 = killed_value(sub, sig_tiles[:, sel], dt, n_modes, lambda s: np.ones_like(s), [start])[0]
    else:
        # u = ell + v, ell(exit boundary)=1, ell(corridor edge)=0 is linear (harmonic);
        # v has zero boundary values and terminal value 1 - ell.
        v = killed_value(sub, sig_tiles[:, sel], dt, n_modes, lambda s: 1.0 - ell(s), [start])[0]
        p0 = ell(start) + v
    return float(p0), 0.0
