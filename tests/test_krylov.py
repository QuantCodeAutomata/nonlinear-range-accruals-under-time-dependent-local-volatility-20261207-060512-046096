"""Tests of the Krylov (Arnoldi) bucket-exponential approximation, src/krylov.py."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.linalg import expm

from data.generate_synthetic import surface_tiles
from src.krylov import (arnoldi_expm_action, retained_norm_factor, starting_dimension,
                        transform_survival_krylov, _estimate)
from src.spectral import build_model, transform_survival


def _random_dissipative(rng: np.random.Generator, n: int, xi: float, dmax: float) -> np.ndarray:
    """H = -D + i xi C with D symmetric positive semi-definite and C symmetric, spectrum in (0, 1)."""
    A = rng.standard_normal((n, n))
    D = A @ A.T
    D *= dmax / np.linalg.eigvalsh(D).max()
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    C = (Q * rng.uniform(0.01, 0.99, n)) @ Q.T
    return -D + 1j * xi * C


def test_arnoldi_matches_expm_and_estimate_bounds_error() -> None:
    rng = np.random.default_rng(1)
    n, tol = 20, 1e-12
    n_bounded = 0
    for _ in range(50):
        xi = rng.uniform(0.0, 300.0)
        dt = rng.uniform(0.01, 0.5)
        H = _random_dissipative(rng, n, xi, rng.uniform(5.0, 400.0))
        v = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        y, m, ok = arnoldi_expm_action(lambda x: H @ x, v, dt, tol, m_start=4, m_max=n)
        ref = expm(dt * H) @ v
        err = np.linalg.norm(y - ref)
        assert ok
        assert err <= 1e-10 * np.linalg.norm(v)
        assert 4 <= m <= n
        if m < n:
            # Eq. (B.1) estimate at the final dimension must dominate the true error
            n_bounded += 1
            V = [v / np.linalg.norm(v)]
            Hm = np.zeros((m + 1, m), complex)
            for j in range(m):
                w = H @ V[j]
                for _ in range(2):
                    for i, q in enumerate(V):
                        c = np.vdot(q, w)
                        Hm[i, j] += c
                        w = w - c * q
                Hm[j + 1, j] = np.linalg.norm(w)
                V.append(w / Hm[j + 1, j])
            est, _ = _estimate(Hm[:m, :m], Hm[m, m - 1].real, dt, 16)
            if err > 1e-14 * np.linalg.norm(v):
                assert est * np.linalg.norm(v) >= err
    assert n_bounded > 0


def test_non_convergence_flag() -> None:
    rng = np.random.default_rng(2)
    H = _random_dissipative(rng, 20, 50.0, 400.0)
    v = rng.standard_normal(20) + 0j
    y, m, ok = arnoldi_expm_action(lambda x: H @ x, v, 0.5, 1e-12, m_start=2, m_max=5)
    assert m == 5 and not ok


@pytest.fixture(scope="module")
def small_model():
    breaks, sig, dt = surface_tiles(n_buckets=4)
    return build_model(breaks, sig, dt, (93.5, 106.5), 12, starts=[100.0])


def test_full_dimension_equals_dense(small_model) -> None:
    xi = np.pi * np.arange(0, 6)
    mbar = small_model.bases[-1].mbar
    res = transform_survival_krylov(small_model, xi, tol=1e-30, m_max=mbar)
    assert np.all(res["dims"] <= mbar)
    assert np.max(np.abs(res["phi"] - transform_survival(small_model, xi))) < 1e-10


def test_krylov_matches_dense_small_model(small_model) -> None:
    xi = np.pi * np.arange(0, 17)
    res = transform_survival_krylov(small_model, xi)
    dense = transform_survival(small_model, xi)
    assert res["phi"].shape == dense.shape
    assert np.max(np.abs(res["phi"] - dense)) < 1e-10
    assert res["dims"].shape == (len(xi), small_model.n_buckets)
    assert res["not_converged"] == 0
    assert res["mean_dim"] == pytest.approx(res["dims"].mean())
    assert res["time"] > 0


def test_starting_dimension_value() -> None:
    expected = math.ceil(0.75 * math.sqrt(1000.0 * 0.1 * math.log(1e12)))
    assert starting_dimension(1000.0, 0.1) == expected == 40
    assert starting_dimension(0.0, 0.1) == 2


def test_retained_norm_factor() -> None:
    c = np.array([3.0, 4.0])
    assert retained_norm_factor(0.0, 1.0, c) == pytest.approx(math.sqrt(2.0))
    assert retained_norm_factor(2.0, 0.5, c) == pytest.approx(math.sqrt(2.0 + 25.0))
