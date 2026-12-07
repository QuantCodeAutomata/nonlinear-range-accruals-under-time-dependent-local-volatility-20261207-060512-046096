"""High-order reference for the single-bucket occupation transform (Appendix A, Table 4).

The transform of one bucket is Xi(xi) = (exp(dt (G + i xi 1_C)) 1)(S_*).  Reference values are obtained from a
Galerkin discretisation with continuous piecewise polynomials of high degree on the price layers.  The weak form
of G f = (1/2) sigma^2 f'' in the speed measure m(ds) = 2 ds / sigma^2 is  <G f, g>_m = -int f' g' ds, so
flux continuity (C^1 matching) is natural.  The solution is analytic on each layer, hence the error decays
exponentially with the degree; it does not use the eigenfunctions or edge functions of the method under test.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial import legendre as leg
from scipy.linalg import expm, solve


def _lagrange_tables(degree: int, nq: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gauss-Legendre rule on [-1, 1] and values/derivatives of the Lagrange basis on Gauss-Lobatto nodes."""
    # Gauss-Lobatto nodes: endpoints and the roots of P'_degree
    cd = np.zeros(degree + 1)
    cd[-1] = 1.0
    inner = leg.legroots(leg.legder(cd))
    nodes = np.concatenate([[-1.0], np.sort(inner), [1.0]])
    xq, wq = leg.leggauss(nq)
    vand_nodes = leg.legvander(nodes, degree)
    coef = np.linalg.inv(vand_nodes)  # columns: Legendre coefficients of each Lagrange function
    vq = leg.legvander(xq, degree) @ coef
    dvq = np.stack([leg.legval(xq, leg.legder(coef[:, j])) for j in range(degree + 1)], axis=1)
    return xq, wq, vq, dvq


def single_bucket_transform(breaks, sig, corridor, dt: float, xi: np.ndarray, start: float,
                            degree: int = 28) -> np.ndarray:
    """Xi(xi) of one bucket with tile volatilities ``sig`` from ``start``, by hp-Galerkin plus a dense exponential."""
    breaks = np.asarray(breaks, float)
    sig = np.asarray(sig, float)
    n_layers = len(sig)
    xq, wq, vq, dvq = _lagrange_tables(degree, degree + 2)
    ndof = n_layers * degree + 1
    M = np.zeros((ndof, ndof))
    K = np.zeros((ndof, ndof))
    Cc = np.zeros((ndof, ndof))
    b = np.zeros(ndof)
    start_row = None
    for i in range(n_layers):
        lo, hi = breaks[i], breaks[i + 1]
        h = hi - lo
        s = lo + (xq + 1) * h / 2
        w = wq * h / 2
        rho = 2.0 / sig[i] ** 2
        idx = slice(i * degree, i * degree + degree + 1)
        M[idx, idx] += (vq * (w * rho)[:, None]).T @ vq
        K[idx, idx] += (dvq * (2.0 / h) ** 2 * w[:, None]).T @ dvq
        inside = (s > corridor[0]) & (s < corridor[1])
        Cc[idx, idx] += (vq * (w * rho * inside)[:, None]).T @ vq
        b[idx] += vq.T @ (w * rho)
        if lo <= start <= hi and start_row is None:
            x0 = 2 * (start - lo) / h - 1
            cd = np.zeros(degree + 1)
            cd[-1] = 1.0
            nodes = np.concatenate([[-1.0], np.sort(leg.legroots(leg.legder(cd))), [1.0]])
            coef = np.linalg.inv(leg.legvander(nodes, degree))
            start_row = np.zeros(ndof)
            start_row[idx] = leg.legvander(np.array([x0]), degree)[0] @ coef
    keep = np.arange(1, ndof - 1)  # homogeneous Dirichlet conditions at the barriers
    Mk, Kk, Ck, bk = M[np.ix_(keep, keep)], K[np.ix_(keep, keep)], Cc[np.ix_(keep, keep)], b[keep]
    u0 = solve(Mk, bk, assume_a="pos")
    out = np.empty(len(xi), complex)
    for j, x in enumerate(xi):
        H = solve(Mk, -Kk + 1j * x * Ck, assume_a="gen")
        out[j] = start_row[keep] @ (expm(dt * H) @ u0)
    return out
