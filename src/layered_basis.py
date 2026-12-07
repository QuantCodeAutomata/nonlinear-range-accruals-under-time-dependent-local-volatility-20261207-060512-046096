"""Layered-diffusion eigenbasis with edge functions (paper Sections 2, 4, Appendix A).

For a bucket with piecewise-constant volatility ``sig[i]`` on the layers delimited
by ``breaks``, the generator is G f = (1/2) sig^2 f'' with Dirichlet conditions at
the barriers and C^1 matching at interior breakpoints.  It is self-adjoint in
L^2(D, rho ds), rho = 2 / sig^2 (speed measure).  The trial space consists of the
first M eigenfunctions plus the six edge functions of Eq. (16).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np
from numpy.polynomial import legendre
from scipy.linalg import cholesky, solve_triangular

EDGE_POWERS = (0, 1, 2)


def _angle_at_upper_barrier(mu: np.ndarray, lens: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Total Pruefer angle of the shooting solution f(B-)=0, f'(B-)>0 at B+.

    The angle theta(mu) is continuous and increasing in mu; f(B+) = 0 exactly when
    theta = n*pi, so the n-th Dirichlet eigenvalue solves theta(mu) = n*pi.
    The state (f, f'/omega) = r (sin theta, cos theta) rotates by omega*L within a
    layer and is rescaled by sqrt(rho_i/rho_{i+1}) in the second component across
    an interface (f and f' continuous).
    """
    theta = np.zeros_like(mu)
    n_layers = len(lens)
    for i in range(n_layers):
        theta = theta + np.sqrt(mu * rho[i]) * lens[i]
        if i < n_layers - 1:
            s = np.sqrt(rho[i] / rho[i + 1])
            k = np.floor(theta / np.pi)
            r = theta - k * np.pi
            r_new = np.arctan2(np.sin(r), s * np.cos(r))
            theta = k * np.pi + r_new
    return theta


def layered_eigenvalues(breaks: np.ndarray, sig: np.ndarray, n_modes: int) -> np.ndarray:
    """First ``n_modes`` eigenvalues mu_n (G e_n = -mu_n e_n) by vectorised bisection."""
    lens = np.diff(breaks)
    rho = 2.0 / np.asarray(sig, float) ** 2
    targets = np.pi * np.arange(1, n_modes + 1)
    weyl = (targets / np.sum(np.sqrt(rho) * lens)) ** 2
    lo = np.zeros(n_modes)
    hi = 4.0 * weyl + 1.0
    for _ in range(60):
        below = _angle_at_upper_barrier(hi, lens, rho) < targets
        if not below.any():
            break
        lo = np.where(below, hi, lo)
        hi = np.where(below, 2.0 * hi, hi)
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        below = _angle_at_upper_barrier(mid, lens, rho) < targets
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5 * (lo + hi)


@dataclass
class Quadrature:
    """Composite Gauss-Legendre rule: ``nq[i]`` nodes on layer i."""

    x: np.ndarray       # nodes (all layers concatenated)
    w: np.ndarray       # weights for ds
    layer: np.ndarray   # layer index of each node
    slices: list        # slice of each layer in the node arrays
    point_index: np.ndarray  # node indices of the extra zero-weight points


def make_quadrature(breaks: np.ndarray, nq: np.ndarray, points: tuple = ()) -> Quadrature:
    """Composite Gauss-Legendre rule; ``points`` are extra zero-weight nodes (e.g. the spot).

    Zero-weight nodes pass through exactly the same arithmetic as the quadrature nodes, so
    basis values at these points are consistent with the stored nodal values.  Their
    indices are stored in ``Quadrature.point_index`` in the order given.
    """
    xs, ws, ls, sl = [], [], [], []
    point_index = [0] * len(points)
    start = 0
    for i in range(len(breaks) - 1):
        z, wz = legendre.leggauss(int(nq[i]))
        a, b = breaks[i], breaks[i + 1]
        x_i, w_i = 0.5 * (b - a) * z + 0.5 * (a + b), 0.5 * (b - a) * wz
        last = i == len(breaks) - 2
        for j, pt in enumerate(points):
            if a <= pt < b or (last and pt == b):
                point_index[j] = start + len(x_i)
                x_i, w_i = np.append(x_i, pt), np.append(w_i, 0.0)
        xs.append(x_i)
        ws.append(w_i)
        ls.append(np.full(len(x_i), i))
        sl.append(slice(start, start + len(x_i)))
        start += len(x_i)
    return Quadrature(np.concatenate(xs), np.concatenate(ws), np.concatenate(ls), sl,
                      np.array(point_index, dtype=int))


def default_quadrature_sizes(breaks: np.ndarray, sig_list: list, n_modes: int, extra: int = 40) -> np.ndarray:
    """Nodes per layer so that products of eigenfunctions of two buckets are integrated to rounding."""
    lens = np.diff(breaks)
    nq = np.zeros(len(lens), dtype=int)
    for sig in sig_list:
        mu_max = layered_eigenvalues(breaks, sig, n_modes)[-1]
        omega = np.sqrt(mu_max * 2.0 / np.asarray(sig, float) ** 2)
        nq = np.maximum(nq, np.ceil(omega * lens / 1.0).astype(int) + extra)
    return nq


@dataclass
class BucketBasis:
    """Spectral data of one bucket: eigenmodes, edge functions, nodal values and matrices."""

    breaks: np.ndarray
    sig: np.ndarray
    corridor: tuple | None
    n_modes: int
    quad: Quadrature
    mu: np.ndarray
    omega: np.ndarray          # (M, N) layer wave numbers
    coefA: np.ndarray          # (M, N) normalised f at layer start
    coefB: np.ndarray          # (M, N) normalised f' at layer start
    poly: np.ndarray           # (E, N, 5) edge polynomial coefficients in the local coordinate
    Pi: np.ndarray             # (M, E) projections removed from the edge functions
    T: np.ndarray              # (E, E) triangular factor: orthonormal edge = (chi - e.Pi) @ T
    rho_nodes: np.ndarray
    in_corridor: np.ndarray    # bool per node
    E: np.ndarray              # (Mbar, Nq) basis values at nodes
    dE: np.ndarray             # (Mbar, Nq) basis derivatives at nodes
    Lam: np.ndarray            # (Mbar, Mbar) energy matrix
    gram_defect: float
    ops: list                  # (Q, S) steps of the edge orthogonalisation, replayed for point values

    @property
    def n_edge(self) -> int:
        return self.poly.shape[0]

    @property
    def mbar(self) -> int:
        return self.n_modes + self.n_edge

    def weight(self) -> np.ndarray:
        """Speed-measure weights w * rho at the nodes."""
        return self.quad.w * self.rho_nodes

    def inner(self, f_nodes: np.ndarray) -> np.ndarray:
        """Coefficients <f, e_m>_{H} of a function given at the nodes."""
        return self.E @ (self.weight() * f_nodes)

    def corridor_matrix(self) -> np.ndarray:
        wc = self.weight() * self.in_corridor
        return (self.E * wc) @ self.E.T

    def corridor_vector(self) -> np.ndarray:
        return self.E @ (self.weight() * self.in_corridor)

    def eval_basis(self, s: float, deriv: bool = False) -> np.ndarray:
        """Values (or derivatives) of all Mbar basis functions at the point s."""
        i = int(np.clip(np.searchsorted(self.breaks, s, side="right") - 1, 0, len(self.sig) - 1))
        t = s - self.breaks[i]
        eig = self._eig_all(s, deriv)
        if self.n_edge == 0:
            return eig
        c = self.poly[:, i, :]
        if deriv:
            chi = sum(k * c[:, k] * t ** (k - 1) for k in range(1, c.shape[1]))
        else:
            chi = sum(c[:, k] * t ** k for k in range(c.shape[1]))
        edge = chi
        for Q, S in self.ops:  # same arithmetic as the nodal construction
            edge = edge - eig @ Q
            edge = edge @ S
        return np.concatenate([eig, edge])

    def _eig_all(self, s: float, deriv: bool) -> np.ndarray:
        i = int(np.clip(np.searchsorted(self.breaks, s, side="right") - 1, 0, len(self.sig) - 1))
        t = s - self.breaks[i]
        om = self.omega[:, i]
        if deriv:
            return -self.coefA[:, i] * om * np.sin(om * t) + self.coefB[:, i] * np.cos(om * t)
        return self.coefA[:, i] * np.cos(om * t) + self.coefB[:, i] / om * np.sin(om * t)


def _eigen_layer_coefficients(breaks, sig, mu):
    """Layer-start values (f, f') of the unnormalised shooting solutions and wave numbers."""
    lens = np.diff(breaks)
    rho = 2.0 / sig**2
    n_layers = len(lens)
    om = np.sqrt(mu[:, None] * rho[None, :])
    A = np.zeros((len(mu), n_layers))
    Bp = np.zeros((len(mu), n_layers))
    f = np.zeros(len(mu))
    g = np.ones(len(mu))
    for i in range(n_layers):
        A[:, i], Bp[:, i] = f, g
        c, s = np.cos(om[:, i] * lens[i]), np.sin(om[:, i] * lens[i])
        f, g = f * c + g / om[:, i] * s, -f * om[:, i] * s + g * c
    return om, A, Bp


def _eigen_nodes(om, A, Bp, quad: Quadrature, breaks):
    """Eigenfunction values and derivatives at the quadrature nodes."""
    nq = len(quad.x)
    F = np.empty((om.shape[0], nq))
    dF = np.empty_like(F)
    for i, sl in enumerate(quad.slices):
        t = quad.x[sl] - breaks[i]
        arg = om[:, i, None] * t[None, :]
        c, s = np.cos(arg), np.sin(arg)
        F[:, sl] = A[:, i, None] * c + (Bp[:, i] / om[:, i])[:, None] * s
        dF[:, sl] = -A[:, i, None] * om[:, i, None] * s + Bp[:, i, None] * c
    return F, dF


def _edge_polynomials(breaks, sig, corridor, y_edges):
    """Coefficients (local coordinate t = s - Y_{i-1}) of chi_{c,p} = -G^{-1} psi_{c,p} (Appendix A)."""
    n_layers = len(sig)
    width = corridor[1] - corridor[0]
    ltot = breaks[-1] - breaks[0]
    polys = []
    for y in y_edges:
        for p in EDGE_POWERS:
            c = np.zeros((n_layers, p + 3))
            val, slope = 0.0, 0.0
            for i in range(n_layers):
                lo, hi = breaks[i], breaks[i + 1]
                c[i, 0], c[i, 1] = val, slope
                if lo >= y - 1e-12:
                    d = lo - y
                    for q in range(p + 1):
                        psi_q = _binom(p, q) * d ** (p - q) / width**p
                        c[i, q + 2] += -(2.0 / sig[i] ** 2) * psi_q / ((q + 1) * (q + 2))
                L = hi - lo
                val = sum(c[i, k] * L**k for k in range(c.shape[1]))
                slope = sum(k * c[i, k] * L ** (k - 1) for k in range(1, c.shape[1]))
            # add a multiple of (s - B-) so that chi(B+) = 0
            for i in range(n_layers):
                c[i, 0] -= val * (breaks[i] - breaks[0]) / ltot
                c[i, 1] -= val / ltot
            polys.append(np.pad(c, ((0, 0), (0, 5 - c.shape[1]))))
    return np.array(polys)


def _binom(n: int, k: int) -> float:
    return float(comb(n, k))


def _poly_nodes(poly, quad: Quadrature, breaks):
    """Values and derivatives of the edge polynomials at the nodes."""
    E_, nq = poly.shape[0], len(quad.x)
    V = np.empty((E_, nq))
    dV = np.empty((E_, nq))
    for i, sl in enumerate(quad.slices):
        t = quad.x[sl] - breaks[i]
        c = poly[:, i, :]
        V[:, sl] = sum(c[:, k, None] * t[None, :] ** k for k in range(c.shape[1]))
        dV[:, sl] = sum(k * c[:, k, None] * t[None, :] ** (k - 1) for k in range(1, c.shape[1]))
    return V, dV


def build_bucket_basis(
    breaks: np.ndarray,
    sig: np.ndarray,
    corridor: tuple | None,
    n_modes: int,
    quad: Quadrature,
    use_edge: bool = True,
) -> BucketBasis:
    """Assemble eigenmodes, edge functions, nodal values and energy matrix of one bucket."""
    breaks = np.asarray(breaks, float)
    sig = np.asarray(sig, float)
    rho = 2.0 / sig**2
    mu = layered_eigenvalues(breaks, sig, n_modes)
    om, A, Bp = _eigen_layer_coefficients(breaks, sig, mu)
    F, dF = _eigen_nodes(om, A, Bp, quad, breaks)
    rho_nodes = rho[quad.layer]
    wr = quad.w * rho_nodes
    norms = np.sqrt((F**2) @ wr)
    F, dF = F / norms[:, None], dF / norms[:, None]
    A, Bp = A / norms[:, None], Bp / norms[:, None]
    in_corr = np.zeros(len(quad.x), bool)
    y_edges = []
    if corridor is not None:
        in_corr = (quad.x > corridor[0]) & (quad.x < corridor[1])
        y_edges = [y for y in corridor if breaks[0] + 1e-12 < y < breaks[-1] - 1e-12]
    if not use_edge:
        y_edges = []
    if y_edges:
        poly = _edge_polynomials(breaks, sig, corridor, y_edges)
        chi, dchi = _poly_nodes(poly, quad, breaks)
        width = corridor[1] - corridor[0]
        # Y = chi @ Tm - Pm^T-projection of eigenfunctions: pi_n = <psi, e_n>/mu_n = <chi, e_n> is
        # evaluated from the stored nodal values and subtracted node by node, so that the small
        # remnant is not lost to cancellation; Cholesky orthonormalisation is repeated because the
        # remnants are nearly collinear.
        dim = len(y_edges) * len(EDGE_POWERS)
        Tm = np.eye(dim)
        Pm = np.zeros((n_modes, dim))
        Y, dY = chi.copy(), dchi.copy()
        ops = []
        for it in range(4):
            Q = F @ (wr[:, None] * Y.T)
            Pm += Q
            Y = Y - Q.T @ F
            dY = dY - Q.T @ dF
            Lc = cholesky((Y * wr) @ Y.T, lower=True)
            S = solve_triangular(Lc, np.eye(dim), lower=True).T
            Tm, Pm = Tm @ S, Pm @ S
            Y, dY = S.T @ Y, S.T @ dY
            ops.append((Q, S))
        T, Pi = Tm, Pm
        gram_defect = float(np.max(np.abs((Y * wr) @ Y.T - np.eye(dim))))
        E = np.vstack([F, Y])
        dE = np.vstack([dF, dY])
        Lam = np.zeros((E.shape[0], E.shape[0]))
        Lam[:n_modes, :n_modes] = np.diag(mu)
        Lam[n_modes:, n_modes:] = (dY * quad.w) @ dY.T
    else:
        ops = []
        poly = np.zeros((0, len(sig), 5))
        Pi = np.zeros((n_modes, 0))
        T = np.zeros((0, 0))
        E, dE = F, dF
        Lam = np.diag(mu)
        gram_defect = 0.0
    return BucketBasis(breaks, sig, corridor, n_modes, quad, mu, om, A, Bp, poly, Pi, T,
                       rho_nodes, in_corr, E, dE, Lam, gram_defect, ops)
