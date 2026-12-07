"""Finite-difference comparators of the spectral method (paper Section 5.3, Appendix C).

Public signatures
-----------------
fd_grid(breaks, n, start) -> ndarray of nodes (every breakpoint and ``start`` is a node)
fd_transformed(breaks, sig_tiles, dt, corridor, start, n, n_t, F, n_implicit_half=4)
    -> dict "phi" (complex, F+1 values of Xi(n pi / T), survival convention), "p0", "p1", "time" (whole call,
       seconds), "time_transform" (frequency march only), "n_nodes"
fd_endpoint_masses(breaks, sig_tiles, dt, corridor, start, n, n_t) -> (p0, p1)
fd_augmented(breaks, sig_tiles, dt, corridor, start, n, n_t, payoffs, cdf_points)
    -> dict "prices" (one per payoff), "cdf" (one per cdf point), "time", "n_nodes"

Spatial scheme (both solvers). With cell masses w_c = 2 h_c / sigma_c^2 (speed measure m(ds) = 2 ds / sigma^2) the
control volume of node j has mass M_j = (w_{j-1/2} + w_{j+1/2}) / 2 and the generator of 0.5 sigma^2 u_ss is the
speed-measure finite volume form
    (L u)_j = [ (u_{j+1} - u_j) / h_{j+1/2} - (u_j - u_{j-1}) / h_{j-1/2} ] / M_j .
Its flux is u_s (not 0.5 sigma^2 u_s), so u and u_s stay continuous at layer interfaces, which is the correct
interface condition of dS = sigma dW with piecewise constant sigma; the node on an interface is conservative.
The corridor weight of node j is c_j = (mass of its control volume inside the corridor) / M_j (speed measure of the
current bucket, hence bucket dependent); it is 1 / 0 inside / outside and fractional at corridor-edge nodes.
Dirichlet value 0 at the barriers.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.linalg import lapack
from threadpoolctl import threadpool_limits

threadpool_limits(1)


def fd_grid(breaks, n: int, start: float) -> np.ndarray:
    """Nodes on [breaks[0], breaks[-1]]: each layer split into max(1, round(len/h)) equal cells, h = width / n.

    ``start`` is inserted (splitting its cell) when it is not already a node.
    """
    breaks = np.asarray(breaks, float)
    h = (breaks[-1] - breaks[0]) / n
    parts = [breaks[:1]]
    for lo, hi in zip(breaks[:-1], breaks[1:]):
        parts.append(np.linspace(lo, hi, max(1, round((hi - lo) / h)) + 1)[1:])
    nodes = np.concatenate(parts)
    if breaks[0] <= start <= breaks[-1] and np.min(np.abs(nodes - start)) > 1e-9:
        nodes = np.insert(nodes, np.searchsorted(nodes, start), start)
    return nodes


def _step_counts(dt: np.ndarray, n_t: int) -> np.ndarray:
    """Steps per bucket proportional to dt (largest remainder, at least one per bucket)."""
    ideal = n_t * dt / np.sum(dt)
    counts = np.maximum(1, np.floor(ideal).astype(int))
    order = np.argsort(-(ideal - np.floor(ideal)))
    for k in order[: max(0, n_t - counts.sum())]:
        counts[k] += 1
    return counts


def _bucket_operator(nodes: np.ndarray, breaks: np.ndarray, sig_row: np.ndarray, corridor: tuple) -> tuple:
    """Interior-node generator (lower, upper, diagonal coefficients) and corridor weights c_j of one bucket."""
    h = np.diff(nodes)
    mid = 0.5 * (nodes[1:] + nodes[:-1])
    w = 2.0 * h / sig_row[np.searchsorted(breaks, mid) - 1] ** 2
    inside = ((mid > corridor[0]) & (mid < corridor[1])).astype(float)
    mass = 0.5 * (w[:-1] + w[1:])
    lo, up = 1.0 / (h[:-1] * mass), 1.0 / (h[1:] * mass)
    c = 0.5 * (w[:-1] * inside[:-1] + w[1:] * inside[1:]) / mass
    return lo, up, -(lo + up), c


def _march_transform(nodes, breaks, sig_tiles, dt, corridor, start_idx: int, n_t: int, xi: np.ndarray,
                     n_half: int) -> np.ndarray:
    """u(0, nodes[start_idx]) for every xi: u_t + 0.5 sigma^2 u_ss + i xi 1_C u = 0, u(T) = 1, u = 0 at the ends.

    Backward Crank-Nicolson per bucket with constant step; the first step of the march (at T) is replaced by
    ``n_half`` implicit Euler steps of length delta / n_half (Rannacher smoothing). One tridiagonal LAPACK
    factorisation per frequency, bucket and (scheme, step length), reused over all steps.
    """
    nf, counts = len(xi), _step_counts(dt, n_t)
    u = np.ones((nf, len(nodes) - 2), dtype=complex)
    first = True
    for k in range(len(dt) - 1, -1, -1):
        lo, up, dg, c = _bucket_operator(nodes, breaks, sig_tiles[k], corridor)
        diag = dg[None, :] + 1j * xi[:, None] * c[None, :]
        delta = dt[k] / counts[k]
        schedule = [(0.5, delta)] * counts[k]
        if first and n_half > 0:
            schedule = [(1.0, delta / n_half)] * n_half + schedule[1:]
        first = False
        facs: dict = {}
        for theta, step in schedule:
            if (theta, step) not in facs:
                facs[(theta, step)] = [lapack.zgttrf((-theta * step * lo[1:]).astype(complex),
                                                     1.0 - theta * step * diag[f],
                                                     (-theta * step * up[:-1]).astype(complex)) for f in range(nf)]
            if theta == 0.5:
                rhs = diag * u
                rhs[:, 1:] += lo[1:] * u[:, :-1]
                rhs[:, :-1] += up[:-1] * u[:, 1:]
                rhs *= 0.5 * step
                rhs += u
            else:
                rhs = u
            for f, (dl, d, du, du2, ipiv, _) in enumerate(facs[(theta, step)]):
                u[f] = lapack.zgttrs(dl, d, du, du2, ipiv, rhs[f])[0]
    return u[:, start_idx - 1]


def _node_index(nodes: np.ndarray, x: float) -> int:
    return int(np.argmin(np.abs(nodes - x)))


def fd_endpoint_masses(breaks, sig_tiles, dt, corridor, start: float, n: int, n_t: int) -> tuple[float, float]:
    """(p0, p1) of the survival convention by the Crank-Nicolson scheme with Rannacher start (terminal value 1).

    p1: stay in the corridor (killed at its edges) during [0, T], start inside; p0: stay in the exterior component
    of (breaks[0], breaks[-1]) minus the closed corridor that contains ``start`` (killed at the corridor edge and
    the barrier), start outside; start on a corridor edge gives (0, 0).
    """
    breaks, dt = np.asarray(breaks, float), np.asarray(dt, float)
    sig_tiles = np.atleast_2d(np.asarray(sig_tiles, float))
    nodes = fd_grid(breaks, n, start)
    lo_c, hi_c = corridor
    if start in (lo_c, hi_c):
        return 0.0, 0.0
    inside = lo_c < start < hi_c
    a, b = (lo_c, hi_c) if inside else ((breaks[0], lo_c) if start < lo_c else (hi_c, breaks[-1]))
    sub = nodes[(nodes >= a - 1e-9) & (nodes <= b + 1e-9)]
    val = _march_transform(sub, breaks, sig_tiles, dt, corridor, _node_index(sub, start), n_t, np.zeros(1), 4)
    return (0.0, float(val[0].real)) if inside else (float(val[0].real), 0.0)


def fd_transformed(breaks, sig_tiles, dt, corridor, start: float, n: int, n_t: int, F: int,
                   n_implicit_half: int = 4) -> dict:
    """Transformed-equation FD: Xi(n pi / T) = u(0, start), n = 0..F, plus endpoint masses p0, p1 (same n, n_t)."""
    t0 = time.perf_counter()
    breaks, dt = np.asarray(breaks, float), np.asarray(dt, float)
    sig_tiles = np.atleast_2d(np.asarray(sig_tiles, float))
    nodes = fd_grid(breaks, n, start)
    xi = np.pi * np.arange(F + 1) / np.sum(dt)
    phi = _march_transform(nodes, breaks, sig_tiles, dt, corridor, _node_index(nodes, start), n_t, xi,
                           n_implicit_half)
    t1 = time.perf_counter()
    p0, p1 = fd_endpoint_masses(breaks, sig_tiles, dt, corridor, start, n, n_t)
    return {"phi": phi, "p0": p0, "p1": p1, "time": time.perf_counter() - t0, "time_transform": t1 - t0,
            "n_nodes": len(nodes)}


def _terminal_payoff(kind: str, level: float, alpha: np.ndarray) -> np.ndarray:
    """Terminal value h(alpha) of the payoff kinds call, digital (1_{alpha > K}), capped (min(alpha, c)), cdf."""
    if kind == "call":
        return np.maximum(alpha - level, 0.0)
    if kind == "digital":
        return (alpha > level).astype(float)
    if kind == "capped":
        return np.minimum(alpha, level)
    if kind == "cdf":
        return (alpha <= level + 1e-12).astype(float)
    raise ValueError(f"unknown payoff kind {kind!r}")


def fd_augmented(breaks, sig_tiles, dt, corridor, start: float, n: int, n_t: int, payoffs: list,
                 cdf_points: list) -> dict:
    """Augmented-state FD for E[h(alpha) 1_{tau>T}], alpha = A_T / T, on the accrued-time grid a_j = j T / n_t.

    u(t, s, a) = E[h((a + A_{t->T}) / T) 1_{no exit} | S_t = s] is marched backward one step per delta = T / n_t.
    Each step is a Lie splitting: (1) transport in accrued time, v(s_j, a) = u(s_j, a + delta) in the corridor,
    v = u outside, and the corridor-weight mix c_j u(a + delta) + (1 - c_j) u(a) at corridor-edge nodes;
    (2) implicit Euler diffusion (I - delta L) u_new = v with zero Dirichlet values at the barriers.
    First order in delta and in the accrued-time spacing. All payoffs (``payoffs``: (kind, level) tuples with kind
    in call/digital/capped/cdf, plus ``cdf_points`` as cdf payoffs) are processed in one pass; columns of the
    state are ordered (accrued index, payoff). Bucket lengths must be multiples of T / n_t.
    """
    t0 = time.perf_counter()
    breaks, dt = np.asarray(breaks, float), np.asarray(dt, float)
    sig_tiles = np.atleast_2d(np.asarray(sig_tiles, float))
    T = float(np.sum(dt))
    ratio = dt * n_t / T
    counts = np.round(ratio).astype(int)
    if np.any(np.abs(ratio - counts) > 1e-6) or np.any(counts < 1) or counts.sum() != n_t:
        raise ValueError("bucket lengths must be multiples of T / n_t")
    allp = [tuple(p) for p in payoffs] + [("cdf", x) for x in cdf_points]
    P = len(allp)
    nodes = fd_grid(breaks, n, start)
    ni, delta = len(nodes) - 2, T / n_t
    alpha = np.arange(n_t + 1) / n_t
    term = np.column_stack([_terminal_payoff(kind, lvl, alpha) for kind, lvl in allp])
    U = np.asfortranarray(np.repeat(term.reshape(1, -1), ni, axis=0))
    step = n_t
    for k in range(len(dt) - 1, -1, -1):
        lo, up, dg, c = _bucket_operator(nodes, breaks, sig_tiles[k], corridor)
        dl, d, du, du2, ipiv, _ = lapack.dgttrf(-delta * lo[1:], 1.0 - delta * dg, -delta * up[:-1])
        for _ in range(counts[k]):
            step -= 1
            ncol = (step + 1) * P
            cur = U[:, :ncol]
            v = np.asfortranarray(cur + c[:, None] * (U[:, P:ncol + P] - cur))
            U[:, :ncol] = lapack.dgttrs(dl, d, du, du2, ipiv, v)[0]
    vals = U[_node_index(nodes, start) - 1, :P]
    return {"prices": [float(x) for x in vals[:len(payoffs)]], "cdf": [float(x) for x in vals[len(payoffs):]],
            "time": time.perf_counter() - t0, "n_nodes": len(nodes)}
