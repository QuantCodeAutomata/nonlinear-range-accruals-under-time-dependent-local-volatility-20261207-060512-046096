"""Synthetic model inputs of the experiments: tiled local-volatility specifications (paper Section 5)."""

from __future__ import annotations

import numpy as np

from src import config as cfg


def two_bucket_model(schedule: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Breakpoints, tile volatilities (2, 3) and bucket lengths of the Section 5.1 schedules HL / LH / constant."""
    a2 = cfg.E1_A2[schedule]
    breaks = np.array([cfg.E1_BARRIERS[0], cfg.E1_CORRIDOR[0], cfg.E1_CORRIDOR[1], cfg.E1_BARRIERS[1]])
    sig = np.array([[cfg.E1_BASE_VOL * np.sqrt(a)] * 3 for a in a2])
    return breaks, sig, np.array(cfg.E1_BUCKET_LENGTHS)


def monthly_two_bucket_model(schedule: str, months: int = cfg.E6_MONTHS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-bucket schedule split into ``months`` identical buckets (Section 5.4)."""
    breaks, sig, dt = two_bucket_model(schedule)
    half = months // 2
    return breaks, np.vstack([np.tile(sig[0], (half, 1)), np.tile(sig[1], (months - half, 1))]), np.full(months, cfg.T / months)


def surface_tiles(edges: np.ndarray | None = None, n_buckets: int = cfg.SURF_BUCKETS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Breakpoints, tile volatilities (K, N) and bucket lengths of the surface Eq. (45).

    ``edges`` are bucket edges in years (default: ``n_buckets`` equal buckets); the surface is evaluated
    at theta_k = bucket midpoint / T, which is (k - 1/2)/K for equal buckets.
    """
    if edges is None:
        edges = np.linspace(0.0, cfg.T, n_buckets + 1)
    edges = np.asarray(edges, float)
    theta = 0.5 * (edges[1:] + edges[:-1]) / cfg.T
    base = np.array(cfg.SURF_BASE_VOLS)
    i = np.arange(1, len(base) + 1)
    sig = (base[None, :] * (cfg.SURF_LEVEL_INTERCEPT - cfg.SURF_LEVEL_SLOPE * theta[:, None])
           + cfg.SURF_SKEW_COEFF * (theta[:, None] - 0.5) * (i[None, :] - cfg.SURF_SKEW_CENTER) / cfg.SURF_SKEW_SCALE)
    assert np.all(sig > 0)
    return np.array(cfg.SURF_BREAKS), sig, np.diff(edges)


def single_bucket_model() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One bucket with the base layer volatilities held fixed (Appendix A, Table 4)."""
    return np.array(cfg.SURF_BREAKS), np.array([cfg.SURF_BASE_VOLS]), np.array([cfg.T])


def stress_model(variant: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]:
    """Breakpoints, tiles, bucket lengths and corridor of a Table 8 stress variant."""
    corridor = cfg.E2_CORRIDOR
    if variant == "narrow_corridor":
        breaks, sig, dt = surface_tiles()
        corridor = cfg.E7_NARROW_CORRIDOR
    elif variant == "high_contrast":
        breaks, sig, dt = surface_tiles()
        mult = np.where(np.arange(sig.shape[1]) % 2 == 0, cfg.E7_CONTRAST[0], cfg.E7_CONTRAST[1])
        sig = sig * mult[None, :]
    elif variant == "one_day_first_bucket":
        edges = np.concatenate([[0.0], cfg.E7_FIRST_BUCKET + (cfg.T - cfg.E7_FIRST_BUCKET) * np.arange(0, cfg.SURF_BUCKETS - 1 + 1) / (cfg.SURF_BUCKETS - 1)])
        breaks, sig, dt = surface_tiles(edges)
    elif variant == "unequal_buckets":
        breaks, sig, dt = surface_tiles(np.array(cfg.E7_UNEQUAL_EDGES) * cfg.T)
    else:
        raise ValueError(variant)
    return breaks, sig, dt, corridor
