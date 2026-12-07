"""Shared pricing pipeline: spectral transform -> endpoint masses -> cosine inversion (paper Sections 3-4).

Public signatures
-----------------
price_laws(breaks, sig_tiles, dt, corridor, M, F, starts, convention="survival", use_edge=True,
           fit_endpoints=True) -> dict with keys "laws" (list of AccrualLaw per start), "p0", "p1" (lists),
           "survival" (list, Re Xi(0)), "model", "phi" (complex array (F+1, n_starts)), "time" (seconds)
payoff_table(law, strike, cap) -> dict with keys "call", "digital", "capped", "expected_fraction"
"""

from __future__ import annotations

import time

import numpy as np

from src import config as cfg
from src.cosine import AccrualLaw
from src.spectral import (build_model, endpoint_masses, transform_retained, transform_survival)


def price_laws(breaks, sig_tiles, dt, corridor, M: int, F: int, starts, convention: str = "survival",
               use_edge: bool = True, fit_endpoints: bool = True) -> dict:
    """Accrued-fraction laws from every starting point for one payment convention."""
    assert convention in ("survival", "retained")
    t0 = time.perf_counter()
    starts = list(np.atleast_1d(starts).astype(float))
    model = build_model(breaks, sig_tiles, dt, corridor, M, starts=starts, use_edge=use_edge)
    xi = np.pi * np.arange(F + 1) / cfg.T
    phi = transform_survival(model, xi) if convention == "survival" else transform_retained(model, xi)
    masses = [endpoint_masses(breaks, sig_tiles, dt, corridor, M, s, convention) for s in starts]
    laws = [AccrualLaw(phi[:, j], masses[j][0], masses[j][1], cfg.T, fit_endpoints=fit_endpoints)
            for j in range(len(starts))]
    return {"laws": laws, "p0": [m[0] for m in masses], "p1": [m[1] for m in masses],
            "survival": [float(phi[0, j].real) for j in range(len(starts))], "model": model, "phi": phi,
            "time": time.perf_counter() - t0}


def payoff_table(law: AccrualLaw, strike: float, cap: float) -> dict:
    """Prices of the Eq. (4) payoffs and the expected accrued fraction (r = 0)."""
    return {"call": law.price_call(strike), "digital": law.price_digital(strike),
            "capped": law.price_capped(cap), "expected_fraction": law.price_linear()}
