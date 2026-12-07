"""Tests of the cosine inversion and the bucket vegas (Sections 4.3, 4.5)."""

from __future__ import annotations

import numpy as np
import pytest

from data.generate_synthetic import monthly_two_bucket_model
from src import config as cfg
from src.cosine import AccrualLaw
from src.pricing import price_laws
from src.vega import bucket_vega_laws


def _law(p0: float, p1: float, q: float, F: int) -> AccrualLaw:
    """Law with masses p0 at 0, p1 at 1 and a uniform density of total mass q on (0, 1)."""
    n = np.arange(F + 1)
    phi = p0 + (-1.0) ** n * p1 + q * (n == 0)
    return AccrualLaw(phi.astype(complex), p0, p1, 1.0, fit_endpoints=False)


def test_cosine_inversion_recovers_a_known_law_with_endpoint_masses() -> None:
    p0, p1, q = 0.1, 0.2, 0.7
    law = _law(p0, p1, q, 64)
    assert law.price_linear() == pytest.approx(p1 + q / 2, abs=1e-12)
    assert law.price_call(0.5) == pytest.approx(p1 * 0.5 + q * 0.125, abs=1e-12)
    assert law.price_digital(0.25) == pytest.approx(p1 + q * 0.75, abs=1e-12)
    assert law.cdf(0.4) == pytest.approx(p0 + q * 0.4, abs=1e-12)


def test_capped_coupon_equals_linear_minus_call() -> None:
    law = _law(0.0, 0.3, 0.5, 32)
    assert law.price_capped(0.6) == pytest.approx(law.price_linear() - law.price_call(0.6), abs=1e-12)


def test_analytic_bucket_vega_matches_central_difference_on_reduced_chain() -> None:
    breaks, sig, dt = monthly_two_bucket_model("LH", months=4)
    M, F, bump, k = 24, 64, 1e-3, 1
    base = price_laws(breaks, sig, dt, cfg.E1_CORRIDOR, M, F, [cfg.E1_S0])
    analytic = bucket_vega_laws(base["model"], np.pi * np.arange(F + 1), [k], cfg.E1_S0, cfg.T)[k]

    def price(f: float) -> tuple[float, float]:
        s = sig.copy()
        s[k] *= f
        law = price_laws(breaks, s, dt, cfg.E1_CORRIDOR, M, F, [cfg.E1_S0])["laws"][0]
        return law.price_call(0.5), law.price_digital(0.5)

    up, dn = price(1 + bump), price(1 - bump)
    assert analytic.price_call(0.5) == pytest.approx((up[0] - dn[0]) / (2 * bump), abs=1e-6)
    assert analytic.price_digital(0.5) == pytest.approx((up[1] - dn[1]) / (2 * bump), abs=1e-6)
    assert analytic.price_call(0.5) < 0 and analytic.price_digital(0.5) < 0
