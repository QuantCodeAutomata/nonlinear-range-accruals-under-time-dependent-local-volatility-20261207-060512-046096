"""Tests of the spectral occupation-transform pipeline on the two-bucket setting of Section 5.1 (reduced M, F)."""

from __future__ import annotations

import numpy as np
import pytest

from data.generate_synthetic import monthly_two_bucket_model, surface_tiles, two_bucket_model
from src import config as cfg
from src.layered_basis import layered_eigenvalues
from src.moment_check import exact_survival_series, semigroup_first_moment
from src.pricing import payoff_table, price_laws
from src.reporting import verdict
from src.spectral import build_model, endpoint_masses, first_moment_galerkin, transform_retained, transform_survival

M_SMALL, F_SMALL = 40, 128
SCHEDULES = ("HL", "LH", "constant")


@pytest.fixture(scope="module")
def laws() -> dict:
    out = {}
    for s in SCHEDULES:
        breaks, sig, dt = two_bucket_model(s)
        out[s] = price_laws(breaks, sig, dt, cfg.E1_CORRIDOR, M_SMALL, F_SMALL, [cfg.E1_S0])
    return out


def test_eigenvalues_of_uniform_volatility_are_dirichlet_sines() -> None:
    breaks = np.array([60.0, 95.0, 105.0, 140.0])
    sig = np.full(3, 20.0)
    mu = layered_eigenvalues(breaks, sig, 6)
    expected = 0.5 * 20.0**2 * (np.arange(1, 7) * np.pi / 80.0) ** 2
    np.testing.assert_allclose(mu, expected, rtol=1e-10)


def test_survival_probability_matches_exact_series_and_is_schedule_invariant(laws) -> None:
    exact = exact_survival_series(cfg.E1_BARRIERS, cfg.E1_BASE_VOL, 1.0, cfg.E1_S0)
    values = [laws[s]["survival"][0] for s in SCHEDULES]
    np.testing.assert_allclose(values, exact, atol=1e-8)
    assert max(values) - min(values) < 1e-8


def test_transform_at_zero_frequency_is_real_and_bounds_the_modulus(laws) -> None:
    model = laws["HL"]["model"]
    phi = transform_survival(model, np.pi * np.arange(F_SMALL + 1))[:, 0]
    assert abs(phi[0].imag) < 1e-12
    assert np.all(np.abs(phi) <= phi[0].real + 1e-12)


def test_retained_transform_is_bounded_by_one() -> None:
    breaks, sig, dt = two_bucket_model("LH")
    model = build_model(breaks, sig, dt, cfg.E1_CORRIDOR, M_SMALL, starts=[cfg.E1_S0])
    chi = transform_retained(model, np.pi * np.arange(33))[:, 0]
    assert np.all(np.abs(chi) <= 1.0 + 1e-10)
    assert chi[0].real == pytest.approx(1.0, abs=1e-8)


def test_volatility_ordering_changes_occupation_claims(laws) -> None:
    tab = {s: payoff_table(laws[s]["laws"][0], cfg.E1_STRIKE, cfg.E1_CAP) for s in SCHEDULES}
    assert tab["LH"]["call"] > 1.5 * tab["HL"]["call"]
    assert tab["LH"]["digital"] > 1.8 * tab["HL"]["digital"]
    assert tab["HL"]["expected_fraction"] < tab["constant"]["expected_fraction"] < tab["LH"]["expected_fraction"]


def test_expected_fraction_matches_galerkin_moment_and_semigroup_formula(laws) -> None:
    model = laws["LH"]["model"]
    galerkin = float(first_moment_galerkin(model)[0])
    eq44 = semigroup_first_moment(cfg.E1_BARRIERS, cfg.E1_CORRIDOR, cfg.E1_BASE_VOL, cfg.E1_A2["LH"],
                                  cfg.E1_BUCKET_LENGTHS, cfg.E1_S0, 400)
    assert galerkin == pytest.approx(eq44, abs=1e-6)
    assert laws["LH"]["laws"][0].price_linear() == pytest.approx(eq44, abs=1e-5)


def test_regression_table1_values_at_reduced_resolution(laws) -> None:
    law = laws["HL"]["laws"][0]
    assert law.price_call(0.5) == pytest.approx(0.029170, abs=2e-5)
    assert law.price_digital(0.5) == pytest.approx(0.194414, abs=2e-5)
    assert law.price_capped(0.5) == pytest.approx(0.253553, abs=2e-5)
    assert laws["HL"]["p1"][0] > 0.0 and laws["HL"]["p0"][0] == 0.0


def test_cdf_is_monotone_between_zero_and_survival(laws) -> None:
    law = laws["constant"]["laws"][0]
    cdf = np.array([law.cdf(a) for a in np.linspace(0.05, 0.95, 19)])
    assert np.all(np.diff(cdf) > -1e-5)
    assert cdf[0] >= -1e-5 and cdf[-1] <= laws["constant"]["survival"][0] + 1e-5


def test_splitting_buckets_does_not_change_the_prices(laws) -> None:
    breaks, sig, dt = monthly_two_bucket_model("HL")
    split = price_laws(breaks, sig, dt, cfg.E1_CORRIDOR, M_SMALL, F_SMALL, [cfg.E1_S0])["laws"][0]
    assert split.price_call(0.5) == pytest.approx(laws["HL"]["laws"][0].price_call(0.5), abs=1e-9)


def test_endpoint_masses_outside_and_at_corridor_edge() -> None:
    breaks, sig, dt = surface_tiles()
    corridor = (93.5, 106.5)
    assert endpoint_masses(breaks, sig, dt, corridor, 40, 93.5) == (0.0, 0.0)
    p0_f, p1_f = endpoint_masses(breaks, sig, dt, corridor, 40, 90.0, "survival")
    p0_r, p1_r = endpoint_masses(breaks, sig, dt, corridor, 40, 90.0, "retained")
    assert p1_f == p1_r == 0.0
    assert 0.0 < p0_f < p0_r < 1.0


def test_verdict_thresholds() -> None:
    assert verdict(1.05, 1.0) == "reproduced"
    assert verdict(1.3, 1.0) == "partially reproduced"
    assert verdict(2.0, 1.0) == "not reproduced"
