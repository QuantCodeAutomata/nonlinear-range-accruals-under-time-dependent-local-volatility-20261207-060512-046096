"""Validation of the finite-difference comparators against the spectral code (real code paths, no mocks)."""

from __future__ import annotations

import numpy as np
import pytest

from data.generate_synthetic import surface_tiles, two_bucket_model
from src.cosine import AccrualLaw
from src.fd_solvers import fd_augmented, fd_endpoint_masses, fd_grid, fd_transformed
from src.pricing import price_laws

CORRIDOR_2B, CORRIDOR_SURF, START, K_A = (95.0, 105.0), (93.5, 106.5), 100.0, 0.5


@pytest.fixture(scope="module")
def two_bucket():
    breaks, sig, dt = two_bucket_model("HL")
    return breaks, sig, dt, price_laws(breaks, sig, dt, CORRIDOR_2B, 48, 64, [START])


@pytest.fixture(scope="module")
def surface():
    breaks, sig, dt = surface_tiles()
    return breaks, sig, dt, price_laws(breaks, sig, dt, CORRIDOR_SURF, 48, 64, [START])


def test_grid_contains_breaks_and_start():
    breaks = np.array([80.0, 85.0, 89.5, 93.5, 97.0, 100.0, 120.0])
    for start in (100.0, 91.3):
        nodes = fd_grid(breaks, 100, start)
        assert np.all(np.diff(nodes) > 0)
        assert all(np.min(np.abs(nodes - x)) < 1e-12 for x in list(breaks) + [start])
        assert np.max(np.diff(nodes)) < 1.5 * 40.0 / 100


def test_transformed_matches_spectral_transform(two_bucket):
    breaks, sig, dt, ref = two_bucket
    res = fd_transformed(breaks, sig, dt, CORRIDOR_2B, START, 200, 400, 64)
    phi_ref = ref["phi"][:, 0]
    assert res["phi"].shape == (65,)
    assert abs(res["phi"][0].real - phi_ref[0].real) < 1e-4
    assert np.max(np.abs(res["phi"][:17] - phi_ref[:17])) < 1e-3
    assert abs(res["p1"] - ref["p1"][0]) < 1e-6 and res["p0"] == 0.0


def test_endpoint_masses_surface(surface):
    breaks, sig, dt, ref = surface
    p0, p1 = fd_endpoint_masses(breaks, sig, dt, CORRIDOR_SURF, START, 200, 400)
    assert p0 == 0.0 and abs(p1 - ref["p1"][0]) < 1e-4
    assert fd_endpoint_masses(breaks, sig, dt, CORRIDOR_SURF, 93.5, 200, 400) == (0.0, 0.0)
    ref_out = price_laws(breaks, sig, dt, CORRIDOR_SURF, 48, 8, [90.0])
    p0, p1 = fd_endpoint_masses(breaks, sig, dt, CORRIDOR_SURF, 90.0, 200, 400)
    assert p1 == 0.0 and abs(p0 - ref_out["p0"][0]) < 1e-4


def test_transformed_call_error_decreases_with_time_steps(surface):
    breaks, sig, dt, ref = surface
    exact = ref["laws"][0].price_call(K_A)
    errs = []
    for n_t in (96, 384):
        res = fd_transformed(breaks, sig, dt, CORRIDOR_SURF, START, 200, n_t, 64)
        errs.append(abs(AccrualLaw(res["phi"], res["p0"], res["p1"]).price_call(K_A) - exact))
    assert errs[1] < errs[0] and errs[1] < 2e-3


def test_augmented_call_matches_spectral_and_converges(surface):
    breaks, sig, dt, ref = surface
    exact = ref["laws"][0].price_call(K_A)
    errs = []
    for n_t in (96, 192):
        res = fd_augmented(breaks, sig, dt, CORRIDOR_SURF, START, 100, n_t, [("call", K_A)], [])
        errs.append(abs(res["prices"][0] - exact))
    assert errs[0] < 5e-3 and errs[1] < errs[0]


def test_augmented_payoffs_and_cdf(surface):
    breaks, sig, dt, ref = surface
    law = ref["laws"][0]
    res = fd_augmented(breaks, sig, dt, CORRIDOR_SURF, START, 100, 192,
                       [("call", K_A), ("digital", K_A), ("capped", 0.5)], [0.2, 0.6])
    assert abs(res["prices"][0] - law.price_call(K_A)) < 5e-3
    assert abs(res["prices"][1] - law.price_digital(K_A)) < 2e-2
    assert abs(res["prices"][2] - law.price_capped(0.5)) < 5e-3
    assert abs(res["cdf"][0] - law.cdf(0.2)) < 2e-2 and abs(res["cdf"][1] - law.cdf(0.6)) < 2e-2


def test_augmented_rejects_incompatible_step_count(surface):
    breaks, sig, dt, _ = surface
    with pytest.raises(ValueError):
        fd_augmented(breaks, sig, dt, CORRIDOR_SURF, START, 50, 100, [("call", K_A)], [])
