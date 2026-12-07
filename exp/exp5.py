"""Convergence, edge-function enrichment, residual bounds and identity checks (Section 5.4, Appendices A and D).

Run from the repository root: ``python -m exp.exp5``.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from data.generate_synthetic import single_bucket_model, surface_tiles
from src import config as cfg
from src.cosine import AccrualLaw
from src.paper_values import RESIDUAL_ENRICHED, RESIDUAL_PLAIN, TABLE4, TABLE5
from src.pricing import price_laws
from src.reference_fem import single_bucket_transform
from src.reporting import save_table
from src.residual_bound import h1_error, hnorm_error, residual_bound
from src.spectral import build_model, first_moment_galerkin, killed_value, transform_survival

REF_DEGREE = 40  # polynomial degree of the single-bucket reference solution
REF_DEGREE_CHECK = 28  # lower degree used to check the reference


def table4() -> pd.DataFrame:
    """Single bucket: error of Xi(xi) of the plain and enriched bases against a high-order reference (Table 4)."""
    breaks, sig, dt = single_bucket_model()
    xi = np.pi * np.array(cfg.E5_SINGLE_XI, float)
    args = (breaks, sig[0], cfg.E5_SINGLE_CORRIDOR, float(dt[0]), xi, cfg.E5_SINGLE_START)
    ref = single_bucket_transform(*args, REF_DEGREE)
    check = np.abs(single_bucket_transform(*args, REF_DEGREE_CHECK) - ref).max()
    print("reference self-consistency (degree 28 vs 40):", check, flush=True)
    rows = []
    for basis in ("plain", "enriched"):
        for M in cfg.E5_SINGLE_M:
            m = build_model(breaks, sig, dt, cfg.E5_SINGLE_CORRIDOR, M, starts=[cfg.E5_SINGLE_START],
                            use_edge=basis == "enriched")
            err = np.abs(transform_survival(m, xi)[:, 0] - ref)
            for x, e, p in zip(cfg.E5_SINGLE_XI, err, TABLE4[(basis, M)]):
                rows.append({"basis": basis, "M": M, "xi_over_pi": x, "error": e, "paper": p, "ratio": e / p,
                             "reference_check": check})
    return pd.DataFrame(rows)


def table5() -> pd.DataFrame:
    """Twelve-bucket surface: error of Xi(xi) against the enriched M = 192 solution (Table 5)."""
    breaks, sig, dt = surface_tiles()
    xi = np.pi * np.array(cfg.E5_SURF_XI, float)
    nq = cfg.E5_REF_M
    ref_model = build_model(breaks, sig, dt, cfg.E2_CORRIDOR, nq, starts=[cfg.E3_START], nq_modes=nq)
    ref = transform_survival(ref_model, xi)[:, 0]
    rows = []
    for basis, sizes in (("plain", cfg.E5_SURF_PLAIN_M), ("enriched", cfg.E5_SURF_ENRICHED_M)):
        for M in sizes:
            m = build_model(breaks, sig, dt, cfg.E2_CORRIDOR, M, starts=[cfg.E3_START],
                            use_edge=basis == "enriched", nq_modes=nq)
            err = np.abs(transform_survival(m, xi)[:, 0] - ref)
            for x, e, p in zip(cfg.E5_SURF_XI, err, TABLE5[(basis, M)]):
                rows.append({"basis": basis, "M": M, "xi_over_pi": x, "error": e, "paper": p, "ratio": e / p})
    return pd.DataFrame(rows)


def price_convergence() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Call changes in M at F = 512; Fourier-cutoff errors at M = 144 with/without endpoint terms; CDF diagnostics."""
    breaks, sig, dt = surface_tiles()
    calls = {}
    for M in cfg.E5_PRICE_M[:-1]:
        res = price_laws(breaks, sig, dt, cfg.E2_CORRIDOR, M, cfg.E5_PRICE_F, [cfg.E3_START])
        calls[M] = res["laws"][0].price_call(cfg.E3_STRIKE)
    m_big = cfg.E5_PRICE_M[-1]
    big = price_laws(breaks, sig, dt, cfg.E2_CORRIDOR, m_big, cfg.E5_FOURIER_REF_F, [cfg.E3_START])
    phi, p0, p1 = big["phi"][:, 0], big["p0"][0], big["p1"][0]

    def law_at(F: int, fit: bool) -> AccrualLaw:
        return AccrualLaw(phi[:F + 1], p0, p1, cfg.T, fit_endpoints=fit)

    calls[m_big] = law_at(cfg.E5_PRICE_F, True).price_call(cfg.E3_STRIKE)
    ms = list(cfg.E5_PRICE_M)
    paper_change = (1.2e-6, 7e-8, 3e-10)
    change = pd.DataFrame([{"from_M": a, "to_M": b, "call_change": abs(calls[b] - calls[a]), "paper": pc}
                           for a, b, pc in zip(ms[:-1], ms[1:], paper_change)])
    ref = law_at(cfg.E5_FOURIER_REF_F, True).price_call(cfg.E3_STRIKE)
    paper = {(128, True): 7.3e-7, (256, True): 1.5e-7, (128, False): 1.9e-5, (256, False): 6.6e-6}
    cut = pd.DataFrame([{"F": F, "endpoint_terms": fit,
                         "call_error": abs(law_at(F, fit).price_call(cfg.E3_STRIKE) - ref), "paper": paper[(F, fit)]}
                        for fit in (True, False) for F in cfg.E5_FOURIER_F])
    diag = []
    for M, F, pdec, pden in ((48, 128, 5e-7, -5e-4), (m_big, 512, 8e-8, -1e-4)):
        if M == m_big:
            law = law_at(F, True)
        else:
            law = price_laws(breaks, sig, dt, cfg.E2_CORRIDOR, M, F, [cfg.E3_START])["laws"][0]
        dec, dmin = law.cdf_diagnostics()
        diag.append({"M": M, "F": F, "largest_cdf_decrease": dec, "smallest_density": dmin,
                     "paper_decrease": pdec, "paper_density": pden})
    return change, pd.DataFrame(diag), cut


def residual_table() -> pd.DataFrame:
    """Residual bound of Section 4.2 against the speed-measure-norm error measured against M = 192 (M = 48)."""
    breaks, sig, dt = surface_tiles()
    nq = cfg.E5_REF_M
    ref = build_model(breaks, sig, dt, cfg.E2_CORRIDOR, nq, starts=[cfg.E3_START], nq_modes=nq)
    rows = []
    for basis, paper in (("enriched", RESIDUAL_ENRICHED), ("plain", RESIDUAL_PLAIN)):
        m = build_model(breaks, sig, dt, cfg.E2_CORRIDOR, cfg.E5_BOUND_M, starts=[cfg.E3_START],
                        use_edge=basis == "enriched", nq_modes=nq)
        for x, (pb, pe) in zip(cfg.E5_BOUND_XI, paper):
            b, e = residual_bound(m, np.pi * x), hnorm_error(m, ref, np.pi * x)
            rows.append({"basis": basis, "xi_over_pi": x, "bound": b, "paper_bound": pb, "h1_error": e,
                         "paper_h1_error": pe, "energy_norm_error": h1_error(m, ref, np.pi * x), "orders_of_magnitude": np.log10(b / e)})
    return pd.DataFrame(rows)


def identity_checks() -> pd.DataFrame:
    """Structural identities of Appendix D on the surface (M = 96, F = 512)."""
    breaks, sig, dt = surface_tiles()
    M, F, start = cfg.E1_M, cfg.E5_ID_F, cfg.E3_START
    xi = np.pi * np.arange(F + 1) / cfg.T
    sv = price_laws(breaks, sig, dt, cfg.E2_CORRIDOR, M, F, [start], "survival")
    rt = price_laws(breaks, sig, dt, cfg.E2_CORRIDOR, M, F, [start], "retained")
    surv_ref = float(killed_value(breaks, sig, dt, M, lambda s: np.ones_like(s), [start])[0])
    xi0 = sv["phi"][:, 0]
    sub = np.arange(0, F + 1, 32)
    m1 = build_model(breaks, sig, dt, cfg.E2_CORRIDOR, M, starts=[start])
    m2 = build_model(breaks, np.repeat(sig, 2, axis=0), np.repeat(dt / 2, 2), cfg.E2_CORRIDOR, M, starts=[start])
    mfull = build_model(breaks, sig, dt, (breaks[0], breaks[-1]), M, starts=[start])
    mempty = build_model(breaks, sig, dt, None, M, starts=[start], use_edge=False)
    rows = [
        ("Xi(0) minus survival probability from killed propagation", abs(xi0[0].real - surv_ref), 2e-14),
        ("splitting every bucket into two halves (max over 17 frequencies)",
         float(np.max(np.abs(transform_survival(m1, xi[sub]) - transform_survival(m2, xi[sub])))), 2e-15),
        ("C = D: Xi minus exp(i xi T) P(tau > T)",
         float(np.max(np.abs(transform_survival(mfull, xi[sub])[:, 0] - np.exp(1j * xi[sub] * cfg.T) * surv_ref))), 6e-15),
        ("empty corridor: Xi minus P(tau > T)",
         float(np.max(np.abs(transform_survival(mempty, xi[sub])[:, 0] - surv_ref))), np.nan),
        ("max over 513 frequencies of (|Xi| - Xi(0))^+ (must be 0)",
         float(np.max(np.maximum(np.abs(xi0) - xi0[0].real, 0.0))), 0.0),
        ("max over 513 frequencies of (|chi| - 1)^+ (must be 0)",
         float(np.max(np.maximum(np.abs(rt["phi"][:, 0]) - 1.0, 0.0))), 0.0),
    ]
    return pd.DataFrame(rows, columns=["check", "value", "paper_tolerance"])


def moment_checks() -> pd.DataFrame:
    """First moments of the inverted laws against the Galerkin moment recursion (Eq. D.1), Table 2 starts."""
    breaks, sig, dt = surface_tiles()
    res = price_laws(breaks, sig, dt, cfg.E2_CORRIDOR, cfg.E2_M, cfg.E2_F, list(cfg.E2_STARTS), "survival")
    gal = first_moment_galerkin(res["model"])
    rows = [{"start": s, "inverted": law.price_linear(), "galerkin": g, "abs_diff": abs(law.price_linear() - g),
             "paper_tolerance": 4e-7} for s, law, g in zip(cfg.E2_STARTS, res["laws"], gal)]
    return pd.DataFrame(rows)


def main() -> None:
    for name, fn in (("table4", table4), ("table5", table5), ("residual_bound", residual_table),
                     ("identity_checks", identity_checks), ("moment_checks", moment_checks)):
        t0 = time.perf_counter()
        df = fn()
        save_table(df, f"exp5_{name}")
        print(name, f"{time.perf_counter() - t0:.0f}s\n", df.to_string(), flush=True)
    change, diag, cut = price_convergence()
    save_table(change, "exp5_price_convergence")
    save_table(cut, "exp5_fourier_cutoff")
    save_table(diag, "exp5_cdf_diagnostics")
    print(change.to_string(), "\n", cut.to_string(), "\n", diag.to_string())


if __name__ == "__main__":
    main()
