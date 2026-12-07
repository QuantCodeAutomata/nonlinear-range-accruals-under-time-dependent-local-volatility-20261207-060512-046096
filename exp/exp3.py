"""Matched-accuracy comparison: spectral method vs transformed-FD and augmented-state FD (Section 5.3, Table 3).

Run from the repository root: ``python -m exp.exp3``.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from data.generate_synthetic import surface_tiles
from src import config as cfg
from src.cosine import AccrualLaw
from src.fd_solvers import fd_augmented, fd_transformed
from src.paper_values import TABLE3_AFD, TABLE3_SPECTRAL, TABLE3_TFD
from src.pricing import price_laws
from src.reporting import save_table


def _errors(call: float, cdf: list[float], ref_call: float, ref_cdf: list[float]) -> tuple[float, float]:
    """Call error and maximal CDF error against the reference."""
    return abs(call - ref_call), float(np.max(np.abs(np.array(cdf) - np.array(ref_cdf))))


def _law_metrics(law: AccrualLaw) -> tuple[float, list[float]]:
    return law.price_call(cfg.E3_STRIKE), [law.cdf(a) for a in cfg.E3_CDF_POINTS]


def _twenty_payoffs_time(law: AccrualLaw) -> float:
    """Time to price E3_N_PAYOFFS further payoffs from a stored law."""
    strikes = np.linspace(0.05, 0.95, cfg.E3_N_PAYOFFS)
    t0 = time.perf_counter()
    for k in strikes:
        law.price_call(k)
    return time.perf_counter() - t0


def main() -> None:
    breaks, sig, dt = surface_tiles()
    corridor, start = cfg.E2_CORRIDOR, cfg.E3_START
    ref = price_laws(breaks, sig, dt, corridor, *cfg.E3_REFERENCE, [start])
    ref_call, ref_cdf = _law_metrics(ref["laws"][0])
    print(f"reference M,F={cfg.E3_REFERENCE}: call={ref_call:.8f}, time={ref['time']:.1f}s", flush=True)
    rows = []

    for (M, F), (pc, pd_, pt) in TABLE3_SPECTRAL.items():
        res = price_laws(breaks, sig, dt, corridor, M, F, [start])
        call, cdf = _law_metrics(res["laws"][0])
        ec, ed = _errors(call, cdf, ref_call, ref_cdf)
        rows.append({"method": "Spectral", "config": f"M={M}, F={F}", "call_error": ec, "cdf_error": ed,
                     "time_s": res["time"], "twenty_payoffs_s": _twenty_payoffs_time(res["laws"][0]),
                     "paper_call_error": pc, "paper_cdf_error": pd_, "paper_time_s": pt})
        print(rows[-1], flush=True)

    for (n, n_t, F), (pc, pd_, pt) in TABLE3_TFD.items():
        res = fd_transformed(breaks, sig, dt, corridor, start, n, n_t, F, cfg.E3_IMPLICIT_HALF_STEPS)
        call, cdf = _law_metrics(AccrualLaw(res["phi"], res["p0"], res["p1"], cfg.T))
        ec, ed = _errors(call, cdf, ref_call, ref_cdf)
        rows.append({"method": "Transformed FD", "config": f"n={n}, n_t={n_t}, F={F}", "call_error": ec,
                     "cdf_error": ed, "time_s": res["time"], "twenty_payoffs_s": float("nan"),
                     "paper_call_error": pc, "paper_cdf_error": pd_, "paper_time_s": pt})
        print(rows[-1], flush=True)

    afd = []
    for (n, n_t) in cfg.E3_AFD_CONFIGS:
        res = fd_augmented(breaks, sig, dt, corridor, start, n, n_t, [("call", cfg.E3_STRIKE)], list(cfg.E3_CDF_POINTS))
        afd.append(res)
        pc, pd_, pt = TABLE3_AFD[(n, n_t)]
        ec, ed = _errors(res["prices"][0], res["cdf"], ref_call, ref_cdf)
        # a further payoff requires a full re-run of the solver (cost of one run per payoff)
        rows.append({"method": "Augmented FD", "config": f"n={n}, n_t={n_t}", "call_error": ec, "cdf_error": ed,
                     "time_s": res["time"], "twenty_payoffs_s": cfg.E3_N_PAYOFFS * res["time"],
                     "paper_call_error": pc, "paper_cdf_error": pd_, "paper_time_s": pt})
        print(rows[-1], flush=True)
    call_x = 2 * afd[1]["prices"][0] - afd[0]["prices"][0]
    cdf_x = [2 * b - a for a, b in zip(afd[0]["cdf"], afd[1]["cdf"])]
    ec, ed = _errors(call_x, cdf_x, ref_call, ref_cdf)
    pc, pd_, pt = TABLE3_AFD["extrapolated"]
    rows.append({"method": "Augmented FD", "config": "Richardson extrapolation", "call_error": ec, "cdf_error": ed,
                 "time_s": afd[0]["time"] + afd[1]["time"],
                 "twenty_payoffs_s": cfg.E3_N_PAYOFFS * (afd[0]["time"] + afd[1]["time"]),
                 "paper_call_error": pc, "paper_cdf_error": pd_, "paper_time_s": pt})
    print(rows[-1], flush=True)
    save_table(pd.DataFrame(rows), "exp3_table3")

    # Fourier truncation error at M = 96 (Section 5.3): F = 512 -> 1024.
    a = price_laws(breaks, sig, dt, corridor, 96, 512, [start])["laws"][0]
    b = price_laws(breaks, sig, dt, corridor, 96, cfg.E3_FOURIER_CHECK_F, [start])["laws"][0]
    d_call = abs(a.price_call(cfg.E3_STRIKE) - b.price_call(cfg.E3_STRIKE))
    d_cdf = max(abs(a.cdf(x) - b.cdf(x)) for x in cfg.E3_CDF_POINTS)
    save_table(pd.DataFrame([{"call_change": d_call, "paper_call_change": 3.5e-8, "max_cdf_change": d_cdf,
                              "paper_max_cdf_change": 1.2e-7}]), "exp3_fourier_truncation")
    print(f"F 512->1024 at M=96: call {d_call:.2e}, cdf {d_cdf:.2e}")


if __name__ == "__main__":
    main()
