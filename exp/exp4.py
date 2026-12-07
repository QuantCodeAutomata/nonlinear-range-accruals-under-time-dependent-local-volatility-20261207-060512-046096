"""Krylov approximation of the bucket exponentials vs dense matrix exponentials (Appendix B, Table 6).

Run from the repository root: ``python -m exp.exp4``.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from data.generate_synthetic import surface_tiles
from src import config as cfg
from src.cosine import AccrualLaw
from src.krylov import transform_survival_krylov
from src.paper_values import TABLE6
from src.reporting import save_table, verdict
from src.spectral import build_model, endpoint_masses, transform_survival


def main() -> None:
    rows = []
    xi = np.pi * np.arange(cfg.E4_F + 1) / cfg.T
    for K in cfg.E4_BUCKET_COUNTS:
        breaks, sig, dt = surface_tiles(n_buckets=K)
        model = build_model(breaks, sig, dt, cfg.E2_CORRIDOR, cfg.E4_M, starts=[cfg.E3_START])
        t0 = time.perf_counter()
        phi_dense = transform_survival(model, xi)
        t_dense = time.perf_counter() - t0
        kry = transform_survival_krylov(model, xi, tol=cfg.E4_TOL, check_every=cfg.E4_CHECK_EVERY,
                                        min_sub=cfg.E4_MIN_SUBINTERVALS)
        p0, p1 = endpoint_masses(breaks, sig, dt, cfg.E2_CORRIDOR, cfg.E4_M, cfg.E3_START, "survival")
        laws = [AccrualLaw(p[:, 0], p0, p1, cfg.T) for p in (phi_dense, kry["phi"])]
        call_d, call_k = (law.price_call(cfg.E4_STRIKE) for law in laws)
        dig_d, dig_k = (law.price_digital(cfg.E4_STRIKE) for law in laws)
        m, tk, td, pcall, pdig = TABLE6[K]
        rows.append({"K": K, "mean_dim": kry["mean_dim"], "paper_mean_dim": m, "krylov_s": kry["time"],
                     "paper_krylov_s": tk, "dense_s": t_dense, "paper_dense_s": td,
                     "krylov_over_dense": kry["time"] / t_dense, "call_dense": call_d, "paper_call": pcall,
                     "digital_dense": dig_d, "paper_digital": pdig,
                     "call_diff_krylov_dense": abs(call_k - call_d), "digital_diff_krylov_dense": abs(dig_k - dig_d),
                     "max_transform_diff": float(np.max(np.abs(kry["phi"] - phi_dense))),
                     "not_converged": kry["not_converged"],
                     "verdict_call": verdict(call_d, pcall), "verdict_digital": verdict(dig_d, pdig)})
        print(rows[-1], flush=True)
    save_table(pd.DataFrame(rows), "exp4_table6")


if __name__ == "__main__":
    main()
