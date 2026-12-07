"""Bucket vegas of accrual claims: analytic Frechet derivatives vs central differences (Section 5.4, Eq. 35, Figure 1).

Run from the repository root: ``python -m exp.exp6``.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from data.generate_synthetic import monthly_two_bucket_model, two_bucket_model
from src import config as cfg
from src.paper_values import VEGA_CALL, VEGA_DIGITAL
from src.pricing import price_laws
from src.reporting import save_table, verdict
from src.vega import bucket_vega_laws

N_WORKERS = 3  # parallel processes of the central-difference validation (each well below 1 GiB)


def _price(schedule: str, bucket: int | None, factor: float) -> tuple[float, float]:
    """Call and digital (K_A = 0.5) with all volatilities of ``bucket`` multiplied by ``factor``."""
    breaks, sig, dt = monthly_two_bucket_model(schedule)
    sig = sig.copy()
    if bucket is not None:
        sig[bucket] *= factor
    law = price_laws(breaks, sig, dt, cfg.E1_CORRIDOR, cfg.E6_M, cfg.E6_F, [cfg.E1_S0], "survival")["laws"][0]
    return law.price_call(cfg.E6_STRIKE), law.price_digital(cfg.E6_STRIKE)


def _task(args: tuple) -> tuple:
    schedule, bucket, factor = args
    return args, _price(schedule, bucket, factor)


def split_check() -> pd.DataFrame:
    """Prices of the two-bucket schedules against their twelve-monthly-bucket split (paper: 2.2e-14)."""
    rows = []
    for s in ("HL", "LH"):
        b2, s2, d2 = two_bucket_model(s)
        two = price_laws(b2, s2, d2, cfg.E1_CORRIDOR, cfg.E6_M, cfg.E6_F, [cfg.E1_S0])["laws"][0]
        twelve = _price(s, None, 1.0)
        rows.append({"schedule": s, "call_two_buckets": two.price_call(0.5), "call_twelve_buckets": twelve[0],
                     "digital_two_buckets": two.price_digital(0.5), "digital_twelve_buckets": twelve[1],
                     "max_abs_difference": max(abs(two.price_call(0.5) - twelve[0]), abs(two.price_digital(0.5) - twelve[1])),
                     "paper_max_abs_difference": 2.2e-14})
    return pd.DataFrame(rows)


def main() -> None:
    xi = np.pi * np.arange(cfg.E6_F + 1) / cfg.T
    analytic: dict[tuple, float] = {}
    times: dict[str, float] = {}
    for s in ("HL", "LH"):
        breaks, sig, dt = monthly_two_bucket_model(s)
        t0 = time.perf_counter()
        model = price_laws(breaks, sig, dt, cfg.E1_CORRIDOR, cfg.E6_M, 2, [cfg.E1_S0])["model"]
        t1 = time.perf_counter()
        laws = bucket_vega_laws(model, xi, list(range(cfg.E6_MONTHS)), cfg.E1_S0, cfg.T)
        times[s] = time.perf_counter() - t1
        print(f"{s}: Frechet derivatives of all buckets {times[s]:.1f} s (basis {t1 - t0:.1f} s)", flush=True)
        for k, law in laws.items():
            analytic[(s, "call", k)] = law.price_call(cfg.E6_STRIKE)
            analytic[(s, "digital", k)] = law.price_digital(cfg.E6_STRIKE)

    jobs = [(s, None, 1.0) for s in ("HL", "LH")]
    bump_main = cfg.E6_BUMPS[1]
    for s in ("HL", "LH"):
        for k in range(cfg.E6_MONTHS):
            jobs += [(s, k, 1 + bump_main), (s, k, 1 - bump_main)]
        for b in cfg.E6_BUMPS:
            if b != bump_main:
                for k in cfg.E6_BUMP_BUCKETS:
                    jobs += [(s, k, 1 + b), (s, k, 1 - b)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(N_WORKERS) as pool:
        priced = dict(pool.map(_task, jobs))
    t_cd = time.perf_counter() - t0
    print(f"central differences: {len(jobs)} pricings in {t_cd:.0f} s", flush=True)

    def cd(s: str, k: int, b: float, which: int) -> float:
        return (priced[(s, k, 1 + b)][which] - priced[(s, k, 1 - b)][which]) / (2 * b)

    rows = []
    for s in ("HL", "LH"):
        for k in range(cfg.E6_MONTHS):
            for which, name, paper in ((0, "call", VEGA_CALL), (1, "digital", VEGA_DIGITAL)):
                a, p = analytic[(s, name, k)], paper[s][k]
                rows.append({"schedule": s, "claim": name, "month": k + 1, "vega_analytic": a,
                             "vega_central_difference": cd(s, k, bump_main, which),
                             "abs_difference": abs(a - cd(s, k, bump_main, which)), "paper_vega": p,
                             "verdict": verdict(a, p, rel=0.10, rounding=1.5e-3)})
    vegas = pd.DataFrame(rows)
    save_table(vegas, "exp6_vegas")

    bump_rows = []
    for s in ("HL", "LH"):
        for b in cfg.E6_BUMPS:
            for k in cfg.E6_BUMP_BUCKETS:
                for which, name in ((0, "call"), (1, "digital")):
                    bump_rows.append({"schedule": s, "bump": b, "bucket": k + 1, "claim": name,
                                      "abs_difference": abs(analytic[(s, name, k)] - cd(s, k, b, which))})
    bumps = pd.DataFrame(bump_rows)
    summary = bumps.groupby("bump", as_index=False)["abs_difference"].max().rename(
        columns={"abs_difference": "max_abs_difference"})
    summary["paper_max_abs_difference"] = [5.2e-6, 5.1e-8, 1.5e-8]
    save_table(summary, "exp6_bump_study")
    save_table(split_check(), "exp6_split_check")
    save_table(pd.DataFrame([{"frechet_time_per_schedule_s": np.mean(list(times.values())),
                              "central_difference_time_total_s": t_cd,
                              "paper_frechet_s": 10.0, "paper_central_difference_s": 45.0}]), "exp6_timing")
    print(summary)
    print("max |analytic - CD| over all buckets:", vegas["abs_difference"].max())


if __name__ == "__main__":
    main()
