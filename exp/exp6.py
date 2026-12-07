"""Bucket vegas of accrual claims: analytic Frechet derivatives vs central differences (Section 5.4, Eq. 35, Figure 1).

Run from the repository root: ``python -m exp.exp6``.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from data.generate_synthetic import monthly_two_bucket_model, two_bucket_model
from src import config as cfg
from src.paper_values import VEGA_BUMP_DISCREPANCY, VEGA_MONTHLY, VEGA_TABLE, VEGA_X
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


def compare_with_paper_table(vegas: pd.DataFrame) -> pd.DataFrame:
    """Vegas at the month coordinates printed in the Figure 1 table; month k sits at coordinate k, linear in between."""
    rows = []
    for (claim, schedule), paper in VEGA_TABLE.items():
        sub = vegas[(vegas["claim"] == claim) & (vegas["schedule"] == schedule)].sort_values("month")
        ours = np.interp(VEGA_X, sub["month"].to_numpy(), sub["vega_analytic"].to_numpy())
        for x, o, p in zip(VEGA_X, ours, paper):
            rows.append({"claim": claim, "schedule": schedule, "month_coordinate": x, "vega_ours": o,
                         "vega_paper": p, "abs_difference": abs(o - p),
                         "verdict": verdict(o, p, rel=0.10, rounding=1.5e-3)})
    return pd.DataFrame(rows)


def compare_with_monthly_values(vegas: pd.DataFrame) -> pd.DataFrame:
    """Bucket vegas of each of the twelve months against the Figure 1 values per month."""
    rows = []
    for (claim, schedule), paper in VEGA_MONTHLY.items():
        sub = vegas[(vegas["claim"] == claim) & (vegas["schedule"] == schedule)].sort_values("month")
        for month, o, p in zip(sub["month"], sub["vega_analytic"], paper):
            rows.append({"claim": claim, "schedule": schedule, "month": int(month), "vega_ours": o, "vega_paper": p,
                         "abs_difference": abs(o - p), "verdict": verdict(o, p, rel=0.10, rounding=1.5e-3)})
    return pd.DataFrame(rows)


def qualitative_checks(vegas: pd.DataFrame) -> pd.DataFrame:
    """Structural statements of Section 5.4 about the bucket vegas."""
    v = {key: g.sort_values("month")["vega_analytic"].to_numpy() for key, g in vegas.groupby(["claim", "schedule"])}
    rows = [{"check": "all bucket vegas negative", "holds": bool(all((a < 0).all() for a in v.values())), "value": np.nan},
            {"check": "largest absolute sensitivity is the first month",
             "holds": bool(all(np.argmin(a) == 0 for a in v.values())), "value": np.nan}]
    for claim in ("call", "digital"):
        for schedule, month in (("HL", 6), ("LH", 7)):
            a = -v[(claim, schedule)]
            rows.append({"check": f"{claim} {schedule}: sensitivity of month {month} exceeds the previous and next month (second peak)",
                         "holds": bool(a[month - 1] > a[month - 2] and a[month - 1] > a[month]), "value": float(a[month - 1])})
    ratio = (v[("digital", "LH")] / v[("digital", "HL")])[:3]
    rows.append({"check": "digital LH/HL vega ratio in months 1-3 between 1.5 and 2.6 (about 2)",
                 "holds": bool(((ratio > 1.5) & (ratio < 2.6)).all()), "value": float(ratio.mean())})
    return pd.DataFrame(rows)


def sum_check(vegas: pd.DataFrame) -> pd.DataFrame:
    """Sum of bucket vegas against the price change per relative shift of all volatilities (two-bucket model, central difference)."""
    h = cfg.E6_BUMPS[1]
    rows = []
    for s in ("HL", "LH"):
        breaks, sig, dt = two_bucket_model(s)
        priced = []
        for sign in (1, -1):
            law = price_laws(breaks, sig * (1 + sign * h), dt, cfg.E1_CORRIDOR, cfg.E6_M, cfg.E6_F, [cfg.E1_S0])["laws"][0]
            priced.append((law.price_call(cfg.E6_STRIKE), law.price_digital(cfg.E6_STRIKE)))
        for which, name in ((0, "call"), (1, "digital")):
            total = vegas[(vegas.schedule == s) & (vegas.claim == name)]["vega_analytic"].sum()
            glob = (priced[0][which] - priced[1][which]) / (2 * h)
            rows.append({"schedule": s, "claim": name, "sum_of_bucket_vegas": total, "global_volatility_vega": glob,
                         "abs_difference": abs(total - glob)})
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
            for which, name in ((0, "call"), (1, "digital")):
                a = analytic[(s, name, k)]
                rows.append({"schedule": s, "claim": name, "month": k + 1, "vega_analytic": a,
                             "vega_central_difference": cd(s, k, bump_main, which),
                             "abs_difference": abs(a - cd(s, k, bump_main, which))})
    vegas = pd.DataFrame(rows)
    save_table(vegas, "exp6_vegas")
    save_table(sum_check(vegas), "exp6_vega_sum_check")
    save_table(compare_with_paper_table(vegas), "exp6_vegas_vs_paper")
    save_table(compare_with_monthly_values(vegas), "exp6_vegas_monthly_vs_paper")
    save_table(qualitative_checks(vegas), "exp6_qualitative")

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
    summary["paper_max_abs_difference"] = summary["bump"].map(VEGA_BUMP_DISCREPANCY)
    save_table(summary, "exp6_bump_study")
    save_table(split_check(), "exp6_split_check")
    save_table(pd.DataFrame([{"frechet_time_per_schedule_s": np.mean(list(times.values())),
                              "central_difference_time_total_s": t_cd,
                              "paper_frechet_s": 10.0, "paper_central_difference_s": 45.0}]), "exp6_timing")
    print(summary)
    print("max |analytic - CD| over all buckets:", vegas["abs_difference"].max())


if __name__ == "__main__":
    if "--sum-check" in sys.argv:
        save_table(sum_check(pd.read_csv("results/exp6_vegas.csv")), "exp6_vega_sum_check")
    else:
        main()
