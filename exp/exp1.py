"""Two-bucket volatility-ordering experiment (HL vs LH vs constant schedules): Section 5.1, Tables 1 and 7.

Run from the repository root: ``python -m exp.exp1``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.generate_synthetic import two_bucket_model
from src import config as cfg
from src.moment_check import exact_survival_series, exact_terminal_series, semigroup_first_moment
from src.paper_values import SCHEDULES, TABLE1, TABLE7
from src.pricing import payoff_table, price_laws
from src.reporting import save_table, verdict
from src.spectral import first_moment_galerkin, killed_value


def run_schedule(name: str, M: int, F: int) -> dict:
    """Laws and Table 1 / Table 7 quantities for one schedule (survival convention, start S_*)."""
    breaks, sig, dt = two_bucket_model(name)
    res = price_laws(breaks, sig, dt, cfg.E1_CORRIDOR, M, F, [cfg.E1_S0], "survival")
    law = res["laws"][0]
    out = {"survival probability": res["survival"][0], "p1": res["p1"][0]}
    out.update({"expected accrued fraction": law.price_linear(), "accrual Call K_A=0.5": law.price_call(cfg.E1_STRIKE),
                "digital accrual K_A=0.5": law.price_digital(cfg.E1_STRIKE), "capped coupon c=0.5": law.price_capped(cfg.E1_CAP)})
    for k in cfg.E1_STRIKES_T7 + (0.10,):
        out[f"Call K_A={k:.2f}"] = law.price_call(k)
    for c in cfg.E1_CAPS_T7:
        out[f"capped coupon c={c:.2f}"] = law.price_capped(c)
    for a in cfg.E1_CDF_POINTS:
        out[f"CDF a={a:.2f}"] = law.cdf(a)
    out["galerkin first moment"] = float(first_moment_galerkin(res["model"])[0])
    out["_time"] = res["time"]
    return out


def main() -> None:
    results = {s: run_schedule(s, cfg.E1_M, cfg.E1_F) for s in SCHEDULES}
    rows, rows7 = [], []
    for table, store in ((TABLE1, rows), (TABLE7, rows7)):
        for metric, paper in table.items():
            for s, p in zip(SCHEDULES, paper):
                v = results[s][metric]
                store.append({"metric": metric, "schedule": s, "value": v, "paper": p, "abs_diff": abs(v - p),
                              "verdict": verdict(v, p, rounding=1.5e-6)})
    save_table(pd.DataFrame(rows), "exp1_table1")
    save_table(pd.DataFrame(rows7), "exp1_table7")

    checks = []
    theta = 1.0
    exact_surv = exact_survival_series(cfg.E1_BARRIERS, cfg.E1_BASE_VOL, theta, cfg.E1_S0)
    call_payoff = lambda s: np.maximum(s - cfg.E1_S0, 0.0)
    exact_call = exact_terminal_series(cfg.E1_BARRIERS, cfg.E1_BASE_VOL, theta, cfg.E1_S0, call_payoff, cfg.E1_S0)
    terms = []
    for s in SCHEDULES:
        breaks, sig, dt = two_bucket_model(s)
        term = float(killed_value(breaks, sig, dt, cfg.E1_M, call_payoff, [cfg.E1_S0])[0])
        checks.append({"check": "survival probability minus exact series", "schedule": s,
                       "value": results[s]["survival probability"] - exact_surv})
        terms.append(term)
        checks.append({"check": "terminal call (S_T-100)^+ minus exact series", "schedule": s, "value": term - exact_call})
        a2 = cfg.E1_A2[s]
        eq44 = semigroup_first_moment(cfg.E1_BARRIERS, cfg.E1_CORRIDOR, cfg.E1_BASE_VOL, a2, cfg.E1_BUCKET_LENGTHS,
                                      cfg.E1_S0, cfg.E1_MOMENT_TERMS_RUN)
        checks.append({"check": "Galerkin first moment minus Eq. (44)", "schedule": s,
                       "value": results[s]["galerkin first moment"] - eq44})
        checks.append({"check": "inverted expected fraction minus Eq. (44)", "schedule": s,
                       "value": results[s]["expected accrued fraction"] - eq44})
    checks.append({"check": "terminal call spread across schedules", "schedule": "all", "value": max(terms) - min(terms)})
    spread = max(results[s]["survival probability"] for s in SCHEDULES) - min(results[s]["survival probability"] for s in SCHEDULES)
    checks.append({"check": "survival probability spread across schedules", "schedule": "all", "value": spread})

    base = {s: results[s] for s in SCHEDULES}
    t1_keys = list(TABLE1)[1:]
    for label, M, F in (("doubling M (96->192)", cfg.E1_M_DOUBLE, cfg.E1_F), ("halving F (512->256)", cfg.E1_M, cfg.E1_F_HALF)):
        for s in SCHEDULES:
            alt = run_schedule(s, M, F)
            change = max(abs(alt[k] - base[s][k]) for k in t1_keys)
            checks.append({"check": f"max Table 1 change, {label}", "schedule": s, "value": change})
    save_table(pd.DataFrame(checks), "exp1_checks")
    print(pd.DataFrame(rows).to_string())
    print(pd.DataFrame(checks).to_string())


if __name__ == "__main__":
    main()
