"""Twelve-bucket surface: prices under both payment conventions and endpoint masses (Section 5.2, Table 2).

Run from the repository root: ``python -m exp.exp2``.
"""

from __future__ import annotations

import pandas as pd

from data.generate_synthetic import surface_tiles
from src import config as cfg
from src.paper_values import TABLE2, TABLE2_KEYS
from src.pricing import payoff_table, price_laws
from src.reporting import save_table, verdict
from src.spectral import first_moment_galerkin


def run(M: int, F: int, fit_endpoints: bool = True) -> dict:
    """Table 2 quantities for all starting points and both conventions."""
    breaks, sig, dt = surface_tiles()
    starts = list(cfg.E2_STARTS)
    out = {}
    for conv in ("survival", "retained"):
        res = price_laws(breaks, sig, dt, cfg.E2_CORRIDOR, M, F, starts, conv, fit_endpoints=fit_endpoints)
        out[conv] = {"res": res, "tabs": [payoff_table(law, cfg.E2_STRIKE, cfg.E2_CAP) for law in res["laws"]]}
    return out


def table2_rows(out: dict) -> list[dict]:
    """Rows (start, metric, value, paper, verdict) of Table 2."""
    rows = []
    f, r = out["survival"], out["retained"]
    for j, s in enumerate(cfg.E2_STARTS):
        vals = (f["res"]["survival"][j], f["res"]["p1"][j], f["res"]["p0"][j], f["tabs"][j]["call"], f["tabs"][j]["digital"],
                f["tabs"][j]["capped"], r["res"]["p0"][j], r["tabs"][j]["call"], r["tabs"][j]["digital"], r["tabs"][j]["capped"])
        for key, v, p in zip(TABLE2_KEYS, vals, TABLE2[s]):
            rows.append({"start": s, "metric": key, "value": v, "paper": p, "abs_diff": abs(v - p), "verdict": verdict(v, p)})
    return rows


def main() -> None:
    main_out = run(cfg.E2_M, cfg.E2_F)
    table2 = pd.DataFrame(table2_rows(main_out))
    save_table(table2, "exp2_table2")

    # Effect of the fitted endpoint terms: prices against a refined solution (Section 5.2).
    ref = run(cfg.E2_M_REFINED, cfg.E2_F_REFINED)
    plain = run(cfg.E2_M, cfg.E2_F, fit_endpoints=False)
    eff = []
    for conv in ("survival", "retained"):
        for j, s in enumerate(cfg.E2_STARTS):
            for kind in ("call", "digital", "capped"):
                r = ref[conv]["tabs"][j][kind]
                eff.append({"convention": conv, "start": s, "payoff": kind,
                            "error_with_fit": abs(main_out[conv]["tabs"][j][kind] - r),
                            "error_without_fit": abs(plain[conv]["tabs"][j][kind] - r)})
    eff = pd.DataFrame(eff)
    save_table(eff, "exp2_endpoint_terms")
    summary = pd.DataFrame([{"max_error_with_fit": eff.error_with_fit.max(), "paper_with_fit": 5e-7,
                             "max_error_without_fit": eff.error_without_fit.max(), "paper_without_fit": 1.6e-5}])
    save_table(summary, "exp2_endpoint_terms_summary")

    # First moments of the inverted laws against the Galerkin moment recursion, Eq. (D.1).
    g = first_moment_galerkin(main_out["survival"]["res"]["model"])
    mom = pd.DataFrame([{"start": s, "inverted_first_moment": main_out["survival"]["tabs"][j]["expected_fraction"],
                         "galerkin_first_moment": float(g[j]),
                         "abs_diff": abs(main_out["survival"]["tabs"][j]["expected_fraction"] - float(g[j]))}
                        for j, s in enumerate(cfg.E2_STARTS)])
    save_table(mom, "exp2_moment_check")
    print(table2.to_string())
    print(eff.to_string())
    print(mom.to_string())


if __name__ == "__main__":
    main()
