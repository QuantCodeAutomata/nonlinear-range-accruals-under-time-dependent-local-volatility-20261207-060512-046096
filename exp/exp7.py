"""Stress tests of the surface experiment (Appendix D, Table 8).

Run from the repository root: ``python -m exp.exp7``.
"""

from __future__ import annotations

import pandas as pd

from data.generate_synthetic import stress_model
from src import config as cfg
from src.cosine import AccrualLaw
from src.fd_solvers import fd_transformed
from src.paper_values import TABLE8
from src.pricing import price_laws
from src.reporting import save_table, verdict

VARIANTS = ("narrow_corridor", "high_contrast", "one_day_first_bucket", "unequal_buckets")


def _call_digital(law: AccrualLaw) -> tuple[float, float]:
    return law.price_call(cfg.E3_STRIKE), law.price_digital(cfg.E3_STRIKE)


def main() -> None:
    rows = []
    for variant in VARIANTS:
        breaks, sig, dt, corridor = stress_model(variant)
        spec = {}
        for M in cfg.E7_M_PAIR:
            res = price_laws(breaks, sig, dt, corridor, M, cfg.E7_F, [cfg.E3_START])
            spec[M] = _call_digital(res["laws"][0])
        m_lo, m_hi = cfg.E7_M_PAIR
        call, dig = spec[m_hi]
        fd = {}
        for n_t in cfg.E7_FD_STEPS:
            r = fd_transformed(breaks, sig, dt, corridor, cfg.E3_START, cfg.E7_FD_N, n_t, cfg.E7_F,
                               cfg.E3_IMPLICIT_HALF_STEPS)
            fd[n_t] = _call_digital(AccrualLaw(r["phi"], r["p0"], r["p1"], cfg.T))
        t1, t2 = cfg.E7_FD_STEPS
        pc, pdg, pbc, pbd, pfc, pfd = TABLE8[variant]
        row = {"variant": variant, "call": call, "paper_call": pc, "digital": dig, "paper_digital": pdg,
               "basis_change_call": abs(spec[m_lo][0] - call), "paper_basis_change_call": pbc,
               "basis_change_digital": abs(spec[m_lo][1] - dig), "paper_basis_change_digital": pbd,
               "fd_diff_call": fd[t1][0] - call, "paper_fd_diff_call": pfc,
               "fd_diff_digital": fd[t1][1] - dig, "paper_fd_diff_digital": pfd,
               "fd_diff_call_doubled_steps": fd[t2][0] - call, "fd_diff_digital_doubled_steps": fd[t2][1] - dig,
               "fd_reduction_call": abs(fd[t1][0] - call) / abs(fd[t2][0] - call),
               "fd_reduction_digital": abs(fd[t1][1] - dig) / abs(fd[t2][1] - dig),
               "verdict_call": verdict(call, pc), "verdict_digital": verdict(dig, pdg)}
        rows.append(row)
        print(row, flush=True)
    save_table(pd.DataFrame(rows), "exp7_table8")


if __name__ == "__main__":
    main()
