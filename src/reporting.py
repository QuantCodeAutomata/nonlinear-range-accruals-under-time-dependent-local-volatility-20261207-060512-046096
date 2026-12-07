"""Comparison of computed metrics with the values reported in the paper, and result-table output."""

from __future__ import annotations

import os

import pandas as pd

from src import config as cfg

REL_REPRODUCED = 0.10  # relative tolerance for "reproduced"
REL_PARTIAL = 0.50  # relative tolerance for "partially reproduced"; beyond it the metric is "not reproduced"
ROUNDING = 1.5e-6  # absolute slack for values the paper prints with six decimals


def verdict(value: float, paper: float, rel: float = REL_REPRODUCED, rounding: float = ROUNDING) -> str:
    """Verdict of one metric: reproduced (within rel or rounding), partially reproduced (within 50 %), else not reproduced."""
    diff = abs(value - paper)
    if diff <= max(rel * abs(paper), rounding):
        return "reproduced"
    if diff <= max(REL_PARTIAL * abs(paper), rounding):
        return "partially reproduced"
    return "not reproduced"


def compare_table(rows: list[tuple[str, float, float]], rel: float = REL_REPRODUCED, rounding: float = ROUNDING) -> pd.DataFrame:
    """Table with columns metric, value, paper, abs_diff, verdict from (metric, value, paper) rows."""
    out = pd.DataFrame(rows, columns=["metric", "value", "paper"])
    out["abs_diff"] = (out["value"] - out["paper"]).abs()
    out["verdict"] = [verdict(v, p, rel, rounding) for v, p in zip(out["value"], out["paper"])]
    return out


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> str:
    """Write an aggregate table to results/<name>.csv and return the path."""
    os.makedirs(cfg.OUT_DIR, exist_ok=True)
    path = os.path.join(cfg.OUT_DIR, f"{name}.csv")
    df.to_csv(path, index=index, float_format="%.10g")
    return path
