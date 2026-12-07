# Guide for coding agents

Implements A. Itkin, *Nonlinear range accruals under time-dependent local volatility* (arXiv:2612.06837): a spectral occupation-transform
method for nonlinear range accruals under tiled local volatility, with its Krylov variant, two FD comparators, residual bound and bucket vegas.

## Layout
- `src/` flat library modules; all parameters live in `src/config.py` (module-level variables, paper value and executed value side by side where they differ). `src/paper_values.py` stores the paper's reported numbers used for comparisons.
- `exp/exp1.py` … `exp7.py` experiment scripts, run from the repository root as `python -m exp.<name>`.
- `data/generate_synthetic.py` builds the synthetic model inputs (the paper uses no market data, so there is no loader and no API key).
- `tests/` pytest suite; `results/` aggregate `.csv` tables and `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest -m "not market_data"` (no test uses market data)
- Experiments (paper configuration): `python -m exp.exp1` … `python -m exp.exp7`, or `./reproduce.sh`

## Conventions
- Parameters only in `src/config.py`; no `sys.path` edits; type hints on all functions.
- Only aggregate tables and static plots go to `results/`; never save date- or bar-indexed series or `.html` files.
- After a rerun the experiment commands overwrite the files in `results/`; the numbers and verdicts in `results/RESULTS.md` must be checked against the new files and updated by hand.
