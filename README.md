# Nonlinear range accruals under time-dependent local volatility

Replication of A. Itkin, *Nonlinear range accruals under time-dependent local volatility*, arXiv:2612.06837 (December 2026).

The paper prices nonlinear range accruals (accrual Call, digital accrual, capped coupon) under a driftless local volatility that is
piecewise constant in price (layers) and time (buckets). The Fourier occupation transform of the accrued time is propagated bucket by
bucket in a fixed real basis (diffusion eigenfunctions plus six edge functions); dense matrix exponentials propagate the transform inside
a bucket, and a cosine expansion with fitted endpoint terms inverts it. The repository implements the method, the Krylov variant,
the two finite-difference comparators, the residual bound, and the bucket vegas.

No market data is used: all inputs are the synthetic model specifications of Section 5 and the appendices, so there is no data loader
and no API key is needed.

## Layout

- `src/` – library modules (`config.py` holds every experiment parameter; `layered_basis.py`, `spectral.py`, `cosine.py`, `pricing.py`,
  `krylov.py`, `fd_solvers.py`, `residual_bound.py`, `vega.py`, `moment_check.py`, `reference_fem.py`, `reporting.py`, `paper_values.py`).
- `exp/` – one script per experiment (`exp1`..`exp7`).
- `data/generate_synthetic.py` – the synthetic model specifications (two-bucket model, twelve-bucket surface, stress variants).
- `tests/` – pytest suite.
- `results/` – aggregate result tables (`.csv`) and `RESULTS.md` (comparison with the paper, deviations, items not reproduced).

## Experiments

| Script | Content | Paper |
|---|---|---|
| `exp.exp1` | Two-bucket volatility ordering (HL, LH, constant) | Section 5.1, Tables 1 and 7 |
| `exp.exp2` | Twelve-bucket surface, both payment conventions, endpoint masses | Section 5.2, Table 2 |
| `exp.exp3` | Spectral vs transformed-FD vs augmented-state FD | Section 5.3, Table 3, Appendix C |
| `exp.exp4` | Krylov vs dense exponentials | Appendix B, Table 6 |
| `exp.exp5` | Basis enrichment, convergence, residual bound, identities | Section 5.4, Appendix A, Tables 4 and 5, Appendix D |
| `exp.exp6` | Bucket vegas: Fréchet derivatives vs central differences | Section 5.4, Eq. (35), Figure 1 |
| `exp.exp7` | Stress tests | Appendix D, Table 8 |

## Usage

```bash
pip install -r requirements.txt
python -m pytest -m "not market_data"   # unit tests (no market data is used)
python -m exp.exp1                      # likewise exp2 ... exp7; each runs the paper configuration
./reproduce.sh                          # tests and all experiments
```

Each experiment overwrites its tables in `results/`. Timings (Tables 3 and 6, vega timing) depend on the machine; the paper used one 2.1 GHz core.
Approximate run times on 4 cores: exp1–exp2 and exp4 a few minutes each, exp3 and exp5 several minutes, exp6 about 30 minutes (central differences with rebuilt bases).
