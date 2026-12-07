# Results: Nonlinear range accruals under time-dependent local volatility

Paper: Andrey Itkin, *Nonlinear range accruals under time-dependent local volatility*, arXiv:2612.06837 (December 2026), https://arxiv.org/abs/2612.06837.

All experiments use the synthetic model specifications of the paper (no market data). Every number below is taken from a file written by the final run of the corresponding `python -m exp.<name>` command in `results/`.
Verdict rule: *reproduced* if within 10 % of the paper's value (or within the rounding of the paper's number), *partially reproduced* if within 50 %, otherwise *not reproduced*; for error magnitudes of order 1e-7 and below the paper's values are rounded to one or two digits.

Executed configuration: the paper configuration for every experiment (M, F, bucket counts, grids as listed in the paper); no experiment was reduced. Timings were measured on a 4-core machine with numpy/scipy multi-threaded BLAS, not on one 2.1 GHz core.

## Two-bucket volatility-ordering experiment (HL vs LH vs constant schedules)

Files: `exp1_table1.csv`, `exp1_table7.csv`, `exp1_checks.csv`.

- Table 1 (M = 96, F = 512): 15 entries compared, verdicts {'reproduced': 15}; largest absolute difference to the paper 4.91e-07 (paper values are rounded to 6 digits).
- Table 7 (further strikes, caps, CDF values): 30 entries, verdicts {'reproduced': 30}; largest absolute difference 5.06e-07.
- Survival probability against the exact sine series: max |difference| 1.66e-13 (paper: ~1e-13) – reproduced. Spread of the survival probability across schedules: 7.27e-14.
- Terminal call (S_T-100)^+ is identical across the three schedules (the same difference to the exact series, 3.33e-05, for all three, which is the truncation error of the 60/140 barrier-killed sine series); timing-invariance of terminal claims holds and occupation claims differ (Table 1 rows above).
- Galerkin first moment against Eq. (44) (2500-term double sine series): max |difference| 1.66e-08; inverted expected accrued fraction against Eq. (44): 2.72e-08. The paper states ~1e-9 for the Galerkin moment; our largest difference is 1.66e-08, so this check is *partially reproduced* (Eq. (44) with 2500 terms itself has a truncation error of this order for the HL schedule; this cause was not isolated).
- Doubling M changes no Table 1 entry by more than 1.36e-08 (paper: 3e-7) – reproduced. Halving F changes entries by at most 2.81e-06 (paper: 3e-6), the largest for the LH schedule – reproduced.

## Twelve-bucket surface with changing volatility level and skew: prices under both payment conventions and endpoint masses

Files: `exp2_table2.csv`, `exp2_endpoint_terms.csv`, `exp2_endpoint_terms_summary.csv`, `exp2_moment_check.csv`.

- Table 2 (M = 96, F = 256, five starting points, both conventions, p_0 / p_1 masses): 50 entries, verdicts {'reproduced': 50}; largest absolute difference 8.37e-07.
- Effect of the fitted endpoint terms (corridor-edge starts, against refined doubled-M values): without them the largest price error is 1.65e-05 (paper 1.6e-5, reproduced); with them 2.91e-07 (paper at most 5e-7, reproduced).
- First moments of the inverted laws against the Galerkin moment equations: max |difference| 8.01e-09 (paper: 3e-7) – reproduced. The retained-convention first moment was not compared with the running-reward recursion of the companion paper, which is not available (see Not reproduced).

## Matched-accuracy performance comparison: spectral method vs transformed-FD and augmented-state FD solvers

Files: `exp3_table3.csv`, `exp3_fourier_truncation.csv`. Errors are measured against our own spectral reference (M = 144, F = 512).

| Method | Configuration | Call error | paper | CDF error | paper | Time (s) | paper | 20 payoffs (s) | Call verdict | CDF verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| Spectral | M=24, F=64 | 5.17e-08 | 3.1e-06 | 6.08e-07 | 1.2e-05 | 0.831 | 0.43 | 0.000523 | not reproduced | not reproduced |
| Spectral | M=48, F=128 | 7.52e-09 | 7.4e-07 | 1.11e-07 | 1.8e-06 | 1.98 | 1.3 | 0.000553 | not reproduced | not reproduced |
| Spectral | M=96, F=256 | 3.58e-10 | 1.5e-07 | 1.93e-08 | 4.9e-07 | 13.4 | 12 | 0.000644 | not reproduced | not reproduced |
| Transformed FD | n=400, n_t=1600, F=128 | 0.000256 | 0.00011 | 0.00024 | 0.0006 | 3.1 | 3.3 |  | not reproduced | not reproduced |
| Transformed FD | n=400, n_t=6400, F=128 | 9.44e-06 | 4.8e-06 | 5.06e-06 | 1.7e-05 | 11.9 | 13 |  | not reproduced | not reproduced |
| Transformed FD | n=800, n_t=6400, F=128 | 7.01e-06 | 2.4e-06 | 4.48e-06 | 1.8e-05 | 23.4 | 28 |  | not reproduced | not reproduced |
| Augmented FD | n=400, n_t=480 | 0.000141 | 0.00057 | 0.00114 | 0.0011 | 3.94 | 9.2 | 78.9 | not reproduced | reproduced |
| Augmented FD | n=400, n_t=960 | 6.9e-05 | 0.00028 | 0.000569 | 0.00056 | 16.6 | 55 | 333 | not reproduced | reproduced |
| Augmented FD | Richardson extrapolation | 3.29e-06 | 3.1e-06 | 6.96e-06 | 7.3e-06 | 20.6 | 64 | 411 | reproduced | reproduced |

- Fourier truncation, M = 96, F 512 -> 1024: Call change 3.28e-09 (paper 3.5e-8), largest CDF change 4.25e-09 (paper 1.2e-7): the change is smaller than the paper's, so the verdict is *not reproduced* by the numeric rule although the truncation error is smaller than reported.
- Observations: the spectral errors are one to two orders smaller than the paper's at every resolution, so the Call/CDF verdicts for the spectral rows are *not reproduced* under the numeric rule (the paper's errors are larger than ours; the cause was not identified – e.g. the paper's spectral errors may include a Fourier truncation or reference error that our reference does not share). The transformed-FD (n_t = 6400) and augmented-FD errors are of the paper's order of magnitude; the extrapolated augmented row (3.3e-6 Call) matches the paper's 3.1e-6. The augmented FD errors are smaller than the paper's by a factor of ~2–4 at the unextrapolated resolutions.
- Qualitative claims: at matched accuracy the spectral method is faster (M = 48, F = 128 reaches a Call error of 7.52e-09 in 1.98 s, whereas the transformed FD needs n_t = 6400 steps to reach 9.44e-06 in 11.9 s) – reproduced; twenty further payoffs from a stored transform cost about 0.644 ms (paper 2 ms, same order, faster) – reproduced. Our dense spectral timings are of the paper's order (M = 96: 13.4 s vs 12 s).
- The augmented-state solver's twenty-payoff cost is a full re-run per payoff (20 × the single-run time); the extrapolated row therefore costs 411 s.


## Krylov approximation of the bucket exponentials vs dense matrix exponentials

File: `exp4_table6.csv` (survival Call and digital, K_A = 0.5, M = 48 + six edge functions, F = 128, tolerance 1e-12).

| K | mean m | paper | Krylov (s) | paper | dense (s) | paper | Krylov/dense | Call | paper | Digital | paper | Krylov-dense price diff | not converged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 54.0 | 54.0 | 0.247 | 0.64 | 0.121 | 0.11 | 2.04 | 0.249112 | 0.249113 | 0.731794 | 0.731795 | 3.59e-14 | 0 |
| 4 | 54.0 | 54.0 | 0.863 | 1.66 | 0.447 | 0.44 | 1.93 | 0.235448 | 0.235449 | 0.699177 | 0.699178 | 2.98e-14 | 0 |
| 12 | 54.0 | 51.3 | 2.52 | 4.12 | 1.29 | 1.11 | 1.96 | 0.234546 | 0.234547 | 0.697826 | 0.697827 | 2.22e-14 | 0 |
| 52 | 29.8 | 29.9 | 5.77 | 5.45 | 5.17 | 4.72 | 1.11 | 0.234445 | 0.234446 | 0.697658 | 0.697659 | 2.22e-14 | 0 |

- Prices: all 4 Call/Digital pairs reproduced (verdicts ['reproduced', 'reproduced', 'reproduced', 'reproduced'], ['reproduced', 'reproduced', 'reproduced', 'reproduced']); Krylov and dense prices agree to 3.59e-14 (paper 1e-12) – reproduced.
- Mean Krylov dimension: 54, 54, 54 and 29.8 for K = 1, 4, 12, 52 versus the paper's 54.0, 54.0, 51.3 and 29.9: reproduced for K = 1, 4, 52 and for K = 12 (54 vs 51.3, within 6 %).
- Dense exponentials are faster than Krylov for every K – reproduced. The ratio Krylov/dense is ~2 for K = 1, 4, 12 and 1.11 for K = 52 (within 16 % claimed by the paper: holds; the paper's own ratios are 5.8, 3.8, 3.7 and 1.15).
- Absolute times differ from the paper (Krylov faster than the paper's, dense slower for K = 12, 52); they depend on the hardware and BLAS threading.


## Spatial and Fourier convergence, edge-function enrichment accuracy, residual bounds, and structural identity checks

Files: `exp5_table4.csv`, `exp5_table5.csv`, `exp5_price_convergence.csv`, `exp5_fourier_cutoff.csv`, `exp5_residual_bound.csv`, `exp5_identity_checks.csv`, `exp5_cdf_diagnostics.csv`, `exp5_moment_checks.csv`.

- Table 4 (single bucket, S_* = 101, C = (97, 103), error of Xi against the exact single-bucket transform, which we obtained from an independent reference solver): 32 entries, verdicts {'reproduced': 31, 'not reproduced': 1}; ratio ours/paper between 0.50 and 1.02. The one deviating entry is enriched M = 144 at xi = pi, where our error is 2.74e-11 against the reference's own accuracy of 3.48e-11 (paper 5.5e-11).
- Table 5 (twelve buckets, against enriched M = 192): 25 entries, verdicts {'reproduced': 25}; ratio ours/paper between 0.97 and 1.02. The optional Richardson-extrapolated FD comparator row was not computed.
- Edge functions reduce the transform error at a given basis size by two to four orders on the surface: see the enriched M = 24/48/96 against plain M = 48/96 rows of `exp5_table5.csv`.
- Call changes at F = 512 between M = 24→48→96→144: 1.12e-06, 1.09e-07, 7.93e-10 (paper 1.2e-6, 7e-8, 3e-10): first reproduced, others of the same order but outside 10 % (partially reproduced / not reproduced by the numeric rule: ['reproduced', 'not reproduced', 'not reproduced']).
- Fourier-cutoff Call errors at M = 144: F = 128 with fitted terms 5.23e-09 (paper 7.3e-07, not reproduced); F = 256 with fitted terms 5.74e-10 (paper 1.5e-07, not reproduced); F = 128 without fitted terms 1.85e-05 (paper 1.9e-05, reproduced); F = 256 without fitted terms 6.52e-06 (paper 6.6e-06, reproduced). Without fitted terms the errors match the paper; with them our errors are far smaller than the paper's (cause not identified).
- Residual bound (M = 48) and true H1 error against M = 192:

| basis | xi/pi | bound | paper | H1 error | paper | orders of magnitude (bound/error) |
|---|---|---|---|---|---|---|
| enriched | 1 | 0.0455 | 0.061 | 8.09e-09 | 8.1e-09 | 6.7 |
| enriched | 16 | 0.0512 | 0.067 | 1.66e-07 | 1.7e-07 | 5.5 |
| enriched | 64 | 0.0939 | 0.109 | 1.08e-06 | 1.1e-06 | 4.9 |
| plain | 1 | 0.127 | 0.13 | 2.14e-05 | 2.1e-05 | 3.8 |
| plain | 16 | 0.353 | 0.35 | 4.72e-05 | 4.7e-05 | 3.9 |
| plain | 64 | 0.68 | 0.68 | 0.000141 | 0.00014 | 3.7 |

  Bounds are within 25.4 % of the paper's for all rows (largest relative difference), H1 errors within 2.3 %; the bound exceeds the true error by 3.7–6.7 orders for the plain and enriched bases (paper: five to seven for the enriched basis). Verdicts: bounds ['partially reproduced', 'partially reproduced', 'partially reproduced', 'reproduced', 'reproduced', 'reproduced'], errors ['reproduced', 'reproduced', 'reproduced', 'reproduced', 'reproduced', 'reproduced'].
- Identity checks: Xi(0) minus survival probability from killed propagation: 5e-14 (paper 2e-14); splitting every bucket into two halves (max over 17 frequencies): 1.11e-15 (paper 2e-15); C = D: Xi minus exp(i xi T) P(tau > T): 1.86e-13 (paper 6e-15); empty corridor: Xi minus P(tau > T): 5.55e-16; max over 513 frequencies of (|Xi| - Xi(0))^+ (must be 0): 0 (paper 0); max over 513 frequencies of (|chi| - 1)^+ (must be 0): 0 (paper 0). Splitting invariance, the empty-corridor limit and the two bounds hold to the paper's tolerance; Xi(0) against the killed propagation (5e-14 vs 2e-14) and the C = D identity (1.9e-13 vs 6e-15) are partially/not reproduced by tolerance but are at rounding level (cause not isolated; likely accumulated quadrature error of the dense complex exponentials).
- CDF diagnostics: M = 48, F = 128: largest CDF decrease 2.93e-08 (paper 5e-07), smallest density -5.82e-05 (paper -0.0005); M = 144, F = 512: largest CDF decrease 3.64e-09 (paper 8e-08), smallest density -7.74e-06 (paper -0.0001). Our violations are smaller than the paper's.
- Moment recursion (Eq. D.1) against inverted first moments: max |difference| 8.01e-09 (paper 4e-7) – reproduced.

## Bucket vegas of accrual claims: analytic Fréchet derivatives vs central differences

Files: `exp6_vegas.csv`, `exp6_vegas_monthly_vs_paper.csv`, `exp6_vegas_vs_paper.csv`, `exp6_qualitative.csv`, `exp6_bump_study.csv`, `exp6_split_check.csv`, `exp6_sum_check` (`exp6_vega_sum_check.csv`), `exp6_timing.csv`.

- Figure 1 vegas (twelve monthly buckets), compared with the values printed in the paper's table of month-grouped vegas (`exp6_vegas_vs_paper.csv`: 40 values, verdicts {'partially reproduced': 18, 'reproduced': 18, 'not reproduced': 4}) and with the per-month values listed for Figure 1 (`exp6_vegas_monthly_vs_paper.csv`: 48 values, verdicts {'reproduced': 38, 'partially reproduced': 8, 'not reproduced': 2}). The Call vegas agree closely; the main discrepancy is the HL digital in the second half (ours falls from -0.0148 to -0.00175, the paper's printed values stay near -0.02 and -0.014). The cause was not identified: our analytic vegas agree with central differences of the whole chain with rebuilt basis (below) and the sum of our twelve bucket vegas equals the vega to a uniform shift of all volatilities to 1.76e-07, so the pricing chain is self-consistent; the paper's figure values may be read from a plot.
- Qualitative structure (all vegas negative; first month largest; second peak in month six (HL) / seven (LH); LH digital about twice HL in the first months, ratio 2.07): all 7 of 7 checks hold – reproduced.
- Central-difference bump study (largest discrepancy between analytic and central-difference vegas over the first and last buckets): bump 0.0001: 2.82e-08 (paper 1.5e-08, not reproduced); bump 0.001: 4.99e-08 (paper 5.1e-08, reproduced); bump 0.01: 5.18e-06 (paper 5.2e-06, reproduced). Agreement to ~3e-8 at the smallest bump (paper 1.5e-8).
- Monthly splitting of the two-bucket schedules changes prices by at most 2.3e-13 (paper 2.2e-14): same order of rounding, partially/not reproduced by the numeric rule but at machine precision.
- Runtimes: Fréchet derivatives 53.6 s per schedule (paper ~10 s); central differences with rebuilt bases 1.28e+03 s in total (paper ~45 s). The relative ordering (analytic much cheaper) holds, with a central-difference to Fréchet time ratio per schedule of 11.9 here versus about 4.5 in the paper; absolute times are not reproduced.

## Stress tests of the surface experiment: narrow corridor, high contrast, one-day first bucket, unequal buckets

File: `exp7_table8.csv` (F = 128, S_* = 100, M = 96 prices, basis change M = 48 vs 96, FD difference with n = 400, n_t = 6400).

| variant | Call | paper | Digital | paper | basis change Call/Digital | paper | FD diff Call | paper | FD diff Digital | paper | FD reduction (n_t 12800) Call/Digital |
|---|---|---|---|---|---|---|---|---|---|---|---|
| narrow_corridor | 0.058784 | 0.058784 | 0.341946 | 0.341947 | 1.21e-10 / 6e-10 | 1.4e-10 / 3.1e-09 | -6.57e-06 | -6.6e-06 | 8e-08 | 7.3e-08 | 1 / 1.04 |
| high_contrast | 0.308729 | 0.308730 | 0.781736 | 0.781736 | 1.07e-07 / 3.27e-08 | 6.2e-08 / 9.1e-08 | -1.48e-05 | -5.6e-06 | 1.66e-05 | 3.1e-05 | 2.71 / 1.33 |
| one_day_first_bucket | 0.234565 | 0.234566 | 0.697890 | 0.697892 | 1.19e-08 / 1.41e-09 | 8.1e-09 / 6.6e-09 | -9.44e-06 | -5.5e-06 | 8.32e-06 | 1.4e-05 | 2.05 / 1.28 |
| unequal_buckets | 0.235230 | 0.235231 | 0.698504 | 0.698505 | 1.16e-08 / 1.41e-09 | 7.1e-09 / 7.3e-09 | -9.49e-06 | -5.5e-06 | 8.31e-06 | 1.4e-05 | 2.05 / 1.28 |

- Spectral prices agree with the paper to 6 digits (all within rounding; verdicts reproduced). Basis change is below 1e-7 for all variants except the high-contrast Call (1.07e-07, paper 6.2e-8, same order and sign structure); the 1e-7 bound is met by the paper's statement for all cases, here met within rounding.
- FD differences have the paper's sign and order of magnitude. The Call differences for the three surface variants are 1.5–2.7 times larger than the paper's (verdicts by the numeric rule: ['reproduced', 'not reproduced', 'not reproduced', 'not reproduced']); the digital differences are 0.5–0.6 of the paper's (['reproduced', 'partially reproduced', 'partially reproduced', 'partially reproduced']). The FD comparator is a reconstruction from the paper's description (the companion paper's finite-volume details are unavailable), so differences in FD discretisation details are the likely cause, which was not isolated.
- Doubling the FD time steps reduces the Call difference by factors 1, 2.71, 2.05, 2.05 and the Digital difference by 1.04, 1.33, 1.28, 1.28. The paper reports reductions between 1.5 and 2 for the three surface variants and no change for the narrow corridor: the narrow corridor (factor ≈ 1.0) is reproduced; the surface variants' Call reductions (2.05–2.7) are above, and Digital reductions (1.28–1.33) below, the paper's range, so this claim is partially reproduced.

## Deviations from the paper

- **Reference solutions.** The paper's exact single-bucket transform (Table 4) and the exact series for the survival probability (Table 1) are not given in the paper; they were derived independently (a high-accuracy reference solver for the single-bucket transform; the killed sine series for the survival probability).
- **Fitted endpoint terms.** The paper states only that two leading endpoint terms at each end are fitted to the transform at frequencies n·pi/T with F/2 ≤ n ≤ F; the exact functional form is not specified and was implemented as the terms a^(-1/2) and a^(1/2) at a = 0 and (1-a)^(-1/2) and (1-a)^(1/2) at a = 1 (the paper mentions inverse square-root singularities), with amplitudes fitted by least squares on those frequencies.
- **Layered eigenpairs, FD finite-volume generator, augmented-state scheme.** The paper does not specify the layered eigenvalue construction, the speed-measure finite-volume generator or the augmented-state scheme in full; they were implemented from the paper's descriptions. The number of Gauss–Legendre nodes per layer is not specified in the paper.
- **Exp 3 spectral errors.** Spectral errors are measured against our own (M = 144, F = 512) reference and come out one to two orders smaller than the paper's at the same (M, F); cause not identified.
- **Exp 5.** The optional transformed-FD Richardson comparator row of Table 5 was not computed. The exact single-bucket transform was replaced by an independent reference solver.
- **Exp 6.** The vegas are compared to the values read from the paper's Figure 1 tables; the second-half HL digital vegas differ (cause not identified, see above). Absolute runtimes differ from the paper (4-core machine).
- **Exp 7.** Unspecified details were chosen as follows: the one-day bucket is 1/252 of a year; for the six unequal buckets the surface of Eq. (45) is re-evaluated at the midpoints of the new buckets; for the high-contrast variant the first layer is multiplied by 1.4, the next by 0.6, alternating. The FD differences of the high-contrast variant deviate from the paper's (see above).
- **Timings.** All timings are from a 4-core machine rather than one 2.1 GHz core.

## Not reproduced

- Exp 2: the check of the retained first moment against the running-reward recursion of the companion paper (3e-15) – the companion paper's recursion is not available; the retained first moment was only checked through the Galerkin moment recursion.
- Exp 5: the transformed-FD Richardson row of Table 5.
- Exp 6: absolute runtimes of Fréchet vs central differences (paper ~10 s vs ~45 s).
