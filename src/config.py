"""All experiment parameters (paper Section 5 and Appendices A-D). Units: prices in price units, time in years."""

# ---- Common -------------------------------------------------------------------------------
T = 1.0  # maturity in years (Section 5)
RATE = 0.0  # constant discount rate r (Section 5)
GL_EXTRA_NODES = 40  # Gauss-Legendre nodes per layer beyond the wave count; not specified in the paper
OUT_DIR = "results"  # directory for aggregate result tables and figures

# ---- Exp 1: two-bucket volatility ordering (Section 5.1, Table 1, Table 7) --------------------
E1_S0 = 100.0  # initial price S_* (Section 5.1)
E1_BARRIERS = (60.0, 140.0)  # absorbing barriers B_-, B_+ (Section 5.1)
E1_CORRIDOR = (95.0, 105.0)  # corridor C (Section 5.1)
E1_BASE_VOL = 20.0  # base volatility varsigma_0 in price units per sqrt(year) (Section 5.1)
E1_A2 = {"HL": (1.6, 0.4), "LH": (0.4, 1.6), "constant": (1.0, 1.0)}  # a^2(t) on the two buckets (Section 5.1)
E1_BUCKET_LENGTHS = (0.5, 0.5)  # equal buckets, years (Section 5.1)
E1_M = 96  # eigenfunctions per bucket (Section 5.1)
E1_F = 512  # cosine frequencies (Section 5.1)
E1_STRIKE = 0.5  # K_A of Table 1
E1_CAP = 0.5  # c of Table 1
E1_STRIKES_T7 = (0.10, 0.25, 0.75, 0.90)  # further strikes of Table 7
E1_CAPS_T7 = (0.25, 0.75)  # further caps of Table 7
E1_CDF_POINTS = (0.10, 0.25, 0.50, 0.75)  # CDF arguments of Table 7
E1_M_DOUBLE = 192  # doubled M for the basis-stability check (Section 5.1)
E1_F_HALF = 256  # halved F for the Fourier-stability check (Section 5.1)
E1_MOMENT_TERMS_PAPER = 2500  # terms of the double sine series of Eq. (44) (Appendix D)
E1_MOMENT_TERMS_RUN = 2500  # executed number of terms (paper value)

# ---- Surface of Eq. (45) (Sections 5.2-5.4) -------------------------------------------------
SURF_BREAKS = (80.0, 85.0, 89.5, 93.5, 97.0, 100.0, 103.0, 106.5, 110.5, 115.0, 120.0)  # Section 5.2
SURF_BASE_VOLS = (18.0, 15.0, 12.5, 11.0, 10.0, 9.5, 10.0, 11.0, 12.5, 14.0)  # layer volatilities, Section 5.2
SURF_LEVEL_INTERCEPT = 1.2  # level factor intercept in Eq. (45)
SURF_LEVEL_SLOPE = 0.4  # level factor slope in theta in Eq. (45)
SURF_SKEW_COEFF = 2.0  # skew coefficient in Eq. (45)
SURF_SKEW_CENTER = 5.5  # layer index centre of the skew term in Eq. (45)
SURF_SKEW_SCALE = 4.5  # layer index scale of the skew term in Eq. (45)
SURF_BUCKETS = 12  # monthly buckets K (Section 5.2)

# ---- Exp 2: twelve-bucket surface (Section 5.2, Table 2) ------------------------------------
E2_CORRIDOR = (93.5, 106.5)  # corridor C (Section 5.2)
E2_STARTS = (100.0, 93.5, 106.5, 90.0, 81.0)  # starting points S_* (Section 5.2)
E2_M = 96  # eigenfunctions per bucket (Section 5.2)
E2_F = 256  # cosine frequencies (Section 5.2)
E2_STRIKE = 0.5  # K_A
E2_CAP = 0.5  # c
E2_M_REFINED = 192  # refined basis for the fitted-endpoint-term comparison (Section 5.2)
E2_F_REFINED = 512  # refined cutoff for the fitted-endpoint-term comparison (Section 5.2)

# ---- Exp 3: performance comparison (Section 5.3, Table 3, Appendix C) ---------------------------
E3_STRIKE = 0.5  # K_A of the Call
E3_START = 100.0  # S_*
E3_SPECTRAL_CONFIGS = ((24, 64), (48, 128), (96, 256))  # (M, F)
E3_REFERENCE = (144, 512)  # (M, F) of the spectral reference
E3_TFD_CONFIGS = ((400, 1600, 128), (400, 6400, 128), (800, 6400, 128))  # (n, n_t, F)
E3_AFD_CONFIGS = ((400, 480), (400, 960))  # (n, n_t) of the augmented-state solver
E3_CDF_POINTS = (0.2, 0.4, 0.6, 0.8)  # CDF arguments
E3_N_PAYOFFS = 20  # further payoffs priced from the stored transform
E3_IMPLICIT_HALF_STEPS = 4  # implicit-Euler half steps opening the Crank-Nicolson march (Appendix C)
E3_FOURIER_CHECK_F = 1024  # F used to estimate the Fourier truncation error at M = 96

# ---- Exp 4: Krylov vs dense (Appendix B, Table 6) -----------------------------------------------
E4_BUCKET_COUNTS = (1, 4, 12, 52)  # numbers of equal buckets K
E4_M = 48  # eigenfunctions per bucket
E4_STRIKE = 0.5  # K_A of the Call and digital (Table 6)
E4_F = 128  # cosine frequencies
E4_TOL = 1e-12  # Krylov tolerance
E4_MIN_SUBINTERVALS = 16  # minimum n_s of the trapezoidal error estimate
E4_CHECK_EVERY = 4  # error estimate evaluated every this many Arnoldi steps
E4_START_FACTOR = 0.75  # starting-dimension heuristic factor
E4_MAX_DIM_MARGIN = 0  # maximal dimension = full basis dimension + margin (not specified in the paper)

# ---- Exp 5: convergence and identities (Section 5.4, Appendix A, Tables 4-5) --------------------
E5_SINGLE_START = 101.0  # S_* of the single-bucket case (Appendix A)
E5_SINGLE_CORRIDOR = (97.0, 103.0)  # corridor of the single-bucket case
E5_SINGLE_XI = (1, 16, 64, 128)  # xi / pi values of Table 4
E5_SINGLE_M = (24, 48, 96, 144)  # basis sizes of Table 4
E5_SURF_XI = (1, 4, 16, 64, 128)  # xi / pi values of Table 5
E5_SURF_PLAIN_M = (48, 96)  # plain-basis sizes of Table 5
E5_SURF_ENRICHED_M = (24, 48, 96)  # enriched-basis sizes of Table 5
E5_REF_M = 192  # reference basis size of Table 5
E5_PRICE_M = (24, 48, 96, 144)  # M values of the price-convergence study
E5_PRICE_F = 512  # F of the price-convergence study
E5_FOURIER_F = (128, 256)  # cutoffs of the Fourier-cutoff study (M = 144)
E5_BOUND_M = 48  # M of the residual-bound computation
E5_BOUND_XI = (1, 16, 64)  # xi / pi values of the residual bound
E5_ID_F = 512  # largest frequency index of the identity checks (513 frequencies)
E5_FOURIER_REF_F = 1024  # reference cutoff for the Fourier-cutoff errors; the paper reports F = 512 vs 1024 changes of 3.5e-8 (Section 5.3)

# ---- Exp 6: bucket vegas (Section 5.4, Eq. 35, Figure 1) --------------------------------------
E6_M = 96  # eigenfunctions per bucket (two-bucket experiment setting)
E6_F = 512  # cosine frequencies
E6_MONTHS = 12  # monthly buckets
E6_BUMPS = (1e-2, 1e-3, 1e-4)  # relative bump sizes of the central differences
E6_BUMP_BUCKETS = (0, 11)  # buckets (0-based) used for the bump-size study
E6_STRIKE = 0.5  # K_A

# ---- Exp 7: stress tests (Appendix D, Table 8) -------------------------------------------------
E7_M_PAIR = (48, 96)  # basis sizes of the basis-change error
E7_F = 128  # cosine frequencies
E7_NARROW_CORRIDOR = (97.0, 103.0)  # narrow corridor (i)
E7_CONTRAST = (1.4, 0.6)  # multipliers of alternate layers (ii); the starting layer is not specified in the paper
E7_FIRST_BUCKET = 1.0 / 252.0  # one-day first bucket in years (iii); trading-day convention not specified in the paper
E7_UNEQUAL_EDGES = (0.0, 0.02, 0.1, 0.25, 0.45, 0.7, 1.0)  # bucket edges as fractions of T (iv)
E7_FD_N = 400  # spatial intervals of the FD comparator
E7_FD_STEPS = (6400, 12800)  # time steps of the FD comparator
