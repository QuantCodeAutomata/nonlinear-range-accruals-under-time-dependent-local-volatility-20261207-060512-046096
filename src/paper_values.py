"""Numbers reported in the paper (Tables 1-3, 6-8, Figure 1), used only to build comparison tables."""

SCHEDULES = ("HL", "LH", "constant")

# Table 1 (Section 5.1): M = 96, F = 512
TABLE1 = {
    "survival probability": (0.908999, 0.908999, 0.908999),
    "expected accrued fraction": (0.282723, 0.421171, 0.327508),
    "accrual Call K_A=0.5": (0.029170, 0.056898, 0.030407),
    "digital accrual K_A=0.5": (0.194414, 0.409318, 0.234956),
    "capped coupon c=0.5": (0.253553, 0.364273, 0.297101),
}

# Table 7 (Appendix D)
TABLE7 = {
    "Call K_A=0.10": (0.198499, 0.331050, 0.240169),
    "Call K_A=0.25": (0.107537, 0.206772, 0.133277),
    "Call K_A=0.75": (0.002331, 0.003776, 0.001789),
    "Call K_A=0.90": (0.000059, 0.000080, 0.000037),
    "capped coupon c=0.25": (0.175187, 0.214399, 0.194230),
    "capped coupon c=0.75": (0.280393, 0.417395, 0.325719),
    "CDF a=0.10": (0.157692, 0.026133, 0.091483),
    "CDF a=0.25": (0.439185, 0.147545, 0.307865),
    "CDF a=0.50": (0.714586, 0.499681, 0.674044),
    "CDF a=0.75": (0.872723, 0.846624, 0.878703),
}

# Table 2 (Section 5.2): per start, (survival, p1_forfeited, p0_forfeited, call_f, digital_f, cap_f,
#                                      p0_retained, call_r, digital_r, cap_r)
TABLE2_KEYS = ("survival", "p1_forfeited", "p0_forfeited", "call_forfeited", "digital_forfeited", "capped_forfeited",
               "p0_retained", "call_retained", "digital_retained", "capped_retained")
TABLE2 = {
    100.0: (0.830168, 0.069887, 0.0, 0.234546, 0.697826, 0.395684, 0.0, 0.236309, 0.716869, 0.442311),
    93.5: (0.685647, 0.0, 0.0, 0.149292, 0.514847, 0.311245, 0.0, 0.150119, 0.524529, 0.348189),
    106.5: (0.736567, 0.0, 0.0, 0.141255, 0.497062, 0.315022, 0.0, 0.142005, 0.505798, 0.346570),
    90.0: (0.537576, 0.0, 0.002014, 0.086230, 0.353072, 0.230134, 0.260398, 0.086525, 0.357000, 0.251212),
    81.0: (0.056520, 0.0, 0.000511, 0.006478, 0.031996, 0.022710, 0.926215, 0.006490, 0.032181, 0.024309),
}

# Table 3 (Section 5.3): config -> (call error, CDF error, time in seconds)
TABLE3_SPECTRAL = {(24, 64): (3.1e-6, 1.2e-5, 0.43), (48, 128): (7.4e-7, 1.8e-6, 1.3), (96, 256): (1.5e-7, 4.9e-7, 12.0)}
TABLE3_TFD = {(400, 1600, 128): (1.1e-4, 6.0e-4, 3.3), (400, 6400, 128): (4.8e-6, 1.7e-5, 13.0),
              (800, 6400, 128): (2.4e-6, 1.8e-5, 28.0)}
TABLE3_AFD = {(400, 480): (5.7e-4, 1.1e-3, 9.2), (400, 960): (2.8e-4, 5.6e-4, 55.0), "extrapolated": (3.1e-6, 7.3e-6, 64.0)}

# Table 6 (Appendix B): K -> (mean m, Krylov s, dense s, Call, Digital)
TABLE6 = {1: (54.0, 0.64, 0.11, 0.249113, 0.731795), 4: (54.0, 1.66, 0.44, 0.235449, 0.699178),
          12: (51.3, 4.12, 1.11, 0.234547, 0.697827), 52: (29.9, 5.45, 4.72, 0.234446, 0.697659)}

# Table 8 (Appendix D): variant -> (Call, Digital, basis change Call, Digital, FD difference Call, Digital)
TABLE8 = {
    "narrow_corridor": (0.058784, 0.341947, 1.4e-10, 3.1e-9, -6.6e-6, 7.3e-8),
    "high_contrast": (0.308730, 0.781736, 6.2e-8, 9.1e-8, -5.6e-6, 3.1e-5),
    "one_day_first_bucket": (0.234566, 0.697892, 8.1e-9, 6.6e-9, -5.5e-6, 1.4e-5),
    "unequal_buckets": (0.235231, 0.698505, 7.1e-9, 7.3e-9, -5.5e-6, 1.4e-5),
}

# Figure 1 table (Section 5.4): price change per unit relative shift at the printed month coordinates
VEGA_X = (1.0, 2.5, 3.8, 5.0, 6.3, 7.5, 8.8, 10.0, 11.3, 12.5)
VEGA_TABLE = {
    ("call", "HL"): (-0.014, -0.010, -0.011, -0.011, -0.010, -0.005, -0.004, -0.004, -0.005, -0.002),
    ("call", "LH"): (-0.025, -0.018, -0.016, -0.013, -0.010, -0.022, -0.009, -0.007, -0.004, -0.003),
    ("digital", "HL"): (-0.073, -0.050, -0.053, -0.053, -0.050, -0.028, -0.028, -0.028, -0.020, 0.000),
    ("digital", "LH"): (-0.149, -0.095, -0.073, -0.050, -0.055, -0.073, -0.050, -0.028, -0.025, -0.020),
}
# Figure 1 values per month (months 1..12) for the survival-contingent Call and digital, K_A = 0.5
VEGA_MONTHLY = {
    ("call", "HL"): (-0.017, -0.010, -0.009, -0.008, -0.009, -0.011, -0.004, -0.005, -0.005, -0.004, -0.003, -0.002),
    ("call", "LH"): (-0.025, -0.019, -0.017, -0.014, -0.012, -0.009, -0.023, -0.015, -0.010, -0.007, -0.005, -0.004),
    ("digital", "HL"): (-0.080, -0.050, -0.045, -0.043, -0.045, -0.050, -0.020, -0.020, -0.020, -0.018, -0.016, -0.014),
    ("digital", "LH"): (-0.150, -0.100, -0.085, -0.070, -0.055, -0.035, -0.080, -0.050, -0.035, -0.025, -0.022, -0.020),
}
# Section 5.4 bump study: bump -> largest discrepancy between analytic and central-difference vegas
VEGA_BUMP_DISCREPANCY = {1e-2: 5.2e-6, 1e-3: 5.1e-8, 1e-4: 1.5e-8}

# Table 4 (Appendix A): (basis, M) -> errors of Xi at xi = pi, 16pi, 64pi, 128pi
TABLE4 = {
    ("plain", 24): (4.4e-4, 2.4e-4, 4.2e-4, 5.8e-4), ("plain", 48): (2.9e-5, 3.1e-5, 4.3e-5, 6.0e-5),
    ("plain", 96): (9.2e-6, 4.3e-6, 9.4e-6, 1.3e-5), ("plain", 144): (6.7e-7, 6.0e-7, 5.1e-7, 6.1e-7),
    ("enriched", 24): (2.6e-7, 3.3e-6, 3.3e-5, 9.4e-5), ("enriched", 48): (8.1e-9, 2.8e-7, 2.3e-6, 6.7e-6),
    ("enriched", 96): (1.2e-9, 9.4e-9, 7.0e-8, 2.0e-7), ("enriched", 144): (5.5e-11, 6.8e-10, 4.2e-9, 1.1e-8),
}

# Table 5 (Appendix A): (basis, M) -> errors of Xi at xi = pi, 4pi, 16pi, 64pi, 128pi against enriched M = 192
TABLE5 = {
    ("plain", 48): (8.7e-6, 3.4e-5, 1.1e-4, 3.9e-4, 7.6e-4), ("plain", 96): (2.3e-6, 5.2e-6, 1.5e-5, 5.0e-5, 9.4e-5),
    ("enriched", 24): (1.5e-7, 4.5e-7, 1.5e-6, 5.1e-5, 2.8e-4), ("enriched", 48): (7.7e-9, 2.7e-8, 1.3e-7, 7.5e-7, 6.0e-6),
    ("enriched", 96): (3.4e-10, 1.2e-9, 6.2e-9, 4.2e-8, 1.4e-7),
}

# Residual bound of Section 4.2 for M = 48 at xi = pi, 16pi, 64pi: (bound, H1 error)
RESIDUAL_ENRICHED = ((0.061, 8.1e-9), (0.067, 1.7e-7), (0.109, 1.1e-6))
RESIDUAL_PLAIN = ((0.13, 2.1e-5), (0.35, 4.7e-5), (0.68, 1.4e-4))
