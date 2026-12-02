"""Single source of truth for reconciliation and numeric-repair tolerances.

Never loosen tolerances here to inflate pass rates. Every constant has a
documented domain justification.
"""

# Integer rounding tolerance between p22 TOTAL and sum(p7 groups 11,12,99) (e.g. 5179003 vs 5179004)
RECON_ABS_TOL = 1

# Floating-point safety floor for large TND sums (1e-6 * expected)
RECON_REL_TOL = 1e-6

# Hard gate check prefixes: A=sector sum, C=TOTAL vs p7(11+12+99), D=p7 Total vs p2, E=group sum, Z=empty/error
GATE_TAGS = ("A", "C", "D", "E", "Z")

# R1: qty * VWAP vs value_tnd relative tolerance (discrete tick rounding and small fee/tick variance)
R1_VWAP_REL_TOL = 0.025

# R2: VWAP_veille(D) vs VWAP(D-1) relative tolerance (3-decimal display rounding)
R2_VWAP_VEILLE_REL_TOL = 0.005

# R3: var_du_jour (%) vs (close(D)/close(D-1) - 1)*100 absolute tolerance (2-decimal percentage rounding)
R3_VAR_ABS_TOL = 0.03

# R4: YTD delta (YTD(D) - YTD(D-1)) vs day qty/value absolute tolerance (integer rounding)
R4_YTD_ABS_TOL = 2
