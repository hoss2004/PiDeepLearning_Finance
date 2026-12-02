# Blockers

- **T4 (`tests/test_golden_20261027.py`)**: Stopped after 2 attempts per Rule 6. On the dense 1-page `2026-10-27` PDF (5.5pt font), RapidOCR read `DH` `trades=9` (expected `39`, dropped leading `3`) and `AGRO ALIMENTAIRE ET BOISSONS` subtotal `trades=239` (expected `233`), preventing deterministic R5 `trades` disambiguation without a higher-DPI or dedicated single-column numeric pass.
- **T6 (2026 fused evaluation)**: Not trained/evaluated on the 2026 panel because only 3 gate-passing dates are available, insufficient for an embargoed H=5 train/calib/test split. `eval_2026.json` reports historical benchmarks and marks the legacy fusion result non-comparable.
