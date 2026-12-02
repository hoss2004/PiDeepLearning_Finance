# Agent Changelog

- **T0**: Created branch `fix/identity-repair-eval`, added `*.key` to `.gitignore`, verified working tree has no hardcoded secrets, logged `f54eecb` `sk-or-` history match in `SECURITY_REPORT.md`.
- **T1**: Added `config_gates.py` (tolerances + justifications) and `classify_dates.py` -> `data/processed/v3/date_status.csv` (123 PDFs: 110 `full_session`, 7 `no_equity_session`, 2 `abbreviated_bulletin`, 4 `missing_json`).
- **T2**: Built `build_master.py` -> `data/processed/v3/master_stocks.csv` (75 unique equities via row-position majority vote; ISO 6166 valid=74/75, Kaggle overlap=74/75).
- **T3**: Replaced fuzzy `canonicalize.py` with 5-tier closed-set canonicalization against `master_stocks.csv`; 485 raw mnemos -> 75 canonical equities (2,839 matched rows, 3,969 dropped to `unmatched_rows.csv`).
- **T4**: Built `repair_rows.py` (R1-R5 deterministic repair + `row_verified`), wired into `self_heal.py`, and added `tests/test_golden_20261027.py` (logged 2-attempt dense-font `DH` trades failure in `BLOCKERS.md`; `full_session` gate_before=3, gate_after=3).
- **T5**: Rebuilt `data/processed/v3/daily_panel.csv` using only gate-passing full sessions, preserved nulls, added per-row verification flags, and wrote `data_quality.json` (225 rows; 3/110 dates passed).
- **T6**: Added `eval_2026.py` and `outputs/v3/eval_2026.json` with an embargoed H=5 historical benchmark, hurdle metrics, rolling regime conformal coverage/5-day block-bootstrap CI, and feature-ablation limits; fused 2026 remains untestable with 3 verified dates.
- **T8**: Replaced analyst tool loops with four deterministic Python calls, a single fact-only text call plus at most one repair, and deterministic grounding-rate reporting with conclusion/time perturbations; matching judge/generator models are marked self-judged.
- **UI**: Added a loopback-only, dependency-free dashboard with animated work/status views, equity search, quality/evaluation summaries, artifact validation, and allowlisted offline tests.
