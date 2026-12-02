# InvestIQ · Module 2 — Report v2
Liquidity-adjusted exit risk for the BVMT. Deterministic orchestration; LLMs only as callers.

## 1 · Layer 1 — Perception (image-only PDFs)
- PDFs 123 | extracted 117 | missing JSON 6
- Reconciliation gate (A,C,D,E) passing: **3** | non-equity/empty: 7 | failing: 107
- Limitation: group/sector metadata damage on failing dates (VLM column misreads).
  Self-healing retry loop built + validated; full re-extraction queued for week 2 (API quota).
- Canonicalization: 490 raw mnemos -> 127 canonical equities; 92 equity sessions.

## 2 · Layer 3 — Forecast ablation (Kaggle 2010-2022, test=2022)
| h | model | MAE(log) | sp_daily | cov80 | cov90 |
|---|---|---|---|---|---|
| 1 | persistence | 2.2728 | 0.7629 | – | – |
| 1 | lgbm | 2.2507 | 0.7745 | – | – |
| 1 | chronos | 2.1209 | 0.7644 | – | – |
| 1 | stacked+conformal | 2.2678 | 0.7708 | 0.787 | 0.893 |
| 1 | chronos-native 80% | – | – | 0.745 | – |
| 5 | persistence | 1.4167 | 0.8762 | – | – |
| 5 | lgbm | 1.3774 | 0.8835 | – | – |
| 5 | chronos | 1.4599 | 0.8798 | – | – |
| 5 | stacked+conformal | 1.3794 | 0.8848 | 0.791 | 0.893 |
| 5 | chronos-native 80% | – | – | 0.904 | – |
| 10 | persistence | 1.2560 | 0.9004 | – | – |
| 10 | lgbm | 1.2185 | 0.9053 | – | – |
| 10 | chronos | 1.3558 | 0.9050 | – | – |
| 10 | stacked+conformal | 1.1946 | 0.9099 | 0.792 | 0.889 |
| 10 | chronos-native 80% | – | – | 0.934 | – |
| 20 | persistence | 1.1809 | 0.9143 | – | – |
| 20 | lgbm | 1.1381 | 0.9171 | – | – |
| 20 | chronos | 1.3236 | 0.9216 | – | – |
| 20 | stacked+conformal | 1.0996 | 0.9238 | 0.784 | 0.886 |
| 20 | chronos-native 80% | – | – | 0.948 | – |

Reading: stacked+conformal ≈ nominal coverage (0.78-0.79 / 0.89); chronos-native intervals
mis-cover (too narrow short-h, too wide long-h) -> conformal adds real calibration value.

## 3 · Layer 3 — 2026 panel exit risk (target domain)
- Date 2026-10-27 | scored 71 tickers | panel-domain conformal n=278, q80=1.828, q90=2.591 (log space)
| ticker | TND | p50 | p90 | P(1) | P(5) | P(10) | impact TND | horizon risk TND |
|---|---|---|---|---|---|---|---|---|
| SFBT | 10000 | 1 | 2 | 0.88 | 0.95 | 0.98 | 0.0004 | 301.3 |
| BNA | 5000 | 4 | 29 | 0.11 | 0.61 | 0.77 | 0.0006 | 74.7 |
| BIAT | 5000 | 3 | 17 | 0.26 | 0.74 | 0.85 | 0.0001 | 80.4 |
| ATB | 3000 | 3 | 17 | 0.25 | 0.73 | 0.85 | 0.0064 | 171.5 |
- Portfolio ladder: 1 session 49.72% | 5 sessions 80.26% | 10 sessions 88.93% | trapped>10 11.07%

## 4 · Layer 2 & Multimodal Fusion Ablation (2026 target panel)
- Daily context sessions: 119 | VLM-enriched chart/flow sessions: 11
- Walk-forward H=5 (train=481, calib=582, test=498):
| model | MAE(log) | sp_daily |
|---|---|---|
| kaggle_stacker | 1.7967 | 0.7941 |
| ts_adapter | 2.1523 | 0.7570 |
| multimodal_fused | 2.1956 | 0.7448 |
- Conformal cov80: global=0.755 | regime-conditioned=0.777

## 5 · Tool-Calling LLM Analyst & Grounded Judge
- Latest memo model: `ollama/gemma3:4b` | tool_calls=5 | numeric_ok=True
- Judge calibration means (/15): {'llm_memo': 14.0, 'perturbed_adversarial': 9.0}

## 6 · Methodology notes / limitations
- Sessions are integer CALENDAR sessions: ceil(ceil(X/(cap*V))/freq); freq = observed share of
  last 20 sessions. Missing extraction rows lower freq -> longer calendar exit (documented, not hidden).
- Risk params (vol, Amihud) from clean Kaggle history; panel used for value levels only.
- Impact = Amihud*order (rough linear proxy); horizon risk = z*sigma*sqrt(sessions)*X (constant vol,
  ignores own impact). Both labeled rough estimates.
- 2023-2025 gap between Kaggle and PDF panel handled by target-domain conformal calibration.
- Conformal = marginal coverage under exchangeability; time-series caveat stated.
- Local RapidOCR + Ollama (`gemma3:4b`) hybrid pipeline replaces throttled free-tier VLM APIs.

## 7 · Next / calibration queue
- Batch-heal remaining dates with `python self_heal.py --heal --engine hybrid --provider ollama`;
- Backfill `extract_context.py --extract-all --provider ollama` and fill `outputs/human_labels.csv` for `--validate`.