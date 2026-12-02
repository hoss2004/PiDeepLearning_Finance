"""Assemble REPORT_v2.md from saved artifacts (no API calls).
Run: python make_report.py
"""
import json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from config import ROOT, HORIZONS
from self_heal import check_result, gate_fails, OUT as EXTRACTED, RAW
from exit_lib import sample_value, exit_card, ladder

L = []
def w(s=""): L.append(s)

def sp_daily(frame, col, y):
    return frame.groupby("date").apply(
        lambda x: spearmanr(x[col], x[y]).statistic
        if len(x) > 5 and x[col].nunique() > 2 else np.nan).mean()

w("# InvestIQ · Module 2 — Report v2")
w("Liquidity-adjusted exit risk for the BVMT. Deterministic orchestration; LLMs only as callers.")
w("")
w("## 1 · Layer 1 — Perception (image-only PDFs)")
pdfs = sorted(p.stem.replace("fr-physionomie-seance-", "") for p in RAW.glob("fr-physionomie-seance-*.pdf"))
have = sorted(p.stem for p in EXTRACTED.glob("*.json"))
missing = [d for d in pdfs if d not in have]
gp = 0
non_eq = 0
for d in have:
    try:
        obj = json.loads((EXTRACTED / f"{d}.json").read_text(encoding="utf-8"))
        if obj.get("report_type", "standard") != "standard":
            non_eq += 1
        elif not gate_fails(check_result(obj)):
            gp += 1
    except Exception:
        pass
w(f"- PDFs {len(pdfs)} | extracted {len(have)} | missing JSON {len(missing)}")
w(f"- Reconciliation gate (A,C,D,E) passing: **{gp}** | non-equity/empty: {non_eq} | failing: {len(have)-gp-non_eq}")
w("- Limitation: group/sector metadata damage on failing dates (VLM column misreads).")
w("  Self-healing retry loop built + validated; full re-extraction queued for week 2 (API quota).")
raw = pd.read_csv(ROOT / "data" / "processed" / "daily_panel.csv")
eq = pd.read_csv(ROOT / "data" / "processed" / "panel_equities.csv", parse_dates=["date"])
w(f"- Canonicalization: {raw.ticker.nunique()} raw mnemos -> {eq.ticker.nunique()} canonical equities; "
  f"{eq.date.nunique()} equity sessions.")
w("")
w("## 2 · Layer 3 — Forecast ablation (Kaggle 2010-2022, test=2022)")
w("| h | model | MAE(log) | sp_daily | cov80 | cov90 |")
w("|---|---|---|---|---|---|")
ch = pd.read_csv(ROOT / "outputs" / "chronos_preds.csv", parse_dates=["date"])
for h in HORIZONS:
    te = pd.read_csv(ROOT / "outputs" / f"preds_test_h{h}.csv", parse_dates=["date"])
    st = pd.read_csv(ROOT / "outputs" / f"preds_test_h{h}_stacked.csv", parse_dates=["date"])
    te = te.merge(ch[ch.h == h], on=["date", "ticker"], how="left")
    y = f"y{h}"
    for name, col in [("persistence", "pred_persist"), ("lgbm", "pred_lgbm"), ("chronos", "pred_chronos")]:
        w(f"| {h} | {name} | {(te[col]-te[y]).abs().mean():.4f} | {sp_daily(te,col,y):.4f} | – | – |")
    c80 = ((st[y] >= st.lo80) & (st[y] <= st.hi80)).mean()
    c90 = ((st[y] >= st.lo90) & (st[y] <= st.hi90)).mean()
    w(f"| {h} | stacked+conformal | {(st[y]-st.pred_stack).abs().mean():.4f} | "
      f"{sp_daily(st,'pred_stack',y):.4f} | {c80:.3f} | {c90:.3f} |")
    cn = ((te[y] >= te.ch_q10) & (te[y] <= te.ch_q90)).mean()
    w(f"| {h} | chronos-native 80% | – | – | {cn:.3f} | – |")
w("")
w("Reading: stacked+conformal ≈ nominal coverage (0.78-0.79 / 0.89); chronos-native intervals")
w("mis-cover (too narrow short-h, too wide long-h) -> conformal adds real calibration value.")
w("")
w("## 3 · Layer 3 — 2026 panel exit risk (target domain)")
d = json.loads((ROOT / "outputs" / "panel_exit_2026.json").read_text())
res = np.array(d["residuals"]); meta = d["meta"]
w(f"- Date {d['date']} | scored {len(meta)} tickers | panel-domain conformal n={d['n_calib']}, "
  f"q80={d['q80']:.3f}, q90={d['q90']:.3f} (log space)")
hold = {"SFBT": 10000, "BNA": 5000, "BIAT": 5000, "ATB": 3000}
cards = {t: exit_card(X, sample_value(m["pred"], res, seed=7), m["vol20"],
                      m["amihud20"] if m["amihud20"] is not None else np.nan, freq=m["freq"])
         for t, X in hold.items() for m in [meta[t]]}
w("| ticker | TND | p50 | p90 | P(1) | P(5) | P(10) | impact TND | horizon risk TND |")
w("|---|---|---|---|---|---|---|---|---|")
for t, X in hold.items():
    c = cards[t]
    w(f"| {t} | {X} | {c['sessions_p50']} | {c['sessions_p90']} | {c['p_exit_by']['1']:.2f} | "
      f"{c['p_exit_by']['5']:.2f} | {c['p_exit_by']['10']:.2f} | {c['impact_tnd']:.4f} | "
      f"{c['horizon_risk_tnd']:.1f} |")
lad = ladder(hold, cards)
w(f"- Portfolio ladder: 1 session {lad[1]:.2%} | 5 sessions {lad[5]:.2%} | 10 sessions {lad[10]:.2%} | "
  f"trapped>10 {1-lad[10]:.2%}")
w("")
w("## 4 · Layer 2 & Multimodal Fusion Ablation (2026 target panel)")
ctx_csv = ROOT / "data" / "processed" / "daily_context.csv"
if ctx_csv.exists():
    cdf = pd.read_csv(ctx_csv)
    vlm_n = int(cdf["liquidity_regime"].notna().sum()) if "liquidity_regime" in cdf.columns else 0
    w(f"- Daily context sessions: {len(cdf)} | VLM-enriched chart/flow sessions: {vlm_n}")
abl_p = ROOT / "outputs" / "multimodal_ablation.json"
if abl_p.exists():
    abl = json.loads(abl_p.read_text(encoding="utf-8"))
    w(f"- Walk-forward H={abl.get('horizon')} (train={abl.get('n_train')}, calib={abl.get('n_calib')}, test={abl.get('n_test')}):")
    w("| model | MAE(log) | sp_daily |")
    w("|---|---|---|")
    for m in abl.get("metrics", []):
        w(f"| {m['model']} | {m['mae_log']:.4f} | {m['sp_daily']:.4f} |")
    cf = abl.get("conformal", {})
    if cf:
        w(f"- Conformal cov80: global={cf.get('cov80_global')} | regime-conditioned={cf.get('cov80_regime_conditioned')}")

w("")
w("## 5 · Tool-Calling LLM Analyst & Grounded Judge")
memos_p = ROOT / "outputs" / "analyst_memos.json"
if memos_p.exists():
    memos = json.loads(memos_p.read_text(encoding="utf-8"))
    if memos:
        last_m = memos[-1]
        w(f"- Latest memo model: `{last_m.get('model')}` | tool_calls={last_m.get('tool_calls')} | numeric_ok={last_m.get('numeric_ok')}")
j_p = ROOT / "outputs" / "judge_scores.csv"
if j_p.exists():
    jdf = pd.read_csv(j_p)
    if len(jdf):
        means = jdf.groupby("variant")["judge_total"].mean().round(2).to_dict()
        w(f"- Judge calibration means (/15): {means}")

w("")
w("## 6 · Methodology notes / limitations")
w("- Sessions are integer CALENDAR sessions: ceil(ceil(X/(cap*V))/freq); freq = observed share of")
w("  last 20 sessions. Missing extraction rows lower freq -> longer calendar exit (documented, not hidden).")
w("- Risk params (vol, Amihud) from clean Kaggle history; panel used for value levels only.")
w("- Impact = Amihud*order (rough linear proxy); horizon risk = z*sigma*sqrt(sessions)*X (constant vol,")
w("  ignores own impact). Both labeled rough estimates.")
w("- 2023-2025 gap between Kaggle and PDF panel handled by target-domain conformal calibration.")
w("- Conformal = marginal coverage under exchangeability; time-series caveat stated.")
w("- Local RapidOCR + Ollama (`gemma3:4b`) hybrid pipeline replaces throttled free-tier VLM APIs.")
w("")
w("## 7 · Next / calibration queue")
w("- Batch-heal remaining dates with `python self_heal.py --heal --engine hybrid --provider ollama`;")
w("- Backfill `extract_context.py --extract-all --provider ollama` and fill `outputs/human_labels.csv` for `--validate`.")

(ROOT / "REPORT_v2.md").write_text("\n".join(L), encoding="utf-8")
print("wrote REPORT_v2.md")
print("\n".join(L[:14]))