"""Terminal portfolio ladder on the 2026 panel.
Run: python cli_ladder.py --holdings "SFBT:10000,BNA:5000,BIAT:5000,ATB:3000"
Suspect-data tickers are excluded from the ladder unless --include-suspect.
"""
import argparse, json
import numpy as np
from config import ROOT, SEED
from exit_lib import sample_value, exit_card, ladder

d = json.loads((ROOT / "outputs" / "panel_exit_2026.json").read_text())
res = np.array(d["residuals"]); meta = d["meta"]
ap = argparse.ArgumentParser()
ap.add_argument("--holdings", type=str, default="")
ap.add_argument("--cap", type=float, default=0.15)
ap.add_argument("--include-suspect", action="store_true")
a = ap.parse_args()

if a.holdings:
    holdings = {k.strip().upper(): float(v) for k, v in
                (kv.split(":") for kv in a.holdings.split(","))}
else:
    clean = [t for t in meta if not meta[t]["suspect"]]
    top = sorted(clean, key=lambda t: -meta[t]["pred"])[:4]
    holdings = dict(zip(top, [10000, 5000, 5000, 3000]))

missing = [t for t in holdings if t not in meta]
sus = [t for t in holdings if t in meta and meta[t]["suspect"] and not a.include_suspect]
if missing: print("not scored:", missing)
if sus: print("EXCLUDED (data-suspect, use --include-suspect to override):", sus)
holdings = {t: v for t, v in holdings.items() if t in meta and (a.include_suspect or not meta[t]["suspect"])}
cards = {t: exit_card(X, sample_value(m["pred"], res, seed=SEED), m["vol20"],
                      m["amihud20"] if m["amihud20"] is not None else np.nan,
                      cap=a.cap, freq=m["freq"])
         for t, X in holdings.items() for m in [meta[t]]}

print(f"=== BVMT exit risk @ {d['date']} | cap={a.cap:.0%} | conformal n={d['n_calib']} ===")
for t, X in holdings.items():
    c = cards[t]
    s50 = c["sessions_p50"] if c["sessions_p50"] is not None else "TRAPPED"
    s90 = c["sessions_p90"] if c["sessions_p90"] is not None else "TRAPPED"
    print(f"{t:6s} {X:>9.0f} TND | exit p50={s50} p90={s90} | "
          f"P(1/5/10)={c['p_exit_by']['1']:.2f}/{c['p_exit_by']['5']:.2f}/{c['p_exit_by']['10']:.2f}")
lad = ladder(holdings, cards)
print("\nLADDER (share exitable):")
for h, v in lad.items(): print(f"  {h:>2} sessions: {v:.2%}")
print(f"  trapped beyond 10: {1 - lad[10]:.2%}")