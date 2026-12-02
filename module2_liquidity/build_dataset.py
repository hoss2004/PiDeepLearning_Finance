"""Harmonize panel + Kaggle into one leak-free training frame.
v3: + canonicalization map applied before coverage audit / save.
Run: python canonicalize.py  then  python build_dataset.py
"""
import json
import numpy as np, pandas as pd
from config import ROOT, PANEL, KAGGLE_DIR, HORIZONS

EQ_GROUPS = {11.0, 12.0, 99.0}

def fr_num(s):
    return pd.to_numeric(
        s.astype(str).str.replace("\u202f", "", regex=False)
                     .str.replace("\xa0", "", regex=False)
                     .str.replace(" ", "", regex=False)
                     .str.replace("%", "", regex=False)
                     .str.replace(",", ".", regex=False),
        errors="coerce")

# ---- Layer 1 output ----
p = pd.read_csv(PANEL)
p["close_raw"] = p["close"]
p["close"] = fr_num(p["close_raw"]); p["change_pct"] = fr_num(p["change_pct"])
p["ticker"] = p.ticker.str.strip().str.upper()
print("panel rows:", len(p), "| tickers:", p.ticker.nunique(), "| dates:", p.date.nunique())

eqmask = p.group.isin(EQ_GROUPS)
ok_re = p.ticker.str.match(r"^[A-Z]{2,8}$")
eq = p[eqmask & ok_re].copy()
print("equity rows dropped by regex:", int((eqmask & ~ok_re).sum()),
      p.loc[eqmask & ~ok_re, "ticker"].value_counts().head(8).to_dict())

# rescue NaN-group rows whose ticker is a known Kaggle equity
known = set(pd.read_csv(KAGGLE_DIR / "sotcks_list.csv").ticker.str.strip().str.upper())
resc = p[p.group.isna() & p.ticker.isin(known)]
print("rescued NaN-group rows:", len(resc))
eq = pd.concat([eq, resc])

# ---- v3: apply the audited canonicalization map (variant -> official) ----
mp = ROOT / "ticker_map.json"
if mp.exists():
    m = json.loads(mp.read_text())
    before = eq.ticker.nunique()
    eq["ticker"] = eq.ticker.map(m).fillna(eq.ticker)
    dup = int(eq.duplicated(["date", "ticker"]).sum())
    eq = eq.drop_duplicates(["date", "ticker"], keep="last")
    print("canonicalized:", before, "->", eq.ticker.nunique(),
          "| same-day dupes dropped:", dup)

fail = eq.close.isna() & eq.close_raw.notna()
print("equity close parse-fail share:", round(fail.mean(), 4))
print("sample failed raw closes:", eq.loc[fail, "close_raw"].head(8).tolist())
print("equity rows:", len(eq), "| equity tickers:", eq.ticker.nunique())

# coverage audit: which sessions have NO equity rows?
per_date = eq.groupby("date").size()
missing = [d for d in sorted(p.date.unique()) if d not in per_date.index]
print("equity dates:", len(per_date), "| bond-only sessions:", len(missing))
print("missing first/last:", missing[:3], missing[-3:])
(ROOT / "outputs").mkdir(exist_ok=True)
(ROOT / "outputs" / "equity_missing_dates.json").write_text(json.dumps(missing))
eq.to_csv(ROOT / "data" / "processed" / "panel_equities.csv", index=False)

# ---- Kaggle: dedupe -> value proxy -> explicit zero days ----
k = pd.read_csv(KAGGLE_DIR / "ALL_DATA.csv", parse_dates=["Date"])
k.columns = k.columns.str.lower()
print("kaggle duplicate (ticker,date) rows:", int(k.duplicated(["ticker", "date"]).sum()))
k = k.drop_duplicates(["ticker", "date"], keep="last").sort_values(["ticker", "date"])
first, last = k.groupby("ticker").date.min(), k.groupby("ticker").date.max()
k["value_tnd"] = k.close * k.volume                      # PROXY: no value column
cal = np.sort(k.date.unique())
idx = pd.MultiIndex.from_product([k.ticker.unique(), cal], names=["ticker", "date"])
k = k.set_index(["ticker", "date"]).reindex(idx).reset_index()
k = k[(k.date >= k.ticker.map(first)) & (k.date <= k.ticker.map(last))]
k["volume"] = k.volume.fillna(0); k["value_tnd"] = k.value_tnd.fillna(0)
k["close"] = k.groupby("ticker").close.ffill()
k["zero"] = (k.volume == 0).astype(int)
print("kaggle rows:", len(k), "| zero-day share:", round(k.zero.mean(), 3))

# ---- features (past-only) + forward targets ----
k["ret"] = k.groupby("ticker").close.pct_change()
k["logv"] = np.log1p(k.value_tnd)
g = k.groupby("ticker", group_keys=False)
for w in (5, 10, 20):
    k[f"lv_ma{w}"] = g.logv.transform(lambda s: s.rolling(w, min_periods=max(3, w//2)).mean())
    k[f"zr{w}"]   = g.zero.transform(lambda s: s.rolling(w, min_periods=max(3, w//2)).mean())
for w in (10, 20):
    k[f"vol{w}"] = g.ret.transform(lambda s: s.rolling(w, min_periods=max(5, w//2)).std())
k["lag1"] = g.logv.shift(1); k["lag5"] = g.logv.shift(5)
for h in HORIZONS:   # y_h = mean log1p(value) over NEXT h sessions
    k[f"y{h}"] = g.logv.transform(
        lambda s: s.iloc[::-1].rolling(h, min_periods=h).mean().iloc[::-1].shift(-1))

k["split"] = np.where(k.date <= "2019-12-31", "fit",
             np.where(k.date <= "2020-12-31", "es",
             np.where(k.date <= "2021-12-31", "calib", "test")))
k.to_csv(ROOT / "data" / "processed" / "train_frame.csv", index=False)
print("split counts:\n" + k.split.value_counts().to_string())
ov = sorted(set(eq.ticker) & set(k.ticker))
print("overlap tickers:", len(ov))
print("panel-only (no Kaggle history):", sorted(set(eq.ticker) - set(k.ticker)))