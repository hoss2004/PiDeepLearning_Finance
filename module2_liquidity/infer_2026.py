"""Step 10 v3: observed-only features, Kaggle risk params, session-based trading freq,
integer calendar sessions. No API calls. Run: python infer_2026.py
"""
import json
import numpy as np, pandas as pd, torch, lightgbm as lgb
from chronos import ChronosBoltPipeline
from config import ROOT, SEED
from exit_lib import sample_value, exit_card, ladder

H = 20
FEAT = ["lv_ma5", "lv_ma10", "lv_ma20", "zr5", "zr10", "zr20", "vol10", "vol20", "lag1", "lag5"]
META = ["pred_persist", "pred_lgbm", "pred_chronos"]

p = pd.read_csv(ROOT / "data" / "processed" / "panel_equities.csv", parse_dates=["date"])
p = p.sort_values(["ticker", "date"]).reset_index(drop=True)   # OBSERVED rows only
p["ret"] = p.groupby("ticker").close.pct_change().clip(-0.3, 0.3)
p["logv"] = np.log1p(p.value_tnd)
p["zero"] = (p.trades.fillna(0) == 0).astype(int)
g = p.groupby("ticker", group_keys=False)
for w in (5, 10, 20):
    p[f"lv_ma{w}"] = g.logv.transform(lambda s: s.rolling(w, min_periods=max(3, w // 2)).mean())
    p[f"zr{w}"] = g.zero.transform(lambda s: s.rolling(w, min_periods=max(3, w // 2)).mean())
for w in (10, 20):
    p[f"vol{w}"] = g.ret.transform(lambda s: s.rolling(w, min_periods=max(5, w // 2)).std())
p["lag1"] = g.logv.shift(1); p["lag5"] = g.logv.shift(5)
p["y20"] = g.logv.transform(lambda s: s.iloc[::-1].rolling(H, min_periods=H).mean().iloc[::-1].shift(-1))

# trading frequency over trailing 20 PANEL SESSIONS (not calendar days)
cal = np.sort(p.date.unique())
win_start = {d: cal[max(0, i - 19)] for i, d in enumerate(cal)}
freq = {}
for t, gg in p.groupby("ticker"):
    ds = gg.date.to_numpy()
    freq[t] = {d: (np.searchsorted(ds, d, "right") -
                   np.searchsorted(ds, win_start[d], "left")) / 20.0 for d in ds}
p["freq"] = [freq[r.ticker][r.date] for r in p.itertuples(index=False)]

# risk params from CLEAN Kaggle history
k = pd.read_csv(ROOT / "data" / "processed" / "train_frame.csv", parse_dates=["date"])
k = k.sort_values(["ticker", "date"])
k["amihud_raw"] = k.ret.abs() / k.value_tnd.where(k.value_tnd > 0)
ka = k.groupby("ticker").amihud_raw.transform(lambda s: s.rolling(20, min_periods=10).mean())
k["amihud20"] = ka.clip(upper=100 * ka.replace([np.inf, -np.inf], np.nan).max())
risk = k.groupby("ticker").last()[["vol20", "amihud20"]]

lgbm = lgb.Booster(model_file=str(ROOT / "models" / "lgbm_h20.txt"))
stacker = lgb.Booster(model_file=str(ROOT / "models" / "stacker_h20.txt"))
pipe = ChronosBoltPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cpu")
series = {t: gg.sort_values("date").logv.to_numpy() for t, gg in p.groupby("ticker")}
pos = {t: {d: i for i, d in enumerate(gg.sort_values("date").date)} for t, gg in p.groupby("ticker")}

def chronos_batch(origins):
    ctxs = [torch.tensor(series[t][max(0, pos[t][d] - 512):pos[t][d]], dtype=torch.float32)
            for t, d in origins]
    out = np.full(len(origins), np.nan)
    for b in range(0, len(ctxs), 256):
        q, _ = pipe.predict_quantiles(inputs=ctxs[b:b + 256], prediction_length=H,
                                      quantile_levels=[0.1, 0.5, 0.9])
        q = q.numpy()
        for j in range(len(origins[b:b + 256])):
            out[b + j] = q[j, :H, 1].mean()
    return out

def predict(frame):
    origins = list(frame[["ticker", "date"]].itertuples(index=False, name=None))
    frame = frame.copy()
    frame["pred_persist"] = frame["lv_ma20"]
    frame["pred_lgbm"] = lgbm.predict(frame[FEAT].to_numpy())
    frame["pred_chronos"] = chronos_batch(origins)
    frame["pred_stack"] = stacker.predict(frame[META].to_numpy())
    return frame

calib = predict(p.dropna(subset=FEAT + ["y20"]))
res_signed = (calib["y20"] - calib["pred_stack"]).to_numpy()
n = len(res_signed)
q80 = float(np.quantile(np.abs(res_signed), min(1.0, (n + 1) * 0.80 / n)))
q90 = float(np.quantile(np.abs(res_signed), min(1.0, (n + 1) * 0.90 / n)))
print(f"panel-domain conformal: n={n} | q80={q80:.3f} q90={q90:.3f}")

last_date = p.date.max()
final = predict(p[p.date == last_date].dropna(subset=FEAT))
meta, suspect = {}, []
for r in final.itertuples(index=False):
    kr = risk.loc[r.ticker] if r.ticker in risk.index else None
    vol = float(kr.vol20) if kr is not None and np.isfinite(kr.vol20) else float(r.vol20)
    amh = float(kr.amihud20) if kr is not None and np.isfinite(kr.amihud20) else np.nan
    bad = (vol > 0.5) or (np.isfinite(amh) and amh > 0.05) or (r.freq < 0.2)
    if bad: suspect.append(r.ticker)
    meta[r.ticker] = {"pred": float(r.pred_stack), "vol20": vol,
                      "amihud20": amh if np.isfinite(amh) else None,
                      "freq": float(r.freq), "suspect": bool(bad)}
out = {"date": str(last_date.date()), "n_calib": n, "q80": q80, "q90": q90,
       "residuals": res_signed.tolist(), "meta": meta, "suspect": suspect}
(ROOT / "outputs" / "panel_exit_2026.json").write_text(json.dumps(out))
print(f"scored {len(meta)} tickers @ {last_date.date()} | data-suspect: {suspect}")

clean = [t for t in meta if not meta[t]["suspect"]]
top = sorted(clean, key=lambda t: -meta[t]["pred"])[:4]
holdings = dict(zip(top, [10000, 5000, 5000, 3000]))
cards = {t: exit_card(X, sample_value(m["pred"], res_signed, seed=SEED), m["vol20"],
                      m["amihud20"] if m["amihud20"] is not None else np.nan, freq=m["freq"])
         for t, X in holdings.items() for m in [meta[t]]}
print("\n=== 2026 EXIT CARDS (default clean portfolio) ===")
for t, X in holdings.items():
    c = cards[t]
    obs_med = float(p.loc[p.ticker == t, "value_tnd"].median())
    print(f"{t:6s} X={X:>6} | p50={c['sessions_p50']} p90={c['sessions_p90']} | "
          f"P1={c['p_exit_by']['1']:.2f} | freq={meta[t]['freq']:.2f} | "
          f"observed median value={obs_med:,.0f} vs forecast={np.expm1(meta[t]['pred']):,.0f} | "
          f"impact={c['impact_tnd']:.4f} | risk={c['horizon_risk_tnd']:.1f}")
lad = ladder(holdings, cards)
print("\n=== LADDER ===")
for h, v in lad.items(): print(f"  {h:>2} sessions: {v:.2%}")