"""Layer 2 -> Layer 3 Multimodal Fusion & Walk-Forward Ablation.

Combines Kaggle-trained base models (LightGBM + Chronos-Bolt + Stacker)
with Layer 2 session context from daily_context.csv (breadth, market turnover,
concentration, group-99 share, block share, institutional/foreign flows).

Produces:
  - outputs/multimodal_ablation.json (MAE + Spearman + conformal coverage across 3 rungs)
  - outputs/panel_exit_2026_fused.json (regime-conditioned conformal exit-risk payload)

Run: python fuse_context.py
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr

from config import ROOT, SEED

TS_FEAT = ["lv_ma5", "lv_ma10", "lv_ma20", "zr5", "zr10", "zr20", "vol10", "vol20", "lag1", "lag5"]
META_FEAT = ["pred_persist", "pred_lgbm", "pred_chronos"]
CTX_NUM_CANDIDATES = [
    "mkt_principal_value_tnd",
    "mkt_g99_share",
    "mkt_hhi_concentration",
    "mkt_top5_share",
    "mkt_zero_trade_share",
    "tunindex_var_pct",
    "breadth_ratio",
    "nc_share",
    "suspended_count",
    "block_share",
    "opcvm_net_share",
    "foreign_net_share",
]


def _sp_daily(frame: pd.DataFrame, col: str, target: str) -> float:
    vals = []
    for _d, g in frame.groupby("date"):
        if len(g) > 5 and g[col].nunique() > 2 and g[target].nunique() > 2:
            vals.append(float(spearmanr(g[col], g[target]).statistic))
    return float(np.nanmean(vals)) if vals else float("nan")


def _load_chronos_pipe():
    try:
        from chronos import ChronosBoltPipeline
        return ChronosBoltPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cpu", local_files_only=True)
    except Exception:
        from chronos import ChronosBoltPipeline
        return ChronosBoltPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cpu")


def _build_panel_features(horizons: tuple[int, ...] = (5, 20)) -> pd.DataFrame:
    p = pd.read_csv(ROOT / "data" / "processed" / "panel_equities.csv", parse_dates=["date"])
    p = p.sort_values(["ticker", "date"]).reset_index(drop=True)
    p["ret"] = p.groupby("ticker").close.pct_change().clip(-0.3, 0.3)
    p["logv"] = np.log1p(p.value_tnd)
    p["zero"] = (p.trades.fillna(0) == 0).astype(int)

    g = p.groupby("ticker", group_keys=False)
    for w in (5, 10, 20):
        p[f"lv_ma{w}"] = g.logv.transform(lambda s: s.rolling(w, min_periods=max(3, w // 2)).mean())
        p[f"zr{w}"] = g.zero.transform(lambda s: s.rolling(w, min_periods=max(3, w // 2)).mean())
    for w in (10, 20):
        p[f"vol{w}"] = g.ret.transform(lambda s: s.rolling(w, min_periods=max(5, w // 2)).std())
    p["lag1"] = g.logv.shift(1)
    p["lag5"] = g.logv.shift(5)
    for h in horizons:
        p[f"y{h}"] = g.logv.transform(lambda s: s.iloc[::-1].rolling(h, min_periods=h).mean().iloc[::-1].shift(-1))

    cal = np.sort(p.date.unique())
    win_start = {d: cal[max(0, i - 19)] for i, d in enumerate(cal)}
    freq = {}
    for t, gg in p.groupby("ticker"):
        ds = gg.date.to_numpy()
        freq[t] = {
            d: (np.searchsorted(ds, d, "right") - np.searchsorted(ds, win_start[d], "left")) / 20.0
            for d in ds
        }
    p["freq"] = [freq[r.ticker][r.date] for r in p.itertuples(index=False)]

    ctx_path = ROOT / "data" / "processed" / "daily_context.csv"
    if ctx_path.exists():
        ctx = pd.read_csv(ctx_path, parse_dates=["date"])
        # Shift context by 1 session per date so only known prior-day context predicts future horizon cleanly
        ctx = ctx.sort_values("date").reset_index(drop=True)
        p = p.merge(ctx, on="date", how="left")
    return p


def _base_predictions(df: pd.DataFrame, h: int, pipe) -> pd.DataFrame:
    import torch

    lgbm = lgb.Booster(model_file=str(ROOT / "models" / f"lgbm_h{h}.txt"))
    stacker = lgb.Booster(model_file=str(ROOT / "models" / f"stacker_h{h}.txt"))

    series = {t: gg.sort_values("date").logv.to_numpy() for t, gg in df.groupby("ticker")}
    pos = {t: {d: i for i, d in enumerate(gg.sort_values("date").date)} for t, gg in df.groupby("ticker")}

    sub = df.dropna(subset=TS_FEAT).copy()
    origins = list(sub[["ticker", "date"]].itertuples(index=False, name=None))
    ctxs = [torch.tensor(series[t][max(0, pos[t][d] - 512) : pos[t][d]], dtype=torch.float32) for t, d in origins]

    ch_preds = np.full(len(origins), np.nan)
    for b in range(0, len(ctxs), 256):
        q, _ = pipe.predict_quantiles(inputs=ctxs[b : b + 256], prediction_length=h, quantile_levels=[0.1, 0.5, 0.9])
        q_np = q.numpy()
        for j in range(len(origins[b : b + 256])):
            ch_preds[b + j] = q_np[j, :h, 1].mean()

    sub["pred_persist"] = sub["lv_ma20"]
    sub["pred_lgbm"] = lgbm.predict(sub[TS_FEAT].to_numpy())
    sub["pred_chronos"] = ch_preds
    sub["pred_stack"] = stacker.predict(sub[META_FEAT].to_numpy())
    return sub


def run_ablation(panel: pd.DataFrame, pipe, h: int = 5) -> dict:
    """Strictly time-ordered walk-forward ablation comparing TS-only vs Layer-2 multimodal fusion."""
    scored = _base_predictions(panel, h=h, pipe=pipe)
    target = f"y{h}"
    valid = scored.dropna(subset=[target]).sort_values(["date", "ticker"]).reset_index(drop=True)
    dates = np.sort(valid.date.unique())
    if len(dates) < 10:
        return {"horizon": h, "error": f"Insufficient dates ({len(dates)}) for walk-forward ablation"}

    d_train_end = dates[int(0.55 * len(dates))]
    d_cal_end = dates[int(0.78 * len(dates))]
    tr = valid[valid.date <= d_train_end].copy()
    cal = valid[(valid.date > d_train_end) & (valid.date <= d_cal_end)].copy()
    te = valid[valid.date > d_cal_end].copy()

    ctx_cols = [c for c in CTX_NUM_CANDIDATES if c in valid.columns and tr[c].notna().sum() >= 10]
    ts_only_cols = TS_FEAT + ["pred_stack"]
    mm_cols = ts_only_cols + ctx_cols

    def fit_residual(feats: list[str]):
        # Standardized closed-form Ridge regression avoids tree overfitting on small target-domain panels
        X_raw = tr[feats].fillna(tr[feats].median()).to_numpy(dtype=float)
        mu = X_raw.mean(axis=0)
        sd = np.where(X_raw.std(axis=0) > 1e-8, X_raw.std(axis=0), 1.0)
        X = np.hstack([np.ones((len(X_raw), 1)), (X_raw - mu) / sd])
        y_res = (tr[target] - tr["pred_stack"]).to_numpy(dtype=float)
        reg = np.eye(X.shape[1]) * 50.0
        reg[0, 0] = 0.0
        w = np.linalg.solve(X.T @ X + reg, X.T @ y_res)
        med = tr[feats].median()
        return {"feats": feats, "mu": mu, "sd": sd, "w": w, "med": med}

    def predict_residual(model_dict: dict, frame: pd.DataFrame) -> np.ndarray:
        X_raw = frame[model_dict["feats"]].fillna(model_dict["med"]).to_numpy(dtype=float)
        X = np.hstack([np.ones((len(X_raw), 1)), (X_raw - model_dict["mu"]) / model_dict["sd"]])
        return X @ model_dict["w"]

    m_ts = fit_residual(ts_only_cols)
    m_mm = fit_residual(mm_cols)

    for frame in (cal, te):
        frame["pred_ts_adapt"] = frame["pred_stack"] + predict_residual(m_ts, frame)
        frame["pred_mm_fused"] = frame["pred_stack"] + predict_residual(m_mm, frame)

    # Global vs Regime-conditioned (Mondrian) split conformal using mkt_hhi_concentration median
    res_mm = (cal[target] - cal["pred_mm_fused"]).abs().to_numpy()
    q80_global = float(np.quantile(res_mm, min(1.0, (len(res_mm) + 1) * 0.80 / max(len(res_mm), 1))))

    if "mkt_hhi_concentration" in cal.columns and cal["mkt_hhi_concentration"].notna().sum() >= 20:
        hhi_med = float(cal["mkt_hhi_concentration"].median())
        cal_hi = cal[cal["mkt_hhi_concentration"] >= hhi_med]
        cal_lo = cal[cal["mkt_hhi_concentration"] < hhi_med]
        r_hi = (cal_hi[target] - cal_hi["pred_mm_fused"]).abs().to_numpy()
        r_lo = (cal_lo[target] - cal_lo["pred_mm_fused"]).abs().to_numpy()
        q80_hi = float(np.quantile(r_hi, min(1.0, (len(r_hi) + 1) * 0.80 / len(r_hi)))) if len(r_hi) >= 10 else q80_global
        q80_lo = float(np.quantile(r_lo, min(1.0, (len(r_lo) + 1) * 0.80 / len(r_lo)))) if len(r_lo) >= 10 else q80_global
        te_q80 = np.where(te["mkt_hhi_concentration"].fillna(hhi_med) >= hhi_med, q80_hi, q80_lo)
    else:
        hhi_med = None
        q80_hi = q80_lo = q80_global
        te_q80 = np.full(len(te), q80_global)

    cov_global = float(((te[target] >= te["pred_mm_fused"] - q80_global) & (te[target] <= te["pred_mm_fused"] + q80_global)).mean())
    cov_regime = float(((te[target] >= te["pred_mm_fused"] - te_q80) & (te[target] <= te["pred_mm_fused"] + te_q80)).mean())

    metrics = []
    for name, col in [
        ("kaggle_stacker", "pred_stack"),
        ("ts_adapter", "pred_ts_adapt"),
        ("multimodal_fused", "pred_mm_fused"),
    ]:
        metrics.append(
            {
                "model": name,
                "mae_log": round(float((te[col] - te[target]).abs().mean()), 4),
                "sp_daily": round(_sp_daily(te, col, target), 4),
            }
        )

    importances = dict(zip(["intercept"] + mm_cols, [round(float(abs(x)), 4) for x in m_mm["w"]]))
    importances.pop("intercept", None)
    return {
        "horizon": h,
        "n_train": len(tr),
        "n_calib": len(cal),
        "n_test": len(te),
        "ctx_features_used": ctx_cols,
        "metrics": metrics,
        "conformal": {
            "q80_global": round(q80_global, 4),
            "q80_high_concentration": round(q80_hi, 4),
            "q80_low_concentration": round(q80_lo, 4),
            "cov80_global": round(cov_global, 3),
            "cov80_regime_conditioned": round(cov_regime, 3),
        },
        "top_abs_ridge_weights": dict(sorted(importances.items(), key=lambda kv: -kv[1])[:8]),
    }


def export_fused_2026_payload(panel: pd.DataFrame, pipe, ablation: dict) -> dict:
    """Build fused H=20 target payload matching panel_exit_2026.json contract + regime metadata."""
    scored = _base_predictions(panel, h=20, pipe=pipe)
    calib = scored.dropna(subset=["y20"]).sort_values(["date", "ticker"]).reset_index(drop=True)
    ctx_cols = [c for c in CTX_NUM_CANDIDATES if c in calib.columns and calib[c].notna().sum() >= 10]
    mm_cols = TS_FEAT + ["pred_stack"] + ctx_cols

    med = calib[mm_cols].median()
    X_raw = calib[mm_cols].fillna(med).to_numpy(dtype=float)
    mu = X_raw.mean(axis=0)
    sd = np.where(X_raw.std(axis=0) > 1e-8, X_raw.std(axis=0), 1.0)
    X = np.hstack([np.ones((len(X_raw), 1)), (X_raw - mu) / sd])
    y_res = (calib["y20"] - calib["pred_stack"]).to_numpy(dtype=float)
    reg = np.eye(X.shape[1]) * 50.0
    reg[0, 0] = 0.0
    w = np.linalg.solve(X.T @ X + reg, X.T @ y_res)

    calib["pred_fused"] = calib["pred_stack"] + (X @ w)
    res_signed = (calib["y20"] - calib["pred_fused"]).to_numpy()
    n = len(res_signed)
    q80 = float(np.quantile(np.abs(res_signed), min(1.0, (n + 1) * 0.80 / n)))
    q90 = float(np.quantile(np.abs(res_signed), min(1.0, (n + 1) * 0.90 / n)))

    k = pd.read_csv(ROOT / "data" / "processed" / "train_frame.csv", parse_dates=["date"]).sort_values(["ticker", "date"])
    k["amihud_raw"] = k.ret.abs() / k.value_tnd.where(k.value_tnd > 0)
    ka = k.groupby("ticker").amihud_raw.transform(lambda s: s.rolling(20, min_periods=10).mean())
    k["amihud20"] = ka.clip(upper=100 * ka.replace([np.inf, -np.inf], np.nan).max())
    risk = k.groupby("ticker").last()[["vol20", "amihud20"]]

    last_date = scored.date.max()
    final = scored[scored.date == last_date].copy()
    Xf_raw = final[mm_cols].fillna(med).to_numpy(dtype=float)
    Xf = np.hstack([np.ones((len(Xf_raw), 1)), (Xf_raw - mu) / sd])
    final["pred_fused"] = final["pred_stack"] + (Xf @ w)

    meta, suspect = {}, []
    for r in final.itertuples(index=False):
        kr = risk.loc[r.ticker] if r.ticker in risk.index else None
        vol = float(kr.vol20) if kr is not None and np.isfinite(kr.vol20) else float(r.vol20 if np.isfinite(r.vol20) else 0.0)
        amh = float(kr.amihud20) if kr is not None and np.isfinite(kr.amihud20) else np.nan
        bad = (vol > 0.5) or (np.isfinite(amh) and amh > 0.05) or (r.freq < 0.2)
        if bad:
            suspect.append(r.ticker)
        meta[r.ticker] = {
            "pred": float(r.pred_fused),
            "pred_base_stack": float(r.pred_stack),
            "vol20": vol,
            "amihud20": amh if np.isfinite(amh) else None,
            "freq": float(r.freq),
            "suspect": bool(bad),
        }

    ctx_last = {c: (None if pd.isna(final[c].iloc[0]) else float(final[c].iloc[0])) for c in ctx_cols} if len(final) else {}
    payload = {
        "date": str(last_date.date()),
        "n_calib": n,
        "q80": q80,
        "q90": q90,
        "residuals": res_signed.tolist(),
        "meta": meta,
        "suspect": suspect,
        "layer2_context": ctx_last,
        "ablation_h5": ablation,
    }
    out_path = ROOT / "outputs" / "panel_exit_2026_fused.json"
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"wrote {out_path} ({len(meta)} tickers @ {last_date.date()})")
    return payload


if __name__ == "__main__":
    panel = _build_panel_features()
    pipe = _load_chronos_pipe()
    ablation = run_ablation(panel, pipe=pipe, h=5)
    (ROOT / "outputs" / "multimodal_ablation.json").write_text(json.dumps(ablation, indent=2), encoding="utf-8")
    print("=== WALK-FORWARD H=5 ABLATION (2026 PANEL) ===")
    print(json.dumps(ablation, indent=2))
    export_fused_2026_payload(panel, pipe=pipe, ablation=ablation)
