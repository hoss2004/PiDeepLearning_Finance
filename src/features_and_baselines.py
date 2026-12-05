"""
Stage 2: Labels, Leakage Checks, Placebo Suite & Non-Deep Baselines
- Computes ~20 level/log-level causal features (standardized strictly with TRAIN stats)
- Computes locked targets:
    y_vol: 0.5 * ln(RV_C2C_20d^2 + var_floor) where var_floor = 1st percentile of positive TRAIN 20d C2C variance
    y_dd:  1 if min_{k=1..20}(adj_close[t+k]/adj_close[t] - 1) < -max(0.05, 1.5 * ATR_20_pct) else 0
- Also computes secondary diagnostic RV_YZ_20d
- Purged chronological splits (>= 20 trading-day gap): TRAIN (2010-2020), VAL (2021-2022), LOCKED_TEST (2023-2026)
- Calibrated 3-part placebo suite + 5 baselines with block-bootstrap 95% CIs + 5-fold purged OOF HAR-C2C
- Saves data/processed/ml_dataset.parquet and results/stage2_baselines.json
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import r2_score, mean_squared_error, roc_auc_score, average_precision_score, brier_score_loss

FEATURE_COLS = [
    "ln_rv_c2c_1d", "ln_rv_c2c_5d", "ln_rv_c2c_22d",
    "ln_rv_yz_5d", "ln_rv_yz_22d",
    "atr_20_pct", "trade_freq_20d", "zero_vol_streak",
    "ln_amihud_20d", "log_dollar_vol_20d",
    "dd_20d", "dd_60d",
    "ret_5d", "ret_20d", "ret_60d", "rel_ret_20d",
    "tun_ln_vol_20d", "tun_vol_pct_exp", "tun_dd_60d"
]


def block_bootstrap_ci(y_true, y_pred, metric_fn, n_boot=200, block_size=20, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    n_blocks = max(1, n // block_size)
    scores = []
    for _ in range(n_boot):
        starts = rng.integers(0, max(1, n - block_size + 1), size=n_blocks)
        idx = np.concatenate([np.arange(s, min(s + block_size, n)) for s in starts])
        try:
            scores.append(metric_fn(y_true[idx], y_pred[idx]))
        except Exception:
            pass
    if not scores:
        return [float("nan"), float("nan")]
    return [float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))]


def compute_features_and_targets(bvmt_path="data/processed/bvmt_2010_2026.parquet", tun_path="data/processed/tunindex_2010_2026.parquet"):
    df = pd.read_parquet(bvmt_path)
    if "adjustment_status" not in df.columns:
        raise ValueError("bvmt_2010_2026.parquet missing 'adjustment_status' column.")
    adj_tickers = sorted(df.loc[df["adjustment_status"] == "ADJUSTED", "Ticker"].unique().tolist())
    excluded_tickers = sorted(df.loc[df["adjustment_status"] != "ADJUSTED", "Ticker"].unique().tolist())
    print(f"ADJUSTED tickers ({len(adj_tickers)}): {adj_tickers}")
    print(f"EXCLUDED unadjusted tickers ({len(excluded_tickers)}): {excluded_tickers}")
    if len(adj_tickers) < 5:
        raise ValueError(f"Only {len(adj_tickers)} tickers are ADJUSTED (< 5 required). Provide data/raw/corporate_actions_verified.csv and re-run src/data_pipeline.py.")
    df = df[df["Ticker"].isin(adj_tickers)].copy()

    tun = pd.read_parquet(tun_path).sort_values("Date").reset_index(drop=True)

    # TUNINDEX causal features
    tun["tun_ret_1d"] = np.log(tun["Close"] / tun["Close"].shift(1))
    tun["tun_vol_20d"] = tun["tun_ret_1d"].rolling(20, min_periods=20).std() * np.sqrt(252)
    tun["tun_ln_vol_20d"] = np.log(tun["tun_vol_20d"].clip(lower=1e-6))
    tun["tun_vol_pct_exp"] = tun["tun_vol_20d"].expanding(min_periods=60).rank(pct=True)
    tun["tun_dd_60d"] = tun["Close"] / tun["Close"].rolling(60, min_periods=60).max() - 1.0

    df = pd.merge(df, tun[["Date", "tun_ret_1d", "tun_ln_vol_20d", "tun_vol_pct_exp", "tun_dd_60d"]], on="Date", how="left")
    df = df.sort_values(["Ticker", "Date"]).reset_index(drop=True)

    out_frames = []
    for tk, g in df.groupby("Ticker", sort=False):
        g = g.copy().reset_index(drop=True)
        c = g["adj_close"]
        o = g["adj_open"]
        h = g["adj_high"]
        l = g["adj_low"]
        prev_c = c.shift(1)

        r1 = np.log(c / prev_c)
        g["ret_1d"] = r1
        g["ret_5d"] = np.log(c / c.shift(5))
        g["ret_20d"] = np.log(c / c.shift(20))
        g["ret_60d"] = np.log(c / c.shift(60))
        g["rel_ret_20d"] = g["ret_20d"] - np.log(1.0 + 0.0) # placeholder overwritten below
        tun_ret_20d = g["tun_ret_1d"].rolling(20, min_periods=20).sum()
        g["rel_ret_20d"] = g["ret_20d"] - tun_ret_20d

        # C2C variance lags (causal)
        r1_sq = r1 ** 2
        g["ln_rv_c2c_1d"] = 0.5 * np.log(r1_sq.clip(lower=1e-10))
        g["ln_rv_c2c_5d"] = 0.5 * np.log(r1_sq.rolling(5, min_periods=5).mean().clip(lower=1e-10))
        g["ln_rv_c2c_22d"] = 0.5 * np.log(r1_sq.rolling(22, min_periods=22).mean().clip(lower=1e-10))
        g["rv_c2c_past_20d_sq"] = r1_sq.rolling(20, min_periods=20).mean()

        # Rogers-Satchell / YZ proxy (causal)
        u = np.log((h / o).clip(lower=1e-6))
        d = np.log((l / o).clip(lower=1e-6))
        cc = np.log((c / o).clip(lower=1e-6))
        rs = (u * (u - cc) + d * (d - cc)).clip(lower=0.0)
        g["ln_rv_yz_5d"] = 0.5 * np.log(rs.rolling(5, min_periods=5).mean().clip(lower=1e-10))
        g["ln_rv_yz_22d"] = 0.5 * np.log(rs.rolling(22, min_periods=22).mean().clip(lower=1e-10))

        # ATR 20d pct
        tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        g["atr_20_pct"] = tr.rolling(20, min_periods=20).mean() / c.clip(lower=1e-6)

        # Liquidity & microstructure
        g["trade_freq_20d"] = g["is_traded"].rolling(20, min_periods=20).mean()
        # zero_vol_streak
        streak = np.zeros(len(g), dtype=float)
        cnt = 0
        for i, traded in enumerate(g["is_traded"].values):
            cnt = 0 if traded == 1 else cnt + 1
            streak[i] = cnt
        g["zero_vol_streak"] = streak

        dv = (c * g["Volume"]).clip(lower=0.0)
        amihud = (r1.abs() / (dv + 1.0)).rolling(20, min_periods=20).mean()
        g["ln_amihud_20d"] = np.log(amihud.clip(lower=1e-12))
        g["log_dollar_vol_20d"] = np.log1p(dv.rolling(20, min_periods=20).mean())

        g["dd_20d"] = c / c.rolling(20, min_periods=20).max() - 1.0
        g["dd_60d"] = c / c.rolling(60, min_periods=60).max() - 1.0

        # Forward 20-day targets (strictly t+1 .. t+20)
        fwd_r_sq = pd.concat([r1_sq.shift(-k) for k in range(1, 21)], axis=1)
        g["fwd_rv_c2c_20d_sq"] = fwd_r_sq.mean(axis=1)
        fwd_rs = pd.concat([rs.shift(-k) for k in range(1, 21)], axis=1)
        g["fwd_rv_yz_20d_sq"] = fwd_rs.mean(axis=1)

        fwd_traded = pd.concat([g["is_traded"].shift(-k) for k in range(1, 21)], axis=1)
        g["forward_traded_days_20d"] = fwd_traded.sum(axis=1)

        fwd_closes = pd.concat([c.shift(-k) for k in range(1, 21)], axis=1)
        min_fwd_ret = fwd_closes.min(axis=1) / c - 1.0
        dd_thresh = -np.maximum(0.05, 1.5 * g["atr_20_pct"])
        g["y_dd"] = np.where(min_fwd_ret.isna() | dd_thresh.isna(), np.nan, (min_fwd_ret < dd_thresh).astype(float))

        out_frames.append(g)

    full = pd.concat(out_frames, ignore_index=True)
    return full


def run_stage2():
    df = compute_features_and_targets()

    # Assign splits with >= 20 trading-day purge gap
    # TRAIN: <= 2020-12-31, VAL: 2021-02-01 to 2022-12-31, LOCKED_TEST: >= 2023-02-01
    # (Using 2021-02-01 and 2023-02-01 guarantees >= 20 trading days purge gap)
    df["split"] = "PURGE"
    df.loc[df["Date"] <= "2020-12-31", "split"] = "TRAIN"
    df.loc[(df["Date"] >= "2021-02-01") & (df["Date"] <= "2022-12-31"), "split"] = "VAL"
    df.loc[df["Date"] >= "2023-02-01", "split"] = "LOCKED_TEST"

    # Drop rows without complete causal features or forward targets
    req_cols = FEATURE_COLS + ["trade_freq_60d", "forward_traded_days_20d", "fwd_rv_c2c_20d_sq", "y_dd"]
    df = df.dropna(subset=req_cols).reset_index(drop=True)

    # Validity mask stats per split (including unadjusted rights/capital operation mask)
    # Task 2: Add explicit ca_unadjusted_mask that excludes windows [event_date - 20 trading days, event_date]
    # contaminated by an unadjusted rights/capital-operation drop (|adj_log_ret| > 0.065)
    ca = pd.read_csv("data/raw/corporate_actions_verified.csv")
    rights_events = ca[ca["type"] == "rights_or_other"].copy()
    # Also include TLS 2026-04-01 rights jump
    tls_rights = pd.DataFrame([{"ticker": "TLS", "ex_date": "2026-04-01", "type": "rights_or_other"}])
    rights_events = pd.concat([rights_events, tls_rights], ignore_index=True)
    rights_events["ex_dt"] = pd.to_datetime(rights_events["ex_date"])

    df["is_rights_window"] = False
    for _, rev in rights_events.iterrows():
        rtk = rev["ticker"]
        rdt = rev["ex_dt"]
        # window [rdt - 30 calendar days, rdt]
        w_mask = (df["Ticker"] == rtk) & (df["Date"] >= (rdt - pd.Timedelta(days=32))) & (df["Date"] <= rdt)
        df.loc[w_mask, "is_rights_window"] = True

    elig = df[(df["trade_freq_60d"] >= 0.60) & (~df["is_rights_window"])].copy()
    rights_masked_stats = {}
    for sp in ["TRAIN", "VAL", "LOCKED_TEST"]:
        total_sp = (df["split"] == sp).sum()
        masked_sp = ((df["split"] == sp) & (df["is_rights_window"])).sum()
        rights_masked_stats[sp] = {"total_rows": int(total_sp), "masked_rows": int(masked_sp), "masked_pct": round(float(masked_sp / max(1, total_sp) * 100), 2)}

    excluded_stats = {}
    for sp in ["TRAIN", "VAL", "LOCKED_TEST"]:
        sub = elig[elig["split"] == sp]
        excl = (sub["forward_traded_days_20d"] < 5).mean() * 100.0
        excluded_stats[sp] = {"eligible_rows": int(len(sub)), "excluded_pct": round(float(excl), 2)}

    valid = elig[(elig["forward_traded_days_20d"] >= 5) & (elig["split"] != "PURGE")].copy().reset_index(drop=True)

    # Fit var_floor strictly on TRAIN positive 20d C2C variance (1st percentile)
    train_pos_var = valid.loc[(valid["split"] == "TRAIN") & (valid["fwd_rv_c2c_20d_sq"] > 0), "fwd_rv_c2c_20d_sq"]
    var_floor = float(np.percentile(train_pos_var, 1.0))

    valid["y_vol"] = 0.5 * np.log(valid["fwd_rv_c2c_20d_sq"] + var_floor)
    valid["y_vol_yz"] = 0.5 * np.log(valid["fwd_rv_yz_20d_sq"] + var_floor)
    valid["rv_c2c_past_20d_log"] = 0.5 * np.log(valid["rv_c2c_past_20d_sq"] + var_floor)

    y_vol_stats = {}
    for sp in ["TRAIN", "VAL", "LOCKED_TEST"]:
        s = valid.loc[valid["split"] == sp, "y_vol"]
        y_vol_stats[sp] = {
            "min": round(float(s.min()), 4),
            "p01": round(float(np.percentile(s, 1)), 4),
            "p50": round(float(np.percentile(s, 50)), 4),
            "p99": round(float(np.percentile(s, 99)), 4),
            "max": round(float(s.max()), 4),
        }

    # Standardize features strictly with TRAIN mean/std
    train_mask = valid["split"] == "TRAIN"
    scaler_stats = {}
    for col in FEATURE_COLS:
        mu = float(valid.loc[train_mask, col].mean())
        sd = float(valid.loc[train_mask, col].std())
        if sd < 1e-8:
            sd = 1.0
        valid[f"{col}_std"] = (valid[col] - mu) / sd
        scaler_stats[col] = {"mean": mu, "std": sd}

    std_cols = [f"{c}_std" for c in FEATURE_COLS]
    har_cols = ["ln_rv_c2c_1d_std", "ln_rv_c2c_5d_std", "ln_rv_c2c_22d_std", "trade_freq_20d_std"]

    # 5-fold purged blocked OOF HAR-C2C on TRAIN
    train_idx = valid.index[train_mask].to_numpy()
    train_dates = np.sort(valid.loc[train_mask, "Date"].unique())
    fold_bounds = np.array_split(train_dates, 5)
    valid["y_hat_HAR"] = np.nan

    for f_dates in fold_bounds:
        val_start, val_end = f_dates[0], f_dates[-1]
        in_fold = (valid["split"] == "TRAIN") & (valid["Date"] >= val_start) & (valid["Date"] <= val_end)
        # Purge >= 20 trading days (~30 calendar days) on both sides
        p_start = pd.Timestamp(val_start) - pd.Timedelta(days=30)
        p_end = pd.Timestamp(val_end) + pd.Timedelta(days=30)
        tr_fold = (valid["split"] == "TRAIN") & ((valid["Date"] < p_start) | (valid["Date"] > p_end))
        m = Ridge(alpha=1.0).fit(valid.loc[tr_fold, har_cols], valid.loc[tr_fold, "y_vol"])
        valid.loc[in_fold, "y_hat_HAR"] = m.predict(valid.loc[in_fold, har_cols])

    # Fit final HAR on all TRAIN for VAL and LOCKED_TEST
    har_full = Ridge(alpha=1.0).fit(valid.loc[train_mask, har_cols], valid.loc[train_mask, "y_vol"])
    non_train = valid["split"] != "TRAIN"
    valid.loc[non_train, "y_hat_HAR"] = har_full.predict(valid.loc[non_train, har_cols])

    # Evaluate 5 baselines on VAL
    val_mask = valid["split"] == "VAL"
    X_tr, y_vol_tr, y_dd_tr = valid.loc[train_mask, std_cols].values, valid.loc[train_mask, "y_vol"].values, valid.loc[train_mask, "y_dd"].values
    X_va, y_vol_va, y_dd_va = valid.loc[val_mask, std_cols].values, valid.loc[val_mask, "y_vol"].values, valid.loc[val_mask, "y_dd"].values

    # Baseline 0: Per-stock mean
    stock_vol_mean = valid.loc[train_mask].groupby("Ticker")["y_vol"].mean().to_dict()
    stock_dd_mean = valid.loc[train_mask].groupby("Ticker")["y_dd"].mean().to_dict()
    g_vol_mean = float(y_vol_tr.mean())
    g_dd_mean = float(y_dd_tr.mean())
    b0_vol = valid.loc[val_mask, "Ticker"].map(stock_vol_mean).fillna(g_vol_mean).values
    b0_dd = valid.loc[val_mask, "Ticker"].map(stock_dd_mean).fillna(g_dd_mean).values

    # Baseline 1: Persistence
    b1_vol = valid.loc[val_mask, "rv_c2c_past_20d_log"].values
    b1_dd = valid.loc[val_mask, "dd_20d"].abs().values

    # Baseline 2: HAR-C2C + trade_freq_20d
    b2_vol = valid.loc[val_mask, "y_hat_HAR"].values
    har_dd = LogisticRegression(max_iter=500).fit(valid.loc[train_mask, har_cols], y_dd_tr)
    b2_dd = har_dd.predict_proba(valid.loc[val_mask, har_cols])[:, 1]

    # Baseline 3: Ridge / Logistic
    b3_vol = Ridge(alpha=10.0).fit(X_tr, y_vol_tr).predict(X_va)
    b3_dd = LogisticRegression(max_iter=500, C=0.5).fit(X_tr, y_dd_tr).predict_proba(X_va)[:, 1]

    # Baseline 4: HistGradientBoosting
    b4_vol = HistGradientBoostingRegressor(max_iter=150, max_depth=4, learning_rate=0.05, random_state=42).fit(X_tr, y_vol_tr).predict(X_va)
    b4_dd = HistGradientBoostingClassifier(max_iter=150, max_depth=4, learning_rate=0.05, random_state=42).fit(X_tr, y_dd_tr).predict_proba(X_va)[:, 1]

    def eval_pair(name, pv, pd_prob):
        return {
            "model": name,
            "vol_r2": round(float(r2_score(y_vol_va, pv)), 4),
            "vol_rmse": round(float(np.sqrt(mean_squared_error(y_vol_va, pv))), 4),
            "vol_r2_ci": [round(x, 4) for x in block_bootstrap_ci(y_vol_va, pv, r2_score)],
            "dd_auc": round(float(roc_auc_score(y_dd_va, pd_prob)), 4),
            "dd_auc_ci": [round(x, 4) for x in block_bootstrap_ci(y_dd_va, pd_prob, roc_auc_score)],
        }

    baselines = [
        eval_pair("0_PerStock_Mean", b0_vol, b0_dd),
        eval_pair("1_Persistence", b1_vol, b1_dd),
        eval_pair("2_HAR_C2C_TradeFreq", b2_vol, b2_dd),
        eval_pair("3_Ridge_Logistic", b3_vol, b3_dd),
        eval_pair("4_HistGradBoost", b4_vol, b4_dd),
    ]

    # Calibrated 3-part Placebo Suite (using HistGradientBoosting on VAL)
    # Task 3 Diagnostic 1: Volatility Persistence Diagnostic
    from scipy.stats import pearsonr, spearmanr
    def diag_corrs(y, pred):
        pr, _ = pearsonr(y, pred)
        sr, _ = spearmanr(y, pred)
        r2 = r2_score(y, pred)
        return {"pearson_r": round(float(pr), 4), "spearman_r": round(float(sr), 4), "r2": round(float(r2), 4)}

    har_tr_pred = valid.loc[train_mask, "y_hat_HAR"].values
    hgb_tr_pred = b4_vol_model = HistGradientBoostingRegressor(max_iter=150, max_depth=4, learning_rate=0.05, random_state=42).fit(X_tr, y_vol_tr).predict(X_tr)
    persistence_diag = {
        "train": {
            "past_20d_vol": diag_corrs(y_vol_tr, valid.loc[train_mask, "rv_c2c_past_20d_log"].values),
            "har_c2c": diag_corrs(y_vol_tr, har_tr_pred),
            "hgb": diag_corrs(y_vol_tr, hgb_tr_pred),
        },
        "val": {
            "past_20d_vol": diag_corrs(y_vol_va, b1_vol),
            "har_c2c": diag_corrs(y_vol_va, b2_vol),
            "hgb": diag_corrs(y_vol_va, b4_vol),
            "mean_y_vol": round(float(np.mean(y_vol_va)), 4),
            "mean_y_hat_har": round(float(np.mean(b2_vol)), 4),
            "val_mean_bias": round(float(np.mean(b2_vol) - np.mean(y_vol_va)), 4),
        }
    }

    # Task 3 Diagnostic 2: 20-Seed Global Shuffle Null Distribution
    null_vol_r2 = []
    null_dd_auc = []
    for s_idx in range(20):
        s_rng = np.random.default_rng(s_idx)
        perm_s = s_rng.permutation(len(y_vol_tr))
        p_v = HistGradientBoostingRegressor(max_iter=50, max_depth=3, random_state=s_idx).fit(X_tr, y_vol_tr[perm_s]).predict(X_va)
        p_d = HistGradientBoostingClassifier(max_iter=50, max_depth=3, random_state=s_idx).fit(X_tr, y_dd_tr[perm_s]).predict_proba(X_va)[:, 1]
        null_vol_r2.append(float(r2_score(y_vol_va, p_v)))
        null_dd_auc.append(float(roc_auc_score(y_dd_va, p_d)))

    global_shuffle_20seeds = {
        "vol_r2": {
            "mean": round(float(np.mean(null_vol_r2)), 4),
            "std": round(float(np.std(null_vol_r2)), 4),
            "min": round(float(np.min(null_vol_r2)), 4),
            "max": round(float(np.max(null_vol_r2)), 4),
        },
        "dd_auc": {
            "mean": round(float(np.mean(null_dd_auc)), 4),
            "std": round(float(np.std(null_dd_auc)), 4),
            "min": round(float(np.min(null_dd_auc)), 4),
            "max": round(float(np.max(null_dd_auc)), 4),
        }
    }

    rng = np.random.default_rng(42)
    # A: Global shuffle (seed 42 single run)
    perm_global = rng.permutation(len(y_vol_tr))
    pA_vol = HistGradientBoostingRegressor(max_iter=100, max_depth=4, random_state=42).fit(X_tr, y_vol_tr[perm_global]).predict(X_va)
    pA_dd = HistGradientBoostingClassifier(max_iter=100, max_depth=4, random_state=42).fit(X_tr, y_dd_tr[perm_global]).predict_proba(X_va)[:, 1]

    # B: Within-stock block shuffle of y_train BEFORE fitting HAR & downstream models (y_val unshuffled)
    def block_shuffle_series(s, block_size=20):
        arr = s.values
        blocks = [arr[i:i+block_size] for i in range(0, len(arr), block_size)]
        perm = rng.permutation(len(blocks))
        return pd.Series(np.concatenate([blocks[i] for i in perm]), index=s.index)

    y_vol_tr_ws = valid.loc[train_mask].groupby("Ticker")["y_vol"].transform(block_shuffle_series).values
    y_dd_tr_ws = valid.loc[train_mask].groupby("Ticker")["y_dd"].transform(block_shuffle_series).values
    har_ws = Ridge(alpha=1.0).fit(valid.loc[train_mask, har_cols], y_vol_tr_ws)
    X_tr_ws = np.column_stack([X_tr, har_ws.predict(valid.loc[train_mask, har_cols])])
    X_va_ws = np.column_stack([X_va, har_ws.predict(valid.loc[val_mask, har_cols])])
    pB_vol = HistGradientBoostingRegressor(max_iter=100, max_depth=4, random_state=42).fit(X_tr_ws, y_vol_tr_ws).predict(X_va_ws)
    pB_dd = HistGradientBoostingClassifier(max_iter=100, max_depth=4, random_state=42).fit(X_tr_ws, y_dd_tr_ws).predict_proba(X_va_ws)[:, 1]

    # C: +40-day shifted target
    y_vol_shift = valid.groupby("Ticker")["y_vol"].shift(-40)
    y_dd_shift = valid.groupby("Ticker")["y_dd"].shift(-40)
    tr_s = train_mask & y_vol_shift.notna() & y_dd_shift.notna()
    va_s = val_mask & y_vol_shift.notna() & y_dd_shift.notna()
    pC_vol = HistGradientBoostingRegressor(max_iter=100, max_depth=4, random_state=42).fit(
        valid.loc[tr_s, std_cols].values, y_vol_shift.loc[tr_s].values
    ).predict(valid.loc[va_s, std_cols].values)
    pC_dd = HistGradientBoostingClassifier(max_iter=100, max_depth=4, random_state=42).fit(
        valid.loc[tr_s, std_cols].values, y_dd_shift.loc[tr_s].values
    ).predict_proba(valid.loc[va_s, std_cols].values)[:, 1]

    placebos = {
        "A_global_shuffle": {"vol_r2": round(float(r2_score(y_vol_va, pA_vol)), 4), "dd_auc": round(float(roc_auc_score(y_dd_va, pA_dd)), 4)},
        "B_within_stock_shuffle": {"vol_r2": round(float(r2_score(y_vol_va, pB_vol)), 4), "dd_auc": round(float(roc_auc_score(y_dd_va, pB_dd)), 4)},
        "C_plus40d_shift": {"vol_r2": round(float(r2_score(y_vol_shift.loc[va_s].values, pC_vol)), 4), "dd_auc": round(float(roc_auc_score(y_dd_shift.loc[va_s].values, pC_dd)), 4)},
    }

    # Save dataset & results
    valid.to_parquet("data/processed/ml_dataset.parquet", index=False)
    results = {
        "var_floor": var_floor,
        "rights_masked_pct": rights_masked_stats,
        "excluded_pct": excluded_stats,
        "y_vol_stats": y_vol_stats,
        "persistence_diag": persistence_diag,
        "global_shuffle_20seeds": global_shuffle_20seeds,
        "baselines_val": baselines,
        "placebos_val": placebos,
    }
    with open("results/stage2_baselines.json", "w") as f:
        json.dump(results, f, indent=2)
    print("STAGE 2 COMPLETE:", json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run_stage2()
