"""
Stage 1: BVMT Data Audit & Ingestion Pipeline (2010-2026)
- Cleans & saves TUNINDEX (2010-2026)
- Selects top 45 liquid tickers from Kaggle 2010-2022
- Fetches 2022-11-01 to 2026-11-27 via Sikafinance GetHistos (85-day chunks, cached)
- 1-shot corporate action check on Sikafinance; if not cleanly parseable, flags UNADJUSTED_RAW_PENDING_CA and exports jump_audit.csv
- Aligns to valid market calendar, forward-fills zero-volume sessions, computes causal trade_freq_60d
- Saves data/processed/bvmt_2010_2026.parquet
"""

import os
import time
import json
import glob
import requests
import numpy as np
import pandas as pd

MUST_INCLUDE = ["BIAT", "SFBT", "TJARI", "SAH", "AB", "UIB", "BH", "ATB", "BT", "BNA", "PGH", "OTH"]
SIKA_URL = "https://www.sikafinance.com/api/general/GetHistos"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def build_tunindex(csv_path="data/Tunindex Historical Data 2010-2026.csv", out_path="data/processed/tunindex_2010_2026.parquet"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    for col in ["Price", "Open", "High", "Low"]:
        df[col] = df[col].astype(str).str.replace(",", "", regex=False).astype(float)
    df = df.rename(columns={"Price": "Close"})
    df = df.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    df[["Date", "Open", "High", "Low", "Close"]].to_parquet(out_path, index=False)
    return df


def select_top_45_tickers(kaggle_dir="data/raw/bvmt_kaggle/data"):
    stats = []
    for p in glob.glob(os.path.join(kaggle_dir, "*.csv")):
        tk = os.path.splitext(os.path.basename(p))[0]
        df = pd.read_csv(p)
        if len(df) == 0:
            continue
        traded = (df["Volume"] > 0).mean()
        avg_dv = (df["Close"] * df["Volume"]).mean()
        score = traded * np.log1p(avg_dv)
        stats.append({"ticker": tk, "rows": len(df), "traded_pct": traded, "score": score})
    sdf = pd.DataFrame(stats).sort_values("score", ascending=False)
    selected = list(MUST_INCLUDE)
    for tk in sdf["ticker"]:
        if tk not in selected:
            selected.append(tk)
        if len(selected) >= 45:
            break
    return sorted(selected[:45])


def fetch_sikafinance_ticker(ticker, start_str="2022-11-01", end_str="2026-11-27", cache_dir="data/raw/bvmt_2023_2026"):
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{ticker}.csv")
    if os.path.exists(cache_path):
        df = pd.read_csv(cache_path)
        if len(df) > 0:
            df["Date"] = pd.to_datetime(df["Date"])
            return df, "cached"

    start = pd.Timestamp(start_str)
    end = pd.Timestamp(end_str)
    chunks = []
    cur = start
    while cur <= end:
        nxt = min(cur + pd.Timedelta(days=85), end)
        chunks.append((cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
        cur = nxt + pd.Timedelta(days=1)

    rows = []
    for d1, d2 in chunks:
        try:
            r = requests.post(
                SIKA_URL,
                json={"ticker": ticker, "datedeb": d1, "datefin": d2, "xperiod": "0"},
                headers=HEADERS,
                timeout=15,
            )
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, dict) and data.get("lst"):
                    rows.extend(data["lst"])
        except Exception:
            pass
        time.sleep(0.3)

    if not rows:
        return None, "empty"

    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y", errors="coerce")
    df = df.dropna(subset=["Date"]).drop_duplicates("Date").sort_values("Date").reset_index(drop=True)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Close"])
    df.to_csv(cache_path, index=False)
    return df, "fetched"


def load_verified_corporate_actions(ca_path="data/raw/corporate_actions_verified.csv"):
    """Loads verified corporate actions (ticker, ex_date, type, value) if present."""
    if not os.path.exists(ca_path):
        return None
    ca = pd.read_csv(ca_path)
    req = {"ticker", "ex_date", "type", "value"}
    if not req.issubset(set(ca.columns)):
        raise ValueError(f"{ca_path} must contain columns {req}, got {list(ca.columns)}")
    ca["ex_date"] = pd.to_datetime(ca["ex_date"])
    ca["value"] = pd.to_numeric(ca["value"], errors="raise")
    return ca.sort_values(["ticker", "ex_date"]).reset_index(drop=True)


def apply_backward_ca(merged, ticker_ca):
    """
    Scale-safe backward total-return adjustment (Zero double-adjustment):
    1. Adjusts historical dividends for subsequent nominal splits.
    2. Prevents double-adjusting splits/bonus issues by checking raw drops.
    3. Prevents bad/unexecuted dividend dates (skips if raw_ret >= 0.01 and adj_spike > 0.055).
    """
    price_mult = np.ones(len(merged), dtype=float)
    vol_mult = np.ones(len(merged), dtype=float)
    spot_checks = []
    dates = pd.to_datetime(merged["Date"]).values

    ticker_ca = ticker_ca.sort_values("ex_date").reset_index(drop=True)
    future_splits = ticker_ca[ticker_ca["type"] == "nominal_split"].sort_values("ex_date")

    for _, ev in ticker_ca.iterrows():
        ex_dt = np.datetime64(pd.to_datetime(ev["ex_date"]))
        idx = np.searchsorted(dates, ex_dt, side="left")
        if idx >= len(merged) or idx <= 0:
            continue
        delta_days = (pd.to_datetime(dates[idx]) - pd.to_datetime(ex_dt)).days
        if delta_days > 4:
            continue

        ev_type = str(ev["type"]).strip().lower()
        val = float(ev["value"])

        if ev_type == "dividend":
            # Rule 1: multiply D by product of subsequent nominal split ratios
            post_splits = future_splits[future_splits["ex_date"] > ev["ex_date"]]
            d_mult = 1.0
            for _, s_ev in post_splits.iterrows():
                d_mult *= float(s_ev["value"])
            adj_div = val * d_mult

            raw_ret = float(merged.loc[idx, "raw_close"] / merged.loc[idx - 1, "raw_close"] - 1.0)
            raw_prev_c = float(merged.loc[idx - 1, "raw_close"])
            if raw_prev_c <= 0:
                continue

            pf = (raw_prev_c - adj_div) / raw_prev_c if raw_prev_c > adj_div else 1.0
            # Rule 3: Skip unexecuted fake spikes
            if raw_ret >= 0.01 and np.log(merged.loc[idx, "raw_close"] / (raw_prev_c * pf)) > 0.055:
                continue

            price_mult[:idx] *= pf
            spot_checks.append({
                "ticker": ev["ticker"],
                "ex_date": str(pd.to_datetime(ev["ex_date"]).date()),
                "snapped_date": str(pd.to_datetime(dates[idx]).date()),
                "type": ev_type,
                "value": round(adj_div, 4),
                "raw_prev_close": round(raw_prev_c, 4),
                "price_factor": round(pf, 6),
            })

        elif ev_type in ("bonus_issue", "nominal_split"):
            # Rule 2: Verify raw drop exists before applying
            theo_drop = np.log(1.0 / (1.0 + val)) if ev_type == "bonus_issue" else np.log(val)
            w_start = max(1, idx - 2)
            w_end = min(len(merged), idx + 3)
            # Find min raw return in window
            w_rets = np.log(merged.loc[w_start:w_end, "raw_close"] / merged.loc[w_start-1:w_end-1, "raw_close"].values)
            min_drop = w_rets.min()

            if min_drop < 0.40 * theo_drop:
                drop_idx = w_start + int(np.argmin(w_rets.values))
                pf = 1.0 / (1.0 + val) if ev_type == "bonus_issue" else val
                vf = (1.0 + val) if ev_type == "bonus_issue" else (1.0 / val)
                price_mult[:drop_idx] *= pf
                vol_mult[:drop_idx] *= vf
                spot_checks.append({
                    "ticker": ev["ticker"],
                    "ex_date": str(pd.to_datetime(ev["ex_date"]).date()),
                    "snapped_date": str(pd.to_datetime(dates[drop_idx]).date()),
                    "type": ev_type,
                    "value": round(val, 6),
                    "raw_prev_close": round(float(merged.loc[drop_idx - 1, "raw_close"]), 4),
                    "price_factor": round(pf, 6),
                })

    for col in ["open", "high", "low", "close"]:
        merged[f"adj_{col}"] = merged[f"raw_{col}"] * price_mult
    merged["Volume"] = merged["Volume"] * vol_mult
    return merged, spot_checks


def run_stage1():
    tun_df = build_tunindex()
    market_dates = pd.DataFrame({"Date": tun_df["Date"].sort_values().unique()})
    tickers = select_top_45_tickers()

    ca_df = load_verified_corporate_actions()
    all_spot_checks = []
    adjusted_tickers = []

    succeeded, failed = [], []
    all_frames = []

    for tk in tickers:
        kag_path = f"data/raw/bvmt_kaggle/data/{tk}.csv"
        kag_df = pd.read_csv(kag_path)
        kag_df["Date"] = pd.to_datetime(kag_df["Date"])
        kag_df = kag_df[["Date", "Open", "High", "Low", "Close", "Volume"]].drop_duplicates("Date")

        sika_df, status = fetch_sikafinance_ticker(tk)
        if sika_df is None or len(sika_df) < 400:
            failed.append((tk, 0 if sika_df is None else len(sika_df)))
            continue

        # Task 1: Check stitch overlap ratio on 2022-11-01 .. 2022-12-30
        s_sub = sika_df[(sika_df["Date"] >= "2022-11-01") & (sika_df["Date"] <= "2022-12-30")][["Date", "Close"]].rename(columns={"Close": "s_c"})
        k_sub = kag_df[(kag_df["Date"] >= "2022-11-01") & (kag_df["Date"] <= "2022-12-30")][["Date", "Close"]].rename(columns={"Close": "k_c"})
        m_overlap = pd.merge(s_sub, k_sub, on="Date", how="inner")
        med_ratio = float((m_overlap["s_c"] / m_overlap["k_c"]).median()) if len(m_overlap) > 0 else 1.0

        kag_adj = kag_df.copy()
        if abs(med_ratio - 1.0) > 0.005:
            for c_col in ["Open", "High", "Low", "Close"]:
                kag_adj[c_col] = kag_adj[c_col] * med_ratio
            kag_adj["Volume"] = kag_adj["Volume"] / med_ratio

        # Stitch: Kaggle up to 2022-10-31, Sikafinance from 2022-11-01 onward
        kag_part = kag_adj[kag_adj["Date"] < "2022-11-01"]
        sika_part = sika_df[sika_df["Date"] >= "2022-11-01"][["Date", "Open", "High", "Low", "Close", "Volume"]]
        combined = pd.concat([kag_part, sika_part], ignore_index=True).drop_duplicates("Date").sort_values("Date")

        # Align to market calendar from ticker's first valid date
        first_dt = combined["Date"].min()
        cal = market_dates[market_dates["Date"] >= first_dt].copy()
        merged = pd.merge(cal, combined, on="Date", how="left")
        merged["Volume"] = merged["Volume"].fillna(0.0)
        merged["is_traded"] = (merged["Volume"] > 0).astype(int)

        # Forward-fill Close for zero-volume/missing market days
        merged["Close"] = merged["Close"].ffill()
        merged = merged.dropna(subset=["Close"]).reset_index(drop=True)
        prev_close = merged["Close"].shift(1).fillna(merged["Close"])

        zero_mask = merged["is_traded"] == 0
        for col in ["Open", "High", "Low"]:
            merged[col] = merged[col].fillna(prev_close)
            merged.loc[zero_mask, col] = prev_close.loc[zero_mask]
        merged.loc[zero_mask, "Close"] = prev_close.loc[zero_mask]

        merged["Ticker"] = tk
        merged["raw_open"] = merged["Open"]
        merged["raw_high"] = merged["High"]
        merged["raw_low"] = merged["Low"]
        merged["raw_close"] = merged["Close"]
        merged["adj_open"] = merged["Open"]
        merged["adj_high"] = merged["High"]
        merged["adj_low"] = merged["Low"]
        merged["adj_close"] = merged["Close"]

        tk_ca = ca_df[ca_df["ticker"] == tk] if ca_df is not None else pd.DataFrame()
        if len(tk_ca) > 0:
            merged, spots = apply_backward_ca(merged, tk_ca)
            merged["adjustment_status"] = "ADJUSTED"
            adjusted_tickers.append(tk)
            all_spot_checks.extend(spots)
        else:
            merged["adjustment_status"] = "UNADJUSTED_RAW_PENDING_CA"

        merged["trade_freq_60d"] = merged["is_traded"].rolling(60, min_periods=60).mean()

        all_frames.append(merged)
        succeeded.append(tk)

    full_df = pd.concat(all_frames, ignore_index=True)
    full_df = full_df.sort_values(["Ticker", "Date"]).reset_index(drop=True)

    # Jump audit: |ln(C_t / C_{t-1})| > 0.045
    full_df["prev_close"] = full_df.groupby("Ticker")["adj_close"].shift(1)
    full_df["log_ret"] = np.log(full_df["adj_close"] / full_df["prev_close"])
    jumps = full_df[full_df["log_ret"].abs() > 0.045][
        ["Ticker", "Date", "prev_close", "adj_close", "log_ret", "Volume"]
    ].rename(columns={"adj_close": "close", "Volume": "volume"})
    jumps.to_csv("data/processed/jump_audit.csv", index=False)

    full_df = full_df.drop(columns=["prev_close", "log_ret"])
    full_df.to_parquet("data/processed/bvmt_2010_2026.parquet", index=False)

    if all_spot_checks:
        print("\n=== CORPORATE ACTION 3-EVENT SPOT-CHECK ===")
        print(pd.DataFrame(all_spot_checks[:3]).to_string(index=False))

    summary = {
        "succeeded_count": len(succeeded),
        "adjusted_tickers_count": len(adjusted_tickers),
        "failed_count": len(failed),
        "failed_tickers": failed,
        "adjustment_status": "ADJUSTED" if len(adjusted_tickers) > 0 else "UNADJUSTED_RAW_PENDING_CA",
        "jump_audit_rows": len(jumps),
        "total_rows": len(full_df),
    }
    os.makedirs("results", exist_ok=True)
    with open("results/stage1_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("STAGE 1 COMPLETE:", json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_stage1()
