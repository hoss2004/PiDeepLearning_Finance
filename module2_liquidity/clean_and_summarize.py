# clean_and_summarize.py
import pandas as pd
import numpy as np
from pathlib import Path

print("🔄 Loading 6-month daily panel...")
df = pd.read_csv("data/processed/daily_panel.csv")
df["date"] = pd.to_datetime(df["date"])

# --- 🛠️ TICKER CLEANING (Fixes the 487 tickers issue) ---
# BVMT tickers are usually 2 to 5 uppercase letters.
# We filter out VLM hallucinations like "BH BANK" or "ASS09"
df['ticker'] = df['ticker'].astype(str).str.strip().str.upper()
df_clean = df[df['ticker'].str.match(r'^[A-Z]{2,5}$', na=False)].copy()

print(f"🧹 Cleaned dataset: {len(df_clean)} rows | {df_clean['ticker'].nunique()} unique valid tickers")

# --- 🛠️ DATA CLEANING: force strings to numbers ---
for col in ['change_pct', 'value_tnd', 'qty', 'trades', 'close', 'vwap']:
    if col in df_clean.columns:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce').fillna(0)

# --- 🗓️ WEEK INDEX ---
df_clean["week"] = df_clean["date"].dt.to_period("W-FRI")
df_clean = df_clean.sort_values(["date", "ticker", "value_tnd"], ascending=[True, True, False])
df_clean = df_clean.drop_duplicates(subset=["date", "ticker"], keep="first")

df_clean["abs_ret"] = (df_clean["change_pct"] / 100).abs()
df_clean["amihud"] = np.where(df_clean["value_tnd"] > 0, df_clean["abs_ret"] / df_clean["value_tnd"], np.inf)

def weekly_score(g):
    traded_days = (g["value_tnd"] > 0).sum()
    total_days = len(g)
    zero_vol_ratio = 1 - (traded_days / total_days) if total_days > 0 else 1
    valid_amihud = g[g["amihud"] != np.inf]["amihud"]
    mean_amihud = valid_amihud.mean() if len(valid_amihud) > 0 else np.inf
    mean_abs_ret = g["abs_ret"].mean()
    is_rigid = 1 if (mean_abs_ret == 0 and traded_days > 0) else 0
    return pd.Series({
        "traded_days": traded_days,
        "zero_vol_ratio": zero_vol_ratio,
        "mean_amihud": mean_amihud,
        "median_value_tnd": g["value_tnd"].median(),
        "is_rigid": is_rigid,
        "week_end": g["date"].max(),
        "n_sessions": total_days
    })

weekly_clean = df_clean.groupby(["ticker", "week"], group_keys=False).apply(weekly_score).reset_index()

# Scoring
max_finite = weekly_clean.loc[weekly_clean["mean_amihud"] != np.inf, "mean_amihud"].max()
weekly_clean["amihud_for_rank"] = weekly_clean["mean_amihud"].replace(np.inf, max_finite * 100)
weekly_clean["amihud_rank"] = (1 - weekly_clean["amihud_for_rank"].rank(pct=True, ascending=True)) * 100
weekly_clean["zero_vol_rank"] = (1 - weekly_clean["zero_vol_ratio"]) * 100
raw = (0.6 * weekly_clean["amihud_rank"]) + (0.4 * weekly_clean["zero_vol_rank"])
weekly_clean["liquidity_score"] = raw * np.where(weekly_clean["is_rigid"] == 1, 0.8, 1.0)

weekly_clean.to_csv("outputs/weekly_scores_CLEAN_6months.csv", index=False)

# --- Beautiful 6-Month Summary for your Report ---
print("\n" + "="*72)
print("📊 6-MONTH STABILITY SUMMARY (Clean Tickers Only)")
print("="*72)
stab = weekly_clean.groupby("ticker")["liquidity_score"].agg(["mean", "std", "min", "max", "count"])
print(f"✅ Valid unique stocks tracked: {len(stab)}")
print(f"✅ Stocks present in >= 20 weeks: {(stab['count'] >= 20).sum()}")
print(f"📉 Median week-to-week score volatility: {stab['std'].median():.1f} pts")

print("\n🏆 Most STABLE (consistently liquid) stocks over 6 months:")
print(stab.sort_values("std").head(5).round(2).to_string())

print("\n⚠️ Most VOLATILE liquidity (score swings week to week):")
print(stab.sort_values("std", ascending=False).head(5).round(2).to_string())

# --- Latest week Top 10 / Bottom 10 ---
latest_week = weekly_clean["week_end"].max()
latest = weekly_clean[weekly_clean["week_end"] == latest_week]

print("\n" + "="*72)
print(f"🏆 TOP 10 MOST LIQUID  (week ending {latest_week.date()})")
print("="*72)
print(latest.sort_values("liquidity_score", ascending=False).head(10)
      [["ticker", "liquidity_score", "mean_amihud", "traded_days", "median_value_tnd"]].round(4).to_string(index=False))

print("\n" + "="*72)
print(f"⚠️ TOP 10 EXIT TRAPS  (week ending {latest_week.date()})")
print("="*72)
print(latest.sort_values("liquidity_score", ascending=True).head(10)
      [["ticker", "liquidity_score", "mean_amihud", "traded_days", "is_rigid"]].round(4).to_string(index=False))