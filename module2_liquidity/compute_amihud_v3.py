# compute_amihud_v3.py (FIXED)
import pandas as pd
import numpy as np
from pathlib import Path

print(" Loading 6-month daily panel...")
df = pd.read_csv("data/processed/daily_panel.csv")
df["date"] = pd.to_datetime(df["date"])


for col in ['change_pct', 'value_tnd', 'qty', 'trades', 'close', 'vwap']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

# --- 🗓️ WEEK INDEX (fix for the KeyError: 'date') ---
# We group by a Period column instead of a Grouper, so 'date' remains available inside g
df["week"] = df["date"].dt.to_period("W-FRI")

# 1. DEDUPLICATE: keep the highest-volume entry if the VLM emitted a stock twice on a day
df = df.sort_values(["date", "ticker", "value_tnd"], ascending=[True, True, False])
df = df.drop_duplicates(subset=["date", "ticker"], keep="first")

# 2. Amihud (safe division)
df["abs_ret"] = (df["change_pct"] / 100).abs()
df["amihud"] = np.where(df["value_tnd"] > 0, df["abs_ret"] / df["value_tnd"], np.inf)

# 3. Weekly aggregation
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

weekly = df.groupby(["ticker", "week"], group_keys=False).apply(weekly_score).reset_index()

# 4. Scoring (0-100)
max_finite = weekly.loc[weekly["mean_amihud"] != np.inf, "mean_amihud"].max()
weekly["amihud_for_rank"] = weekly["mean_amihud"].replace(np.inf, max_finite * 100)

weekly["amihud_rank"]   = (1 - weekly["amihud_for_rank"].rank(pct=True, ascending=True)) * 100
weekly["zero_vol_rank"] = (1 - weekly["zero_vol_ratio"]) * 100

raw = (0.6 * weekly["amihud_rank"]) + (0.4 * weekly["zero_vol_rank"])
weekly["liquidity_score"] = raw * np.where(weekly["is_rigid"] == 1, 0.8, 1.0)

OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
weekly.to_csv(OUT / "weekly_scores_6months.csv", index=False)

# --- Reporting ---
print(f"\n📅 Weeks computed: {weekly['week'].nunique()} | Stocks: {weekly['ticker'].nunique()}")

latest_week = weekly["week_end"].max()
latest = weekly[weekly["week_end"] == latest_week]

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

# --- 6-month stability summary (great for your report: 'week-to-week rank stability') ---
print("\n" + "="*72)
print("📊 6-MONTH SUMMARY")
print("="*72)
stab = weekly.groupby("ticker")["liquidity_score"].agg(["mean", "std", "min", "max", "count"])
stab["stability"] = stab["std"]
print(f"Median week-to-week score volatility across all stocks: {stab['std'].median():.1f} pts")
print(f"Stocks present in >= 20 weeks: {(stab['count'] >= 20).sum()}")
print("\nMost STABLE (consistently liquid) stocks:")
print(stab.sort_values("std").head(5).round(2).to_string())
print("\nMost VOLATILE liquidity (score swings week to week):")
print(stab.sort_values("std", ascending=False).head(5).round(2).to_string())