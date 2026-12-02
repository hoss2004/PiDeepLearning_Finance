# compute_amihud_v2.py
import pandas as pd
import numpy as np
from pathlib import Path

df = pd.read_csv("data/processed/daily_panel.csv")
df["date"] = pd.to_datetime(df["date"])

# 1. DEDUPLICATE: If VLM extracted a stock twice on the same day, keep the one with higher volume
df = df.sort_values(["date", "ticker", "value_tnd"], ascending=[True, True, False])
df = df.drop_duplicates(subset=["date", "ticker"], keep="first")

# 2. Calculate Amihud (Handle division by zero safely)
df["abs_ret"] = (df["change_pct"] / 100).abs()
df["amihud"] = np.where(df["value_tnd"] > 0, df["abs_ret"] / df["value_tnd"], np.inf)

# 3. Weekly Aggregation
def weekly_score(g):
    traded_days = (g["value_tnd"] > 0).sum()
    total_days = len(g)
    zero_vol_ratio = 1 - (traded_days / total_days) if total_days > 0 else 1
    
    valid_amihud = g[g["amihud"] != np.inf]["amihud"]
    mean_amihud = valid_amihud.mean() if len(valid_amihud) > 0 else np.inf
    
    # Price rigidity: if it traded but price never moved, it's rigid (illiquid fixing stock)
    mean_abs_ret = g["abs_ret"].mean()
    is_rigid = 1 if mean_abs_ret == 0 and traded_days > 0 else 0
    
    return pd.Series({
        "traded_days": traded_days,
        "zero_vol_ratio": zero_vol_ratio,
        "mean_amihud": mean_amihud,
        "median_value_tnd": g["value_tnd"].median(),
        "is_rigid": is_rigid
    })

weekly = df.groupby("ticker").apply(weekly_score).reset_index()

# 4. Scoring (0-100)
max_finite = weekly[weekly["mean_amihud"] != np.inf]["mean_amihud"].max()
weekly["amihud_for_rank"] = weekly["mean_amihud"].replace(np.inf, max_finite * 100)

# Lower Amihud = Better Score. (rank ascending=True -> lowest value gets 0.01)
weekly["amihud_rank"] = (1 - weekly["amihud_for_rank"].rank(pct=True, ascending=True)) * 100
weekly["zero_vol_rank"] = (1 - weekly["zero_vol_ratio"]) * 100

# Composite: 60% Amihud, 40% Zero-Vol. Apply 20% penalty if price is rigid.
raw_score = (0.6 * weekly["amihud_rank"]) + (0.4 * weekly["zero_vol_rank"])
weekly["liquidity_score"] = raw_score * np.where(weekly["is_rigid"] == 1, 0.8, 1.0)

OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
weekly.to_csv(OUT / "weekly_scores.csv", index=False)

print("\n" + "="*60)
print("🏆 TOP 10 MOST LIQUID (Price discovery + Volume)")
print("="*60)
top = weekly.sort_values("liquidity_score", ascending=False).head(10)
print(top[["ticker", "liquidity_score", "mean_amihud", "traded_days", "median_value_tnd"]].to_string(index=False))

print("\n" + "="*60)
print("⚠️ TOP 10 EXIT TRAPS (Zero volume or Price Rigidity)")
print("="*60)
bottom = weekly.sort_values("liquidity_score", ascending=True).head(10)
print(bottom[["ticker", "liquidity_score", "mean_amihud", "traded_days", "is_rigid"]].to_string(index=False))