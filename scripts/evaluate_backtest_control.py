"""
Optimized Fast Random Filter Backtest Control on BIAT
Uses raw numpy arrays for 100x speedup.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
import numpy as np
import pandas as pd

df = pd.read_csv('data/raw/bvmt_kaggle/data/BIAT.csv')
if 'Date' in df.columns:
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)

vol = df['Volume'].replace(0, 1)
vol_sma20 = vol.rolling(20).mean().bfill()
vol_std20 = vol.rolling(20).std().replace(0, 1e-6).bfill()
df['RVOL'] = vol / vol_sma20
df['Vol_ZScore'] = (vol - vol_sma20) / vol_std20

direction = np.sign(df['Close'].diff()).fillna(0)
df['OBV'] = (direction * vol).cumsum()
df['OBV_Slope5'] = df['OBV'].diff(5).fillna(0)

# ATR
high = df['High'].values
low = df['Low'].values
close = df['Close'].values
open_p = df['Open'].values
close_prev = np.roll(close, 1)
close_prev[0] = close[0]

tr = np.maximum(high - low, np.maximum(np.abs(high - close_prev), np.abs(low - close_prev)))
atr = pd.Series(tr).rolling(14).mean().bfill().values

c_s = pd.Series(close)
o_s = pd.Series(open_p)
pullback = ((c_s.shift(1) < c_s.shift(4)) | (c_s.shift(1) < c_s.shift(3))).fillna(False).values
prev_c, prev_o = np.roll(close, 1), np.roll(open_p, 1)
bullish_engulfing = pullback & (prev_c < prev_o) & (close > open_p) & (open_p <= prev_c) & (close >= prev_o)
body = np.maximum(np.abs(close - open_p), 0.01)
lower_wick = np.minimum(open_p, close) - low
upper_wick = high - np.maximum(open_p, close)
hammer = pullback & (lower_wick >= 1.5 * body) & (upper_wick <= 0.6 * body) & (close > open_p)

bullish_pattern = bullish_engulfing | hammer
multimodal_gate = bullish_pattern & (df['RVOL'].values >= 1.2) & (df['OBV_Slope5'].values > 0)

# Fast simulation with numpy
def fast_simulate(signals):
    capital = 10000.0
    equity = [capital]
    trades = []
    in_trade = False
    entry = 0.0
    sl = 0.0
    tp = 0.0
    shs = 0
    hold = 0
    
    n_days = len(close)
    for i in range(20, n_days):
        if in_trade:
            hold += 1
            hit_tp = high[i] >= tp
            hit_sl = low[i] <= sl
            time_exit = hold >= 10
            
            if hit_tp:
                capital += (tp - entry) * shs
                trades.append(tp / entry - 1.0)
                in_trade = False
            elif hit_sl:
                capital += (sl - entry) * shs
                trades.append(sl / entry - 1.0)
                in_trade = False
            elif time_exit:
                capital += (close[i] - entry) * shs
                trades.append(close[i] / entry - 1.0)
                in_trade = False
        else:
            if signals[i]:
                in_trade = True
                entry = close[i]
                sl = entry - 1.5 * atr[i]
                tp = entry + 2.5 * atr[i]
                risk = max(entry - sl, 0.01)
                shs = int((capital * 0.02) / risk)
                hold = 0
        equity.append(capital)
        
    s = pd.Series(equity)
    mdd = ((s.cummax() - s) / s.cummax()).max()
    ret = pd.Series(trades) if trades else pd.Series([0.0])
    sharpe = (ret.mean() / (ret.std() + 1e-6)) * np.sqrt(252/10) if len(ret) > 1 else 0.0
    return len(trades), mdd, sharpe

n_vis, mdd_vis, sh_vis = fast_simulate(bullish_pattern)
n_multi, mdd_multi, sh_multi = fast_simulate(multimodal_gate)

print(f"Strategy A (Vision Alone) : Trades = {n_vis} | MDD = {mdd_vis:.2%} | Sharpe = {sh_vis:.2f}")
print(f"Strategy B (Heuristic Gate): Trades = {n_multi} | MDD = {mdd_multi:.2%} | Sharpe = {sh_multi:.2f}")

# 1,000 Random Filters
rng = np.random.RandomState(42)
vis_indices = np.where(bullish_pattern)[0]
rand_mdds, rand_sharpes = [], []

for _ in range(1000):
    rand_sig = np.zeros(len(close), dtype=bool)
    chosen = rng.choice(vis_indices, size=n_multi, replace=False)
    rand_sig[chosen] = True
    _, mdd_r, sh_r = fast_simulate(rand_sig)
    rand_mdds.append(mdd_r)
    rand_sharpes.append(sh_r)

print("\n--- 1,000 Random Filter Control Runs (Keeping same 20 trades) ---")
print(f"Random Filter Mean MDD   : {np.mean(rand_mdds):.2%} (5th-95th percentile: [{np.percentile(rand_mdds, 5):.2%}, {np.percentile(rand_mdds, 95):.2%}])")
print(f"Random Filter Mean Sharpe: {np.mean(rand_sharpes):.2f} (5th-95th percentile: [{np.percentile(rand_sharpes, 5):.2f}, {np.percentile(rand_sharpes, 95):.2f}])")
print(f"% of Random Filters where MDD was <= Heuristic Gate MDD (3.0%): {(np.array(rand_mdds) <= mdd_multi).mean():.2%}")
