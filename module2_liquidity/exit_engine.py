"""Deterministic exit-risk engine. Computes sessions-to-exit, impact, horizon risk, ladder.
Consumes stacked predictions + conformal intervals + Kaggle history for risk params.
Run: python exit_engine.py
"""
import json
import numpy as np, pandas as pd
from config import ROOT, SEED, CAP, Z

(ROOT / "outputs").mkdir(exist_ok=True)

# Configuration
H = 20  # horizon for predictions
X_DEFAULT = 1000.0  # default order size in TND

# Load conformal calibration residuals (from 2021-H2)
cal = pd.read_csv(ROOT / "outputs" / f"preds_conformal_calib_h{H}_stacked.csv", parse_dates=["date"])
residuals = cal["abs_err"].values
print(f"Loaded {len(residuals)} conformal residuals from 2021-H2")

# Load test predictions
test = pd.read_csv(ROOT / "outputs" / f"preds_test_h{H}_stacked.csv", parse_dates=["date"])
last_date = test.date.max()
print(f"Computing exit-risk for date: {last_date}")

# Filter to the last date
cards = test[test.date == last_date].copy()
print(f"Tickers with predictions on {last_date}: {len(cards)}")

# Load Kaggle history to compute volatility and Amihud
kaggle = pd.read_csv(ROOT / "data" / "processed" / "train_frame.csv", parse_dates=["date"])
kaggle = kaggle[kaggle.date <= last_date].copy()  # up to last_date
kaggle = kaggle.sort_values(["ticker", "date"])

# Compute daily returns
kaggle["ret"] = kaggle.groupby("ticker").close.pct_change()

# Compute volatility (20-day rolling std of returns)
vol = kaggle.groupby("ticker").ret.rolling(20, min_periods=10).std().groupby("ticker").last()

# Compute Amihud (|ret| / value_tnd)
kaggle["amihud"] = (kaggle.ret.abs() / kaggle.value_tnd.replace(0, np.nan))
amihud = kaggle.groupby("ticker").amihud.rolling(20, min_periods=10).mean().groupby("ticker").last()

# Merge into cards
cards = cards.set_index("ticker")
cards["vol20"] = vol
cards["amihud20"] = amihud
cards = cards.reset_index()

def bootstrap_daily_value(pred_log1p, residuals, n=2000, seed=SEED):
    """Generate bootstrap samples of daily traded value (TND)."""
    rng = np.random.default_rng(seed)
    eps = rng.choice(residuals, size=n, replace=True)
    return np.expm1(pred_log1p + eps).clip(min=0.0)

def exit_card(X, v_samples, sigma_d, amihud_hat, cap=CAP, z=Z):
    """Compute exit-risk metrics."""
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.ceil(X / (cap * v_samples))
        s[np.isnan(s)] = np.inf
    p50, p90 = np.quantile(s, [0.5, 0.9])
    p_trapped = float(np.mean(np.isinf(s)))
    
    impact_tnd = amihud_hat * X if np.isfinite(amihud_hat) else np.inf
    horizon_risk_tnd = (z * sigma_d * np.sqrt(p50) * X 
                        if np.isfinite(p50) and sigma_d > 0 else None)
    
    p_exit_by = {str(d): float(np.mean(s <= d)) for d in (1, 5, 10)}
    
    return {
        "sessions_p50": int(p50) if np.isfinite(p50) else None,
        "sessions_p90": int(p90) if np.isfinite(p90) else None,
        "p_trapped": p_trapped,
        "impact_tnd": float(impact_tnd) if np.isfinite(impact_tnd) else None,
        "horizon_risk_tnd": float(horizon_risk_tnd) if horizon_risk_tnd is not None else None,
        "p_exit_by": p_exit_by,
    }

# Compute exit cards for all tickers on last_date
results = []
for row in cards.itertuples(index=False):
    ticker = row.ticker
    pred = row.pred_stack
    sigma_d = row.vol20 if not pd.isna(row.vol20) else 0.0
    amihud_hat = row.amihud20 if not pd.isna(row.amihud20) else np.nan
    
    v_samples = bootstrap_daily_value(pred, residuals)
    card = exit_card(X_DEFAULT, v_samples, sigma_d, amihud_hat)
    card["ticker"] = ticker
    card["order_size_tnd"] = X_DEFAULT
    card["pred_log1p_value"] = float(pred)
    results.append(card)

results_df = pd.DataFrame(results)
results_df.to_csv(ROOT / "outputs" / "exit_cards.csv", index=False)

# Compute portfolio ladder for a sample portfolio
sample_portfolio = {"SFBT": 10000, "BNA": 5000, "BIAT": 5000, "ATB": 3000}
total = sum(sample_portfolio.values())
ladder = {str(h): 0.0 for h in (1, 5, 10)}
for ticker, X in sample_portfolio.items():
    card = results_df[results_df.ticker == ticker]
    if len(card) > 0:
        card = card.iloc[0]
        for h in (1, 5, 10):
            ladder[str(h)] += X * card.p_exit_by[str(h)]
ladder = {h: round(v / total, 4) for h, v in ladder.items()}

print("\n=== EXIT RISK CARDS (top 10 by liquidity, lowest sessions) ===")
print(results_df.nsmallest(10, "sessions_p50").to_string(index=False))

print("\n=== PORTFOLIO LADDER (sample holdings) ===")
print(f"Holdings: {sample_portfolio}")
print(f"Ladder (share of portfolio exitable):")
for h, v in ladder.items():
    print(f"  {h} sessions: {v:.2%}")

# Save full results as JSON (v2: use set_index to make ticker the key)
results_dict = results_df.set_index("ticker").to_dict("index")
(ROOT / "outputs" / "exit_cards.json").write_text(json.dumps(results_dict, indent=2))
print(f"\nSaved exit_cards.json ({len(results)} tickers)")