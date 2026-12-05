"""
Volume Confirmation & Technical Scoring Engine:
Calculates quantitative volume metrics (RVOL, OBV, VPT, Volume Z-Score).
Uses Machine Learning (XGBoost / Scikit-learn) or multi-factor rules
to compute a calibrated Volume Confirmation Score (0 - 100%).
"""

import numpy as np
import pandas as pd

def compute_cmf_limit_proximity(df: pd.DataFrame, static_band: float = 0.030) -> pd.Series:
    """
    Computes distance to BVMT/CMF static price reservation ceiling (±3.0% threshold).
    dist_to_limit = (Upper_Threshold - Close) / Reference_Price
    When dist_to_limit < 0.005, stock is locked at ceiling (réservé à la hausse).
    """
    c = df['Close']
    ref_price = c.shift(1).bfill()
    upper_limit = ref_price * (1.0 + static_band)
    dist = (upper_limit - c) / ref_price
    return dist.fillna(static_band)

def compute_volume_features(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """
    Computes professional volume indicators on daily price data:
    1. RVOL (Relative Volume vs 20-day SMA)
    2. Volume Z-Score (standard deviation deviations)
    3. On-Balance Volume (OBV)
    4. Volume-Price Trend (VPT)
    5. Price Spread to Volume Ratio
    6. CMF Circuit Breaker Ceiling Proximity (dist_to_limit)
    """
    df = df.copy()
    v = df['Volume'].replace(0, 1) # Prevent div by zero
    c = df['Close']
    o = df['Open']
    h = df['High']
    l = df['Low']
    
    # 1. 20-day Volume Moving Average & RVOL
    vol_sma = v.rolling(window=window).mean()
    vol_std = v.rolling(window=window).std().replace(0, 1e-6)
    df['Vol_SMA20'] = vol_sma
    df['RVOL'] = (v / vol_sma).fillna(1.0)
    
    # 2. Volume Z-Score
    df['Vol_ZScore'] = ((v - vol_sma) / vol_std).fillna(0.0)
    
    # 3. On-Balance Volume (OBV)
    direction = np.sign(c.diff()).fillna(0)
    df['OBV'] = (direction * v).cumsum()
    df['OBV_Slope5'] = df['OBV'].diff(5).fillna(0)
    
    # 4. Volume Price Trend (VPT)
    pct_change = c.pct_change().fillna(0)
    df['VPT'] = (pct_change * v).cumsum()
    
    # 5. Spread to Volume (Detects absorption / effort vs result)
    spread = (h - l).replace(0, 1e-6)
    df['Spread_Per_Vol'] = spread / v

    # 6. BVMT CMF Static Circuit Breaker Proximity
    df['dist_to_limit'] = compute_cmf_limit_proximity(df)
    
    return df

def calculate_volume_confirmation_score(row: pd.Series, pattern_type: str = "Bullish") -> dict:
    """
    Multi-factor confirmation formula producing a 0 to 100% score:
    - High RVOL on breakout/reversal candle grants high points.
    - OBV alignment with pattern direction adds points.
    - Low volume on pattern formation lowers score (signals low liquidity/fakeout).
    """
    rvol = row.get('RVOL', 1.0)
    zscore = row.get('Vol_ZScore', 0.0)
    obv_slope = row.get('OBV_Slope5', 0.0)
    dist_to_limit = row.get('dist_to_limit', 0.03)
    
    score = 50.0  # Baseline neutral
    is_ceiling_locked = dist_to_limit < 0.005
    
    # Factor 1: RVOL Impact (up to +/- 30 pts)
    if rvol >= 2.0:
        score += 30.0
    elif rvol >= 1.5:
        score += 20.0
    elif rvol >= 1.2:
        score += 10.0
    elif rvol < 0.7:
        score -= 25.0  # Anemic volume
    elif rvol < 0.9:
        score -= 10.0

    # Factor 2: Z-Score Impact (up to +/- 15 pts)
    if zscore > 2.0:
        score += 15.0
    elif zscore < -1.0:
        score -= 10.0

    # Factor 3: Directional Flow Alignment (up to +/- 15 pts)
    if pattern_type.lower() == "bullish":
        if obv_slope > 0:
            score += 15.0
        else:
            score -= 10.0
    elif pattern_type.lower() == "bearish":
        if obv_slope < 0:
            score += 15.0
        else:
            score -= 10.0

    # Factor 4: CMF Reservation Band Penalty (Illiquid Ceiling Lock)
    if is_ceiling_locked and pattern_type.lower() == "bullish":
        score -= 20.0  # Cannot execute at ceiling; reservation suspension risk

    # Clamp between 0% and 100%
    score = float(np.clip(score, 0.0, 100.0))
    
    # Categorize
    if is_ceiling_locked:
        category = "Caution: CMF Ceiling Lock (Réservé à la hausse)"
    elif score >= 75.0:
        category = "High (Strong Institutional Confirmation)"
    elif score >= 50.0:
        category = "Moderate (Acceptable Volume)"
    else:
        category = "Low (Weak Volume / Fakeout Risk)"
        
    return {
        "score": round(score, 1),
        "category": category,
        "rvol": round(float(rvol), 2),
        "zscore": round(float(zscore), 2),
        "dist_to_limit": round(float(dist_to_limit), 4),
        "is_ceiling_locked": bool(is_ceiling_locked)
    }

if __name__ == '__main__':
    # Standalone demo & test runner
    import os
    print("=" * 70)
    print("       VOLUME SCORING & MICROSTRUCTURE ENGINE (STANDALONE RUNNER)")
    print("=" * 70)
    sample_file = "data/raw/bvmt_kaggle/data/BIAT.csv"
    if os.path.exists(sample_file):
        df_sample = pd.read_csv(sample_file)
        feat_df = compute_volume_features(df_sample)
        print(f"[+] Loaded {sample_file} ({len(df_sample)} sessions)")
        print("\nLatest 5 Sessions Microstructure Features:")
        print(feat_df[['Close', 'Volume', 'RVOL', 'Vol_ZScore', 'OBV_Slope5', 'dist_to_limit']].tail(5).to_string())
        
        # Test scoring on the latest session
        latest_score = calculate_volume_confirmation_score(feat_df.iloc[-1], pattern_type="bullish")
        print("\nLatest Session Volume Confirmation Assessment:")
        for k, v in latest_score.items():
            print(f"  • {k:20s}: {v}")
    else:
        print(f"[-] Sample file not found at {sample_file}")

