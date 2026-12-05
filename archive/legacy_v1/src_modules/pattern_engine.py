"""
Pattern Engine using pandas-ta:
Recognizes standard Japanese candlestick patterns on OHLCV DataFrames.
Maps patterns to categorical classes for training Deep Learning and ML models.
"""

import pandas as pd
import numpy as np

# Core candlestick patterns monitored
TARGET_PATTERNS = [
    "engulfing",     # Bullish/Bearish Engulfing
    "hammer",        # Hammer (Bullish reversal)
    "shootingstar",  # Shooting Star (Bearish reversal)
    "morningstar",   # Morning Star (3-candle bullish reversal)
    "eveningstar",   # Evening Star (3-candle bearish reversal)
    "doji",          # Doji (Indecision)
    "harami",        # Harami (Inside-bar consolidation)
]

# Canonical 8 classes and exact integer indexing used during model training
CLASSES = [
    "Hammer",           # Class 0
    "ShootingStar",     # Class 1
    "BullishEngulfing", # Class 2
    "BearishEngulfing", # Class 3
    "MorningStar",      # Class 4
    "EveningStar",      # Class 5
    "Doji",             # Class 6
    "Harami",           # Class 7
]

CLASS_MAP = {name: i for i, name in enumerate(CLASSES)}
# Add aliases for snake_case formatting
CLASS_MAP.update({
    "Shooting_Star": 1,
    "Bullish_Engulfing": 2,
    "Bearish_Engulfing": 3,
    "Morning_Star": 4,
    "Evening_Star": 5,
})

INV_CLASS_MAP = {i: name for i, name in enumerate(CLASSES)}

def detect_candlestick_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies pandas-ta candlestick pattern recognition across the entire price history.
    Creates a unified 'Pattern_Label' and 'Pattern_Class' column.
    """
    df = df.copy()
    
    try:
        import pandas_ta as ta
        # Run pattern recognition using pandas-ta
        cdl_df = df.ta.cdl_pattern(name=TARGET_PATTERNS)
    except ImportError:
        # Vectorized mathematical fallback if pandas-ta is not yet installed
        cdl_df = _mathematical_pattern_detector(df)
        
    df['Pattern_Class'] = -1
    df['Pattern_Label'] = "No_Pattern"

    # Map detected signals (values are typically +100 for bullish, -100 for bearish)
    for col in cdl_df.columns:
        col_lower = col.lower()
        if "engulfing" in col_lower:
            df.loc[cdl_df[col] > 0, 'Pattern_Class'] = CLASS_MAP["BullishEngulfing"]
            df.loc[cdl_df[col] > 0, 'Pattern_Label'] = "BullishEngulfing"
            df.loc[cdl_df[col] < 0, 'Pattern_Class'] = CLASS_MAP["BearishEngulfing"]
            df.loc[cdl_df[col] < 0, 'Pattern_Label'] = "BearishEngulfing"
        elif "hammer" in col_lower:
            df.loc[cdl_df[col] > 0, 'Pattern_Class'] = CLASS_MAP["Hammer"]
            df.loc[cdl_df[col] > 0, 'Pattern_Label'] = "Hammer"
        elif "shootingstar" in col_lower:
            df.loc[cdl_df[col] < 0, 'Pattern_Class'] = CLASS_MAP["ShootingStar"]
            df.loc[cdl_df[col] < 0, 'Pattern_Label'] = "ShootingStar"
        elif "morningstar" in col_lower:
            df.loc[cdl_df[col] > 0, 'Pattern_Class'] = CLASS_MAP["MorningStar"]
            df.loc[cdl_df[col] > 0, 'Pattern_Label'] = "MorningStar"
        elif "eveningstar" in col_lower:
            df.loc[cdl_df[col] < 0, 'Pattern_Class'] = CLASS_MAP["EveningStar"]
            df.loc[cdl_df[col] < 0, 'Pattern_Label'] = "EveningStar"
        elif "doji" in col_lower:
            df.loc[cdl_df[col] != 0, 'Pattern_Class'] = CLASS_MAP["Doji"]
            df.loc[cdl_df[col] != 0, 'Pattern_Label'] = "Doji"
        elif "harami" in col_lower:
            df.loc[cdl_df[col] != 0, 'Pattern_Class'] = CLASS_MAP["Harami"]
            df.loc[cdl_df[col] != 0, 'Pattern_Label'] = "Harami"

    return df

def _mathematical_pattern_detector(df: pd.DataFrame) -> pd.DataFrame:
    """
    Exact mathematical definitions for classic patterns as fallback:
    - Real Body = abs(Close - Open)
    - Upper Shadow = High - max(Open, Close)
    - Lower Shadow = min(Open, Close) - Low
    - Candle Range = High - Low
    """
    res = pd.DataFrame(index=df.index)
    o, h, l, c = df['Open'], df['High'], df['Low'], df['Close']
    
    body = (c - o).abs()
    candle_range = (h - l).replace(0, 1e-6)
    upper_shadow = h - np.maximum(o, c)
    lower_shadow = np.minimum(o, c) - l

    # Doji: Body <= 10% of total candle range
    res['CDL_DOJI'] = np.where(body <= 0.10 * candle_range, 100, 0)

    # Hammer: Small body at top, lower shadow >= 2x body, tiny upper shadow
    res['CDL_HAMMER'] = np.where(
        (lower_shadow >= 2 * body) & 
        (upper_shadow <= 0.2 * body) & 
        (body > 0.05 * candle_range), 
        100, 0
    )

    # Shooting Star: Small body at bottom, upper shadow >= 2x body
    res['CDL_SHOOTINGSTAR'] = np.where(
        (upper_shadow >= 2 * body) & 
        (lower_shadow <= 0.2 * body) & 
        (body > 0.05 * candle_range), 
        -100, 0
    )

    # Engulfing (2-candle pattern): Today's body engulfs previous day's body
    prev_o, prev_c = o.shift(1), c.shift(1)
    bullish_engulf = (prev_c < prev_o) & (c > o) & (c >= prev_o) & (o <= prev_c)
    bearish_engulf = (prev_c > prev_o) & (c < o) & (c <= prev_o) & (o >= prev_c)
    res['CDL_ENGULFING'] = np.where(bullish_engulf, 100, np.where(bearish_engulf, -100, 0))

    # Harami (2-candle pattern): Today's body is engulfed within previous day's body
    is_harami = (np.maximum(o, c) <= np.maximum(prev_o, prev_c)) & (np.minimum(o, c) >= np.minimum(prev_o, prev_c))
    res['CDL_HARAMI'] = np.where(is_harami, 100, 0)

    return res
