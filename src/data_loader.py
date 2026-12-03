"""
data_loader.py — BVMT Data Ingestion & Dual Chart Rendering
============================================================
Loads the master parquets (bvmt_2010_2026, tunindex_2010_2026, ml_dataset),
provides fault-tolerant online refresh from Sikafinance for recent EOD prices,
and offers two chart renderers:
  1. `render_chart_128`: Exact 128×128×3 uint8 CNN tensor (Ch0=Candle+MA20,
     Ch1=LogVol+Vol20, Ch2=RelativeStrength vs TUNINDEX).
  2. `render_human_candlestick_png`: High-resolution, presentation-grade
     candlestick PNG with price grid, dates, volume panel, and moving average
     for ReportLab PDF reports and YOLO visual annotation.

All paths are resolved relative to the repository root using pathlib.Path.
"""

from __future__ import annotations

import os
import warnings
import requests
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Optional, Tuple

warnings.filterwarnings("ignore", category=FutureWarning)

# ── Root-relative paths ──────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_RAW       = ROOT / "data" / "raw"

BVMT_PARQUET   = DATA_PROCESSED / "bvmt_2010_2026.parquet"
TUNI_PARQUET   = DATA_PROCESSED / "tunindex_2010_2026.parquet"
ML_PARQUET     = DATA_PROCESSED / "ml_dataset.parquet"

_SIKA_URL = "https://www.sikafinance.com/api/general/GetHistos"
_SIKA_HEADERS = {
    "Content-Type": "application/json;charset=UTF-8",
    "Accept":       "application/json, text/plain, */*",
    "Origin":       "https://www.sikafinance.com",
    "Referer":      "https://www.sikafinance.com/",
}


# ─────────────────────────────────────────────────────────────────────────────
# 1. PARQUET LOADERS
# ─────────────────────────────────────────────────────────────────────────────

def load_bvmt_ohlcv() -> pd.DataFrame:
    """Load adjusted BVMT OHLCV (57k+ rows, 20 core liquid tickers, 2010–2026)."""
    if not BVMT_PARQUET.exists():
        raise FileNotFoundError(f"BVMT parquet not found at {BVMT_PARQUET}")
    df = pd.read_parquet(BVMT_PARQUET)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values(["Ticker", "Date"]).reset_index(drop=True)


def load_tunindex() -> pd.DataFrame:
    """Load TUNINDEX daily index history (2010–2026). Guarantees 'Close' and 'adj_close'."""
    if not TUNI_PARQUET.exists():
        raise FileNotFoundError(f"TUNINDEX parquet not found at {TUNI_PARQUET}")
    df = pd.read_parquet(TUNI_PARQUET)
    df["Date"] = pd.to_datetime(df["Date"])
    if "Close" in df.columns and "adj_close" not in df.columns:
        df["adj_close"] = df["Close"]
    elif "adj_close" in df.columns and "Close" not in df.columns:
        df["Close"] = df["adj_close"]
    return df.sort_values("Date").reset_index(drop=True)


def load_ml_dataset() -> pd.DataFrame:
    """Load the engineered ML feature dataset (57,429 rows × 69 columns)."""
    if not ML_PARQUET.exists():
        raise FileNotFoundError(f"ML dataset parquet not found at {ML_PARQUET}")
    df = pd.read_parquet(ML_PARQUET)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values(["Ticker", "Date"]).reset_index(drop=True)


def get_ticker_ohlcv(ticker: str, df_bvmt: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Extract OHLCV rows for a specific ticker, loading from disk if needed."""
    if df_bvmt is None:
        df_bvmt = load_bvmt_ohlcv()
    sub = df_bvmt[df_bvmt["Ticker"] == ticker].copy()
    if sub.empty:
        available = sorted(df_bvmt["Ticker"].unique())
        raise ValueError(f"Ticker '{ticker}' not found. Available tickers: {available}")
    return sub.sort_values("Date").reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 2. ONLINE REFRESH (Sikafinance API with Offline Parquet Fallback)
# ─────────────────────────────────────────────────────────────────────────────

def refresh_eod_sikafinance(
    ticker: str,
    start: str = "2026-01-01",
    end: Optional[str] = None,
    timeout: int = 10,
) -> pd.DataFrame:
    """
    Fetch recent EOD quotes from Sikafinance API for real-time monitoring.
    Falls back gracefully to the cached local parquet on any network or parsing error.
    """
    if end is None:
        end = datetime.today().strftime("%Y-%m-%d")
    payload = {
        "code": ticker,
        "market": "BVMT",
        "dateMin": start,
        "dateMax": end,
    }
    try:
        resp = requests.post(_SIKA_URL, json=payload, headers=_SIKA_HEADERS, timeout=timeout)
        resp.raise_for_status()
        raw = resp.json()
        if raw and isinstance(raw, list):
            df = pd.DataFrame(raw)
            col_map = {"d": "Date", "o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"}
            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
            df["Date"] = pd.to_datetime(df["Date"])
            df["Ticker"] = ticker
            num_cols = ["Open", "High", "Low", "Close", "Volume"]
            for col in num_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df.dropna(subset=["Date", "Close"]).sort_values("Date").reset_index(drop=True)
            if not df.empty:
                return df
    except Exception as exc:
        print(f"[data_loader] Sikafinance online fetch skipped for {ticker} ({exc}); using cached parquet.")

    # Fallback: slice from local parquet
    df_bvmt = load_bvmt_ohlcv()
    sub = df_bvmt[df_bvmt["Ticker"] == ticker]
    sub = sub[sub["Date"] >= pd.Timestamp(start)]
    return sub.copy().reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 3. CANONICAL 128×128×3 MINIMALIST CHART TENSOR RENDERER (NB03/04/05)
# ─────────────────────────────────────────────────────────────────────────────

def render_chart_128(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    tun_closes: Optional[np.ndarray] = None,
    window: int = 60,
) -> np.ndarray:
    """
    Exact 128×128×3 uint8 chart tensor matching NB03/NB04/NB05:
      - Ch0: Candlestick wicks (val=180), body (green=255, red=120) + 20-day MA (val=255)
      - Ch1: Normalized log-volume bars (val=160) + 20-day C2C volatility curve (val=255)
      - Ch2: 60-day Relative Strength curve (adj_close / TUNINDEX, val=255)
    """
    # Pad to window length if needed
    n = len(closes)
    if n < window:
        pad = window - n
        opens   = np.pad(opens, (pad, 0), mode='edge')
        highs   = np.pad(highs, (pad, 0), mode='edge')
        lows    = np.pad(lows, (pad, 0), mode='edge')
        closes  = np.pad(closes, (pad, 0), mode='edge')
        volumes = np.pad(volumes, (pad, 0), mode='edge')
        if tun_closes is not None:
            tun_closes = np.pad(tun_closes, (pad, 0), mode='edge')
    else:
        opens   = opens[-window:]
        highs   = highs[-window:]
        lows    = lows[-window:]
        closes  = closes[-window:]
        volumes = volumes[-window:]
        if tun_closes is not None:
            tun_closes = tun_closes[-window:]

    img = np.zeros((128, 128, 3), dtype=np.uint8)
    p_min = np.min(lows)
    p_max = np.max(highs)
    p_denom = max(p_max - p_min, 1e-6)

    # Y-mapping: price high -> y=5 (top), price low -> y=123 (bottom)
    y_o = np.clip(np.round(123.0 - ((opens - p_min) / p_denom) * 118.0).astype(int), 0, 127)
    y_h = np.clip(np.round(123.0 - ((highs - p_min) / p_denom) * 118.0).astype(int), 0, 127)
    y_l = np.clip(np.round(123.0 - ((lows - p_min) / p_denom) * 118.0).astype(int), 0, 127)
    y_c = np.clip(np.round(123.0 - ((closes - p_min) / p_denom) * 118.0).astype(int), 0, 127)

    # Ch0: Candlestick bars + 20-day MA
    for t in range(window):
        x = 4 + t * 2
        top_w = min(y_h[t], y_l[t])
        bot_w = max(y_h[t], y_l[t])
        img[top_w:bot_w + 1, x, 0] = 180

        top_b = min(y_o[t], y_c[t])
        bot_b = max(y_o[t], y_c[t])
        val = 255 if closes[t] >= opens[t] else 120
        img[top_b:bot_b + 1, max(0, x):min(128, x + 2), 0] = val

    if window >= 20:
        ma20 = np.convolve(closes, np.ones(20) / 20.0, mode='valid')
        ma_norm = (ma20 - p_min) / p_denom
        y_ma = np.clip(np.round(123.0 - ma_norm * 118.0).astype(int), 0, 127)
        for mi in range(len(ma20)):
            mt = 19 + mi
            mx = 4 + mt * 2
            img[max(0, y_ma[mi] - 1):min(128, y_ma[mi] + 2), max(0, mx):min(128, mx + 2), 0] = 255

    # Ch1: Normalized log-volume bars + 20-day C2C volatility curve
    log_v = np.log1p(volumes.astype(float))
    v_min, v_max = np.min(log_v), np.max(log_v)
    v_denom = max(v_max - v_min, 1e-6)
    v_h = np.clip(np.round(((log_v - v_min) / v_denom) * 118.0).astype(int), 0, 118)
    for t in range(window):
        x = 4 + t * 2
        top_v = 123 - v_h[t]
        img[top_v:124, max(0, x):min(128, x + 2), 1] = 160

    if window >= 20:
        ret_series = np.diff(np.log(np.maximum(closes, 1e-6)), prepend=np.log(max(closes[0], 1e-6)))
        vol20 = np.array([np.std(ret_series[max(0, t - 19):t + 1]) for t in range(window)])
        vol_min, vol_max = np.min(vol20), np.max(vol20)
        vol_denom = max(vol_max - vol_min, 1e-6)
        y_vol = np.clip(np.round(123.0 - ((vol20 - vol_min) / vol_denom) * 118.0).astype(int), 0, 127)
        for t in range(19, window):
            x = 4 + t * 2
            img[max(0, y_vol[t] - 1):min(128, y_vol[t] + 2), max(0, x):min(128, x + 2), 1] = 255

    # Ch2: 60-day Relative Strength curve (adj_close / TUNINDEX, normalized to 1.0 at start)
    if tun_closes is not None and len(tun_closes) == window:
        rs = closes / np.maximum(tun_closes, 1e-6)
        rs_norm = rs / max(rs[0], 1e-6)
        rs_min, rs_max = np.min(rs_norm), np.max(rs_norm)
        rs_denom = max(rs_max - rs_min, 1e-6)
        y_rs = np.clip(np.round(123.0 - ((rs_norm - rs_min) / rs_denom) * 118.0).astype(int), 0, 127)
        for t in range(window):
            x = 4 + t * 2
            img[max(0, y_rs[t] - 1):min(128, y_rs[t] + 2), max(0, x):min(128, x + 2), 2] = 255

    return img


# ─────────────────────────────────────────────────────────────────────────────
# 4. HIGH-RESOLUTION PRESENTATION CANDLESTICK PNG RENDERER
# ─────────────────────────────────────────────────────────────────────────────

def render_human_candlestick_png(
    ticker_df: pd.DataFrame,
    ticker: str,
    output_path: str,
    window: int = 60,
    annotations: Optional[list] = None,
) -> str:
    """
    Renders an institutional, publication-grade candlestick chart PNG using matplotlib.
    Includes OHLC wicks, colored bodies, 20-day moving average, volume bars,
    dates on x-axis, and optional YOLO detection bounding boxes.
    Saved to output_path and returns the path.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import matplotlib.dates as mdates

    df = ticker_df.sort_values("Date").tail(window).copy().reset_index(drop=True)
    if len(df) < 5:
        raise ValueError(f"Insufficient data to plot chart for {ticker} ({len(df)} rows).")

    # Resolve price columns
    o_col = "adj_open" if "adj_open" in df.columns else "Open"
    h_col = "adj_high" if "adj_high" in df.columns else "High"
    l_col = "adj_low"  if "adj_low"  in df.columns else "Low"
    c_col = "adj_close" if "adj_close" in df.columns else "Close"
    v_col = "Volume"

    fig, (ax_price, ax_vol) = plt.subplots(
        2, 1, figsize=(9.0, 5.0), dpi=150,
        gridspec_kw={"height_ratios": [3.2, 1.0], "hspace": 0.08}
    )

    fig.patch.set_facecolor("#0F172A")  # Dark slate background
    ax_price.set_facecolor("#1E293B")
    ax_vol.set_facecolor("#1E293B")

    # Grid
    ax_price.grid(True, linestyle=":", alpha=0.3, color="#94A3B8")
    ax_vol.grid(True, linestyle=":", alpha=0.3, color="#94A3B8")

    n = len(df)
    indices = np.arange(n)
    price_range = max(float(df[h_col].max() - df[l_col].min()), 1e-4)

    # Plot candlesticks
    for i in range(n):
        o = df[o_col].iloc[i]
        h = df[h_col].iloc[i]
        l = df[l_col].iloc[i]
        c = df[c_col].iloc[i]
        v = df[v_col].iloc[i]
        prev_c = df[c_col].iloc[i - 1] if i > 0 else o

        is_up = (c > o) or (c == o and c >= prev_c)
        body_color = "#10B981" if is_up else "#EF4444"  # Emerald vs Crimson
        wick_color = "#34D399" if is_up else "#F87171"

        # Wick
        ax_price.plot([i, i], [l, h], color=wick_color, linewidth=1.1, zorder=2)
        # Body (clean minimum visible thickness)
        body_bottom = min(o, c)
        body_height = max(abs(c - o), price_range * 0.006)
        rect = patches.Rectangle(
            (i - 0.32, body_bottom), 0.64, body_height,
            facecolor=body_color, edgecolor=body_color, linewidth=0.8, zorder=3
        )
        ax_price.add_patch(rect)

        # Volume bar
        vol_color = "#10B981" if is_up else "#EF4444"
        ax_vol.bar(i, v, width=0.64, color=vol_color, alpha=0.75, zorder=2)

    # 20-day Moving Average
    if n >= 20:
        ma20 = df[c_col].rolling(20).mean()
        ax_price.plot(indices, ma20, color="#38BDF8", linewidth=1.5, label="20-Day SMA", zorder=4)
        ax_price.legend(loc="upper left", facecolor="#1E293B", edgecolor="#475569", labelcolor="#F8FAFC", fontsize=8)

    # YOLO annotations overlay if provided
    if annotations:
        for ann in annotations:
            pat_name = ann.get("pattern_name", "Pattern")
            conf = ann.get("confidence", 0.0)
            # Annotate recent bar
            ann_idx = min(n - 1, ann.get("index", n - 2))
            ann_price = df[h_col].iloc[ann_idx]
            ax_price.annotate(
                f"{pat_name} ({conf*100:.0f}%)",
                xy=(ann_idx, ann_price),
                xytext=(ann_idx - 3, ann_price * 1.025),
                arrowprops=dict(facecolor="#F59E0B", edgecolor="#F59E0B", arrowstyle="->", lw=1.2),
                color="#FBBF24", fontsize=8, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#1E293B", edgecolor="#F59E0B", alpha=0.85)
            )

    # Axis styling
    last_dt = pd.to_datetime(df["Date"].iloc[-1]).strftime("%Y-%m-%d")
    first_dt = pd.to_datetime(df["Date"].iloc[0]).strftime("%Y-%m-%d")
    ax_price.set_title(
        f"BVMT Equities Perception: {ticker} (Last 60 Trading Days | {first_dt} -> {last_dt})",
        color="#F8FAFC", fontsize=11, fontweight="bold", pad=8
    )
    ax_price.set_ylabel("Adjusted Price (TND)", color="#94A3B8", fontsize=9)
    ax_vol.set_ylabel("Volume", color="#94A3B8", fontsize=8)
    ax_price.tick_params(colors="#94A3B8", labelsize=8, bottom=False, labelbottom=False)
    ax_vol.tick_params(colors="#94A3B8", labelsize=8)

    # X-axis tick dates
    step = max(1, n // 6)
    tick_indices = list(range(0, n, step))
    if tick_indices[-1] != n - 1:
        tick_indices.append(n - 1)
    tick_labels = [pd.to_datetime(df["Date"].iloc[idx]).strftime("%b %d") for idx in tick_indices]
    ax_vol.set_xticks(tick_indices)
    ax_vol.set_xticklabels(tick_labels, color="#94A3B8", fontsize=8)

    ax_price.set_xlim(-0.8, n - 0.2)
    ax_vol.set_xlim(-0.8, n - 0.2)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    return str(output_path)


# ─────────────────────────────────────────────────────────────────────────────
# 5. HIGH-LEVEL TENSOR BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def get_chart_tensor(
    ticker_df: pd.DataFrame,
    tunindex_df: Optional[pd.DataFrame] = None,
    window: int = 60,
) -> np.ndarray:
    """Convenience function: returns (128, 128, 3) uint8 tensor for a ticker OHLCV DataFrame."""
    df = ticker_df.sort_values("Date").tail(window).copy()
    o_col = "adj_open" if "adj_open" in df.columns else "Open"
    h_col = "adj_high" if "adj_high" in df.columns else "High"
    l_col = "adj_low"  if "adj_low"  in df.columns else "Low"
    c_col = "adj_close" if "adj_close" in df.columns else "Close"
    v_col = "Volume"

    opens   = df[o_col].values.astype(float)
    highs   = df[h_col].values.astype(float)
    lows    = df[l_col].values.astype(float)
    closes  = df[c_col].values.astype(float)
    volumes = df[v_col].values.astype(float)

    tun_closes = None
    if tunindex_df is not None and not tunindex_df.empty:
        tun_col = "adj_close" if "adj_close" in tunindex_df.columns else "Close"
        merged = df[["Date"]].merge(tunindex_df[["Date", tun_col]], on="Date", how="left")
        tun_closes = merged[tun_col].ffill().values.astype(float)

    return render_chart_128(opens, highs, lows, closes, volumes, tun_closes, window)


if __name__ == "__main__":
    print("[data_loader] Testing ingestion and dual chart renderers...")
    b_df = load_bvmt_ohlcv()
    t_df = load_tunindex()
    ml   = load_ml_dataset()
    biat = get_ticker_ohlcv("BIAT", b_df)
    t128 = get_chart_tensor(biat, t_df)
    print(f"  - 128x128x3 tensor shape: {t128.shape}, dtype: {t128.dtype}")
    test_png = ROOT / "reports" / "test_candle.png"
    render_human_candlestick_png(biat, "BIAT", str(test_png))
    print(f"  - Human candlestick PNG rendered: {test_png} (size: {test_png.stat().st_size} bytes)")
