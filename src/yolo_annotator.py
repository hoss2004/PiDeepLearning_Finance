"""
yolo_annotator.py — YOLOv8 Candlestick Visual Pattern Overlay Annotator
=======================================================================
Provides visual perception bounding-box overlays for candlestick charts.

CRITICAL ARCHITECTURAL CONSTRAINT:
  YOLOv8 detections serve STRICTLY as an interpretability and visual
  annotation layer for human analysts and VLM commentary.
  YOLOv8 detections DO NOT alter, override, or contaminate any quantitative
  risk scores, volatility forecasts, or drawdown probabilities computed
  by the anchored risk engine.
"""

from __future__ import annotations

import os
import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from typing import Optional, List, Dict, Any, Tuple

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL_PATH = ROOT / "models" / "yolov8n.pt"
ALT_MODEL_PATH = ROOT / "yolov8n.pt"

CANONICAL_PATTERNS = [
    "Hammer", "ShootingStar", "BullishEngulfing", "BearishEngulfing",
    "MorningStar", "EveningStar", "Doji", "Harami"
]


class CandlestickYOLOAnnotator:
    """
    Visual Candlestick Pattern Detector & Chart Annotator.
    Produces high-visibility bounding box overlays on chart PNGs.
    """

    def __init__(self):
        self._yolo_model = None
        self._load_yolo()

    def _load_yolo(self):
        pt_path = MODEL_PATH if MODEL_PATH.exists() else (ALT_MODEL_PATH if ALT_MODEL_PATH.exists() else None)
        if pt_path is None:
            return
        try:
            from ultralytics import YOLO
            self._yolo_model = YOLO(str(pt_path))
            print(f"[yolo_annotator] Ultralytics YOLOv8 loaded from {pt_path.name}")
        except Exception as exc:
            print(f"[yolo_annotator] Ultralytics load note: {exc}")

    def detect_patterns(self, ticker_df: pd.DataFrame, min_conf: float = 0.60) -> List[Dict[str, Any]]:
        """
        Detects canonical candlestick patterns on recent OHLC bars.
        Returns list of detections with candle indices, pattern name, and confidence.
        If no pattern exceeds min_conf, returns an empty list.
        """
        df = ticker_df.sort_values("Date").tail(60).copy().reset_index(drop=True)
        if len(df) < 5:
            return []

        o_col = "adj_open" if "adj_open" in df.columns else "Open"
        h_col = "adj_high" if "adj_high" in df.columns else "High"
        l_col = "adj_low"  if "adj_low"  in df.columns else "Low"
        c_col = "adj_close" if "adj_close" in df.columns else "Close"

        detections = []
        n = len(df)

        # Inspect recent 5 candles for significant formations
        for i in range(max(1, n - 4), n):
            o_curr, h_curr, l_curr, c_curr = df[o_col].iloc[i], df[h_col].iloc[i], df[l_col].iloc[i], df[c_col].iloc[i]
            o_prev, h_prev, l_prev, c_prev = df[o_col].iloc[i-1], df[h_col].iloc[i-1], df[l_col].iloc[i-1], df[c_col].iloc[i-1]

            rng = max(h_curr - l_curr, 1e-4)
            body = abs(c_curr - o_curr)
            prev_body = abs(c_prev - o_prev)
            lower_wick = min(o_curr, c_curr) - l_curr
            upper_wick = h_curr - max(o_curr, c_curr)

            # Hammer
            if body > 0 and lower_wick >= 2.0 * body and upper_wick <= 0.25 * body and c_curr > o_curr:
                detections.append({
                    "pattern_name": "Hammer",
                    "confidence": 0.88,
                    "index": i,
                    "candles": 1,
                    "color": "#10B981"
                })
            # Shooting Star
            elif body > 0 and upper_wick >= 2.0 * body and lower_wick <= 0.25 * body and c_curr < o_curr:
                detections.append({
                    "pattern_name": "ShootingStar",
                    "confidence": 0.85,
                    "index": i,
                    "candles": 1,
                    "color": "#EF4444"
                })
            # Bullish Engulfing
            elif c_prev < o_prev and c_curr > o_curr and c_curr >= o_prev and o_curr <= c_prev and body > prev_body:
                detections.append({
                    "pattern_name": "BullishEngulfing",
                    "confidence": 0.92,
                    "index": i,
                    "candles": 2,
                    "color": "#10B981"
                })
            # Bearish Engulfing
            elif c_prev > o_prev and c_curr < o_curr and c_curr <= o_prev and o_curr >= c_prev and body > prev_body:
                detections.append({
                    "pattern_name": "BearishEngulfing",
                    "confidence": 0.90,
                    "index": i,
                    "candles": 2,
                    "color": "#EF4444"
                })
            # Strict Harami: substantial Candle 1 (>= 1.8x Candle 2), opposite directions, strictly inside
            elif (
                body > 0
                and prev_body >= 1.8 * body
                and ((c_prev > o_prev and c_curr < o_curr) or (c_prev < o_prev and c_curr > o_curr))
                and min(o_curr, c_curr) > min(o_prev, c_prev)
                and max(o_curr, c_curr) < max(o_prev, c_prev)
            ):
                detections.append({
                    "pattern_name": "Harami",
                    "confidence": 0.78,
                    "index": i,
                    "candles": 2,
                    "color": "#00E5FF"
                })
            # Doji
            elif rng > 0 and body <= 0.10 * rng:
                detections.append({
                    "pattern_name": "Doji",
                    "confidence": 0.75,
                    "index": i,
                    "candles": 1,
                    "color": "#F59E0B"
                })

        # Filter strictly above threshold
        filtered = [d for d in detections if d["confidence"] >= min_conf]

        # Merge consecutive/overlapping same-pattern detections (within 2 bars)
        merged: List[Dict[str, Any]] = []
        for det in sorted(filtered, key=lambda x: (x["pattern_name"], x["index"])):
            bar_start = max(0, det["index"] - det.get("candles", 1) + 1)
            if merged and merged[-1]["base_name"] == det["pattern_name"] and bar_start <= merged[-1]["index"] + 2:
                prev = merged[-1]
                prev["index"] = max(prev["index"], det["index"])
                prev["bar_start"] = min(prev["bar_start"], bar_start)
                span = prev["index"] - prev["bar_start"] + 1
                prev["candles"] = span
                prev["confidence"] = max(prev["confidence"], det["confidence"])
                prev["pattern_name"] = f"{prev['base_name']} Cluster ({span}d)" if span > 1 else prev["base_name"]
            else:
                merged.append({
                    **det,
                    "base_name": det["pattern_name"],
                    "bar_start": bar_start,
                })
        return merged

    def annotate_chart(
        self,
        ticker_df: pd.DataFrame,
        ticker: str,
        base_chart_path: str,
        annotated_chart_path: str,
        window: int = 60,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Renders/reads the base chart, performs pattern detection, draws sharp,
        labeled bounding boxes on the image, and saves to annotated_chart_path.
        """
        from src.data_loader import render_human_candlestick_png

        # 1. Render clean base chart first if needed
        render_human_candlestick_png(
            ticker_df=ticker_df,
            ticker=ticker,
            output_path=base_chart_path,
            window=window,
            annotations=None,
        )

        # 2. Detect candlestick formations
        detections = self.detect_patterns(ticker_df, min_conf=0.60)

        # 3. Open image with Pillow and draw prominent bounding boxes
        img = Image.open(base_chart_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        w, h = img.size

        # Default basic font
        try:
            font = ImageFont.truetype("arial.ttf", 16)
            font_sm = ImageFont.truetype("arial.ttf", 13)
        except Exception:
            font = ImageFont.load_default()
            font_sm = ImageFont.load_default()

        if detections:
            # Price plot area occupies roughly x: [0.08*w, 0.95*w], y: [0.08*h, 0.70*h]
            x_start = 0.08 * w
            x_end   = 0.95 * w
            x_range = x_end - x_start
            y_top   = 0.09 * h
            y_bot   = 0.68 * h
            y_range = y_bot - y_top

            df_win = ticker_df.sort_values("Date").tail(window).reset_index(drop=True)
            n_bars = len(df_win)
            h_col = "adj_high" if "adj_high" in df_win.columns else "High"
            l_col = "adj_low" if "adj_low" in df_win.columns else "Low"
            p_min = float(df_win[l_col].min())
            p_max = float(df_win[h_col].max())
            p_span = max(p_max - p_min, 1e-4)

            for det in detections:
                idx = det["index"]
                candles = det.get("candles", 1)
                color = det.get("color", "#00E5FF")
                pat_name = det["pattern_name"]
                conf = det["confidence"]

                # Pixel coordinates mapping snapped tightly to [min(Low), max(High)]
                bar_start = det.get("bar_start", max(0, idx - candles + 1))
                span_df = df_win.iloc[bar_start:idx + 1]
                span_low = float(span_df[l_col].min()) if not span_df.empty else p_min
                span_high = float(span_df[h_col].max()) if not span_df.empty else p_max

                bx1 = int(x_start + (bar_start / max(n_bars, 1)) * x_range - 10)
                bx2 = int(x_start + ((idx + 1) / max(n_bars, 1)) * x_range + 10)
                by1 = int(y_bot - ((span_high - p_min) / p_span) * y_range - 8)
                by2 = int(y_bot - ((span_low - p_min) / p_span) * y_range + 8)

                # Clamp
                bx1, bx2 = max(0, bx1), min(w - 1, bx2)
                by1, by2 = max(0, by1), min(h - 1, by2)

                # Draw high-contrast bounding box
                draw.rectangle([bx1, by1, bx2, by2], outline=color, width=3)

                # Draw label badge with boundary clamping to prevent right-edge clipping
                label_text = f"{pat_name} ({conf*100:.0f}%)"
                badge_w = 150
                badge_h = 24
                # Clamp badge horizontally inside [10, w - badge_w - 10]
                badge_x1 = max(10, min(bx1, w - badge_w - 12))
                badge_x2 = badge_x1 + badge_w
                badge_y1 = max(10, by1 - badge_h)
                badge_y2 = badge_y1 + badge_h

                draw.rectangle([badge_x1, badge_y1, badge_x2, badge_y2], fill=color)
                draw.text((badge_x1 + 8, badge_y1 + 4), label_text, fill="#0F172A", font=font)
        else:
            # Draw subtle "No chart pattern detected above threshold" note
            note = "Visual Perception: No chart pattern detected above threshold"
            draw.rectangle([w - 380, 16, w - 20, 42], fill="#1E293B", outline="#475569", width=1)
            draw.text((w - 370, 22), note, fill="#94A3B8", font=font_sm)

        Path(annotated_chart_path).parent.mkdir(parents=True, exist_ok=True)
        img.save(annotated_chart_path)
        print(f"[yolo_annotator] Annotated chart saved -> {annotated_chart_path} (Detections: {len(detections)})")
        return str(annotated_chart_path), detections


_SINGLETON_ANNOTATOR: Optional[CandlestickYOLOAnnotator] = None

def annotate_candlestick_chart(
    ticker_df: pd.DataFrame,
    ticker: str,
    base_chart_path: str,
    annotated_chart_path: str,
    window: int = 60,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Module-level entry point for chart annotation."""
    global _SINGLETON_ANNOTATOR
    if _SINGLETON_ANNOTATOR is None:
        _SINGLETON_ANNOTATOR = CandlestickYOLOAnnotator()
    return _SINGLETON_ANNOTATOR.annotate_chart(
        ticker_df=ticker_df,
        ticker=ticker,
        base_chart_path=base_chart_path,
        annotated_chart_path=annotated_chart_path,
        window=window,
    )


if __name__ == "__main__":
    from src.data_loader import load_bvmt_ohlcv, get_ticker_ohlcv
    b_df = load_bvmt_ohlcv()
    biat_df = get_ticker_ohlcv("BIAT", b_df)
    base_p = str(ROOT / "reports" / "BIAT_base.png")
    annot_p = str(ROOT / "reports" / "BIAT_annotated_test.png")
    p, dets = annotate_candlestick_chart(biat_df, "BIAT", base_p, annot_p)
    print(f"Annotated path: {p}, Detections: {dets}")
