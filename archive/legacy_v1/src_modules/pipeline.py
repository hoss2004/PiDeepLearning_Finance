"""
Unified Inference Pipeline:
Combines Computer Vision (Candlestick Pattern Recognition from 2D Chart Images)
with Technical Volume Confirmation into a single multimodal decision engine.
"""

import os
import torch
import pandas as pd
from PIL import Image

from .pattern_engine import CLASSES, CLASS_MAP, INV_CLASS_MAP, detect_candlestick_patterns
from .volume_scorer import compute_volume_features, calculate_volume_confirmation_score
from .chart_renderer import render_candlestick_window
from .vision_model import build_vision_model, get_transforms

class ChartAndVolumeReader:
    def __init__(self, model_weights_path: str = None, device: str = None):
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
            
        self.num_classes = len(CLASSES)
        self.model = build_vision_model(num_classes=self.num_classes, pretrained=False)
        
        if model_weights_path and os.path.exists(model_weights_path):
            self.model.load_state_dict(torch.load(model_weights_path, map_location=self.device))
            print(f"[Model] Successfully loaded weights from {model_weights_path}")
        else:
            print("[Model Note] Running with initialized vision backbone (train or load weights for production).")
            
        self.model.to(self.device)
        self.model.eval()
        
        _, self.transform = get_transforms()

    def analyze_window(self, df_window: pd.DataFrame, temp_img_path: str = "temp_chart.png") -> dict:
        """
        Analyzes a recent rolling window of OHLCV data.
        Returns multimodal output:
        1. Pattern detected + Confidence
        2. Volume confirmation score (0 - 100%)
        3. Multimodal summary
        """
        if len(df_window) < 5:
            raise ValueError("Window must contain at least 5 candles.")

        # 1. Compute quantitative volume features
        df_feat = compute_volume_features(df_window, window=min(len(df_window), 20))
        latest_row = df_feat.iloc[-1]

        # 2. Render Candlestick + Volume Chart Image
        render_candlestick_window(df_window, temp_img_path)

        # 3. Vision Deep Learning Inference
        pil_img = Image.open(temp_img_path).convert('RGB')
        img_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(img_tensor)
            probs = torch.softmax(outputs, dim=1).squeeze(0)
            conf, pred_class_id = torch.max(probs, dim=0)
            
        detected_label = INV_CLASS_MAP.get(pred_class_id.item(), "No_Pattern")
        confidence_pct = round(float(conf.item()) * 100, 2)

        # 4. Determine pattern direction
        is_bullish = any(w in detected_label.lower() for w in ['bullish', 'hammer', 'morning'])
        is_bearish = any(w in detected_label.lower() for w in ['bearish', 'shooting', 'evening'])
        direction = "Bullish" if is_bullish else ("Bearish" if is_bearish else "Neutral")

        # 5. Volume Confirmation Scoring
        vol_result = calculate_volume_confirmation_score(latest_row, pattern_type=direction)

        # 6. Synthesize Final Explanation
        explanation = (
            f"Pattern '{detected_label}' detected with {confidence_pct}% visual confidence. "
            f"Volume Confirmation Score is {vol_result['score']}% ({vol_result['category']}) "
            f"with Relative Volume at {vol_result['rvol']}x average."
        )

        return {
            "date": str(df_window.index[-1]),
            "pattern_detected": detected_label,
            "visual_confidence": f"{confidence_pct}%",
            "direction": direction,
            "volume_confirmation_score": f"{vol_result['score']}%",
            "volume_category": vol_result['category'],
            "rvol": vol_result['rvol'],
            "chart_image": temp_img_path,
            "summary_explanation": explanation
        }
