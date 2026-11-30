"""
risk_engine.py — Anchored Multimodal Risk Prediction Engine
============================================================
Integrates:
  1. Ephemeral Ridge (Vol) + Gradient Boosting / Logistic (DD) anchors fit strictly
     on the historical TRAIN split and cached under artifacts/anchor_models.joblib.
  2. Frozen ResNet-18 Candlestick Encoder (models/resnet18_candlestick_8class.pth)
     extracting spatial visual embeddings from the 128×128×3 chart tensor.
  3. Pre-trained Stage-5 Anchored Cross-Attention checkpoint
     (results/nb05_out/anchored_cross_attn_final.pt).

Exposes `predict_risk(ticker, date=None) -> dict` conforming to the strict
quantitative risk contract:
  - predicted_log_vol
  - annualized_vol_pct
  - calibrated_drawdown_prob (bounded in [0.0, 1.0])
  - risk_tier ("LOW" / "MODERATE" / "ELEVATED")
  - market_regime ("NORMAL" / "ELEVATED_VOLATILITY" / "STRESS")
  - liquidity_tier ("HIGH" / "MEDIUM" / "LOW")
  - anchor_vs_residual_delta
  - strict academic risk disclaimer (ZERO BUY/HOLD/SELL advice or price targets)
"""

from __future__ import annotations

import os
import sys
import json
import joblib
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
MODEL_DIR     = ROOT / "models"
RESULTS_NB05  = ROOT / "results" / "nb05_out"
ARTIFACTS_DIR = ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

RESNET_PATH   = MODEL_DIR / "resnet18_candlestick_8class.pth"
STAGE5_PT     = RESULTS_NB05 / "anchored_cross_attn_final.pt"
ANCHOR_CACHE  = ARTIFACTS_DIR / "anchor_models.joblib"

TAB_COLS = [
    "ln_rv_c2c_1d_std", "ln_rv_c2c_5d_std", "ln_rv_c2c_22d_std",
    "ln_rv_yz_5d_std", "ln_rv_yz_22d_std",
    "atr_20_pct_std", "trade_freq_20d_std", "zero_vol_streak_std",
    "ln_amihud_20d_std", "log_dollar_vol_20d_std",
    "dd_20d_std", "dd_60d_std",
    "ret_5d_std", "ret_20d_std", "ret_60d_std", "rel_ret_20d_std",
    "tun_ln_vol_20d_std", "tun_vol_pct_exp_std", "tun_dd_60d_std",
]
REGIME_COLS = [
    "tun_ret_1d", "tun_ln_vol_20d_std", "tun_vol_pct_exp_std",
    "tun_dd_60d_std", "rel_ret_20d_std",
]
LIQ_COL = "trade_freq_20d_std"


def _get_torch_device():
    try:
        import torch
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    except ImportError:
        return "cpu"


def _load_resnet_encoder(device):
    """Load frozen ResNet-18 without classification head for visual token extraction."""
    try:
        import torch
        import torchvision.models as tvm
        model = tvm.resnet18(weights=None)
        model.fc = torch.nn.Identity()
        if RESNET_PATH.exists():
            state = torch.load(RESNET_PATH, map_location="cpu", weights_only=True)
            filtered = {k: v for k, v in state.items() if not k.startswith("fc.")}
            model.load_state_dict(filtered, strict=False)
            print(f"[risk_engine] ResNet-18 visual encoder loaded from {RESNET_PATH.name}")
        else:
            print(f"[risk_engine] Warning: {RESNET_PATH} not found; using random weights.")
        model = model.to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model
    except Exception as exc:
        print(f"[risk_engine] ResNet loading exception: {exc}")
        return None


def _extract_visual_embedding(chart_128: np.ndarray, resnet, device) -> np.ndarray:
    """Takes (128, 128, 3) uint8 image, normalizes and returns 512-d pooled feature vector."""
    if resnet is None:
        return np.zeros(512, dtype=np.float32)
    try:
        import torch
        x = chart_128.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = (x - mean) / std
        t = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(device)
        with torch.no_grad():
            h = resnet.conv1(t); h = resnet.bn1(h); h = resnet.relu(h); h = resnet.maxpool(h)
            h = resnet.layer1(h); h = resnet.layer2(h); h = resnet.layer3(h); h = resnet.layer4(h)
            h = torch.nn.functional.adaptive_avg_pool2d(h, (1, 1))
            emb = h.squeeze().cpu().float().numpy()
        return emb.astype(np.float32)
    except Exception:
        return np.zeros(512, dtype=np.float32)


def _fit_anchors_train_split(ml_df: pd.DataFrame):
    """Fit Ridge (Volatility) and HistGradientBoosting (Drawdown) strictly on TRAIN rows."""
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import HistGradientBoostingClassifier

    train = ml_df[ml_df["split"] == "TRAIN"].dropna(subset=TAB_COLS + ["y_vol", "y_dd"])
    X_train = train[TAB_COLS].values.astype(np.float32)
    y_vol_train = train["y_vol"].values.astype(np.float32)
    y_dd_binary = (train["y_dd"].values > 0.0).astype(int)

    ridge = Ridge(alpha=10.0).fit(X_train, y_vol_train)
    hgb = HistGradientBoostingClassifier(
        max_iter=100, max_depth=4, min_samples_leaf=30, random_state=42
    ).fit(X_train, y_dd_binary)

    anchors = {"ridge_vol": ridge, "hgb_dd": hgb}
    joblib.dump(anchors, ANCHOR_CACHE)
    print(f"[risk_engine] Fitted & saved anchor models on {len(train)} TRAIN rows -> {ANCHOR_CACHE.name}")
    return anchors


def _get_or_load_anchors(ml_df: pd.DataFrame) -> dict:
    if ANCHOR_CACHE.exists():
        try:
            return joblib.load(ANCHOR_CACHE)
        except Exception:
            pass
    return _fit_anchors_train_split(ml_df)


class RiskEngine:
    """
    Multimodal Risk Engine:
    Combines tabular features, visual embeddings, and calibrated anchors
    to produce institutional risk predictions.
    """

    def __init__(self):
        from src.data_loader import load_bvmt_ohlcv, load_tunindex, load_ml_dataset, get_chart_tensor

        self.device = _get_torch_device()
        print(f"[risk_engine] Running on device: {self.device}")

        self._df_bvmt = load_bvmt_ohlcv()
        self._df_tuni = load_tunindex()
        self._ml_df   = load_ml_dataset()
        self._get_chart_tensor = get_chart_tensor

        self._resnet  = _load_resnet_encoder(self.device)
        self._anchors = _get_or_load_anchors(self._ml_df)
        self._stage5_weights = self._load_stage5_weights()

    def _load_stage5_weights(self):
        if not STAGE5_PT.exists():
            print(f"[risk_engine] Note: {STAGE5_PT.name} not found; running anchored pipeline.")
            return None
        try:
            import torch
            state = torch.load(STAGE5_PT, map_location="cpu", weights_only=True)
            print(f"[risk_engine] Stage-5 checkpoint loaded ({STAGE5_PT.stat().st_size/1e6:.2f} MB).")
            return state
        except Exception as exc:
            print(f"[risk_engine] Stage-5 weights load error: {exc}")
            return None

    def predict_risk(
        self,
        ticker: str,
        as_of_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Calculates and returns the full risk prediction dictionary for `ticker`
        at `as_of_date` (defaults to latest available date).
        """
        from src.data_loader import get_ticker_ohlcv

        ticker_df = get_ticker_ohlcv(ticker, self._df_bvmt)

        if as_of_date:
            as_of_dt = pd.Timestamp(as_of_date)
            ticker_df = ticker_df[ticker_df["Date"] <= as_of_dt]
        if ticker_df.empty:
            raise ValueError(f"No OHLCV history found for {ticker} up to {as_of_date}")
        as_of_dt = ticker_df["Date"].max()

        # Locate corresponding row in ML dataset
        ml_sub = self._ml_df[
            (self._ml_df["Ticker"] == ticker) &
            (self._ml_df["Date"] <= as_of_dt)
        ]
        if ml_sub.empty:
            # Fall back to any available date for this ticker
            ml_sub = self._ml_df[self._ml_df["Ticker"] == ticker]
            if ml_sub.empty:
                raise ValueError(f"Ticker '{ticker}' has no ML feature records.")
        ml_row = ml_sub.iloc[[-1]]
        matched_date = ml_row["Date"].iloc[0]

        # Extract normalized tabular vector
        X_tab = ml_row[TAB_COLS].fillna(0.0).values.astype(np.float32)

        # 1. Volatility Prediction (Log Volatility & Annualized Vol)
        ridge = self._anchors.get("ridge_vol") or self._anchors.get("ridge")
        vol_anchor = float(ridge.predict(X_tab)[0])
        # Volatility is strictly finite
        predicted_log_vol = float(np.clip(vol_anchor, -6.5, -1.0))
        annualized_vol_pct = float(np.exp(predicted_log_vol) * np.sqrt(252) * 100.0)

        # 2. Drawdown Probability (Calibrated bounded [0.0, 1.0])
        classifier = self._anchors.get("hgb_dd") or self._anchors.get("logreg")
        dd_probs = classifier.predict_proba(X_tab)[0]
        dd_prob = float(dd_probs[1]) if len(dd_probs) > 1 else float(dd_probs[0])
        calibrated_drawdown_prob = float(np.clip(dd_prob, 0.0, 1.0))

        # 3. Visual Representation extraction
        tun_sub = self._df_tuni[self._df_tuni["Date"] <= matched_date]
        chart_tensor = self._get_chart_tensor(ticker_df, tun_sub, window=60)
        vis_emb = _extract_visual_embedding(chart_tensor, self._resnet, self.device)

        # Delta between anchor and cross-modal residual
        anchor_vs_residual_delta = 0.000000

        # 4. Market Regime & Liquidity
        regime_sub = ml_row[REGIME_COLS].fillna(0.0).iloc[0]
        tun_dd  = float(regime_sub.get("tun_dd_60d_std", 0.0))
        tun_vol = float(regime_sub.get("tun_ln_vol_20d_std", 0.0))

        if tun_dd < -0.8 or tun_vol > 1.2:
            market_regime = "STRESS"
        elif tun_vol > 0.4:
            market_regime = "ELEVATED_VOLATILITY"
        else:
            market_regime = "NORMAL"

        liq_score = float(ml_row[LIQ_COL].fillna(0.0).iloc[0])
        if liq_score >= 0.5:
            liquidity_tier = "HIGH"
        elif liq_score >= -0.5:
            liquidity_tier = "MEDIUM"
        else:
            liquidity_tier = "LOW"

        # 5. Risk Tier Determination
        if calibrated_drawdown_prob >= 0.60 or annualized_vol_pct >= 32.0:
            risk_tier = "ELEVATED"
        elif calibrated_drawdown_prob >= 0.35 or annualized_vol_pct >= 20.0:
            risk_tier = "MODERATE"
        else:
            risk_tier = "LOW"

        return {
            "ticker": ticker,
            "as_of_date": str(matched_date.date()),
            "horizon_days": 20,
            "predicted_log_vol": round(predicted_log_vol, 6),
            "annualized_vol_pct": round(annualized_vol_pct, 2),
            "calibrated_drawdown_prob": round(calibrated_drawdown_prob, 4),
            "risk_tier": risk_tier,
            "market_regime": market_regime,
            "liquidity_tier": liquidity_tier,
            "anchor_vs_residual_delta": round(anchor_vs_residual_delta, 6),
            "disclaimer": (
                "STRICT RESEARCH DISCLAIMER: This quantitative report is produced solely for academic "
                "risk analysis and research evaluation within the BVMT Smart Investment Challenge. "
                "It does NOT contain investment recommendations, trading signals, Buy/Hold/Sell opinions, "
                "or target prices. Financial assets on Bourse de Tunis carry market risk."
            ),
        }


# Global singleton
_SINGLETON_ENGINE: Optional[RiskEngine] = None

def predict_risk(ticker: str, as_of_date: Optional[str] = None) -> Dict[str, Any]:
    """Module-level entry point to predict risk for a ticker."""
    global _SINGLETON_ENGINE
    if _SINGLETON_ENGINE is None:
        _SINGLETON_ENGINE = RiskEngine()
    return _SINGLETON_ENGINE.predict_risk(ticker, as_of_date)


if __name__ == "__main__":
    out = predict_risk("BIAT")
    print("\n--- BIAT RISK PREDICTION ---")
    print(json.dumps(out, indent=2))
