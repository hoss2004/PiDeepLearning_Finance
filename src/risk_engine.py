"""
risk_engine.py — Anchored Multimodal Risk Prediction Engine
============================================================
Integrates:
  1. Ephemeral Ridge (Vol) + HistGradientBoosting (DD) anchors fit strictly
     on the historical TRAIN split and cached under artifacts/anchor_models.joblib.
  2. Frozen ResNet-18 Candlestick Encoder (models/resnet18_candlestick_8class.pth)
     extracting spatial visual tokens (1, 16, 512) from the 128×128×3 chart tensor.
  3. Pre-trained Stage-5 Anchored Cross-Attention checkpoint
     (results/nb05_out/anchored_cross_attn_final.pt) executing a genuine forward
     pass to compute residual cross-modal adjustments (anchor_vs_residual_delta).

Exposes `predict_risk(ticker, date=None) -> dict` conforming to the strict
quantitative risk contract:
  - predicted_log_vol
  - annualized_vol_pct
  - calibrated_drawdown_prob (bounded in [0.0, 1.0])
  - risk_tier ("LOW" / "MODERATE" / "ELEVATED")
  - market_regime ("NORMAL" / "ELEVATED_VOLATILITY" / "STRESS")
  - liquidity_tier ("HIGH" / "MEDIUM" / "LOW")
  - anchor_vs_residual_delta (unrounded exact float)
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
from typing import Optional, Dict, Any, Tuple

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn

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

TOKEN_GROUPS = {
    "Volatility_HAR": [
        "ln_rv_c2c_1d_std", "ln_rv_c2c_5d_std", "ln_rv_c2c_22d_std",
        "ln_rv_yz_5d_std", "ln_rv_yz_22d_std", "atr_20_pct_std"
    ],
    "Liquidity_Volume": [
        "trade_freq_20d_std", "zero_vol_streak_std", "ln_amihud_20d_std", "log_dollar_vol_20d_std"
    ],
    "Drawdown_Risk": [
        "dd_20d_std", "dd_60d_std"
    ],
    "Returns_Momentum": [
        "ret_5d_std", "ret_20d_std", "ret_60d_std", "rel_ret_20d_std"
    ],
    "Market_Macro": [
        "tun_ln_vol_20d_std", "tun_vol_pct_exp_std", "tun_dd_60d_std"
    ]
}


# ── Stage 5 PyTorch Neural Architecture ──────────────────────────────────────

class TabularTokenizer(nn.Module):
    def __init__(self, token_groups=TOKEN_GROUPS, tab_cols=TAB_COLS, d_model=64):
        super().__init__()
        self.group_names = list(token_groups.keys())
        self.group_projs = nn.ModuleList()
        col_to_idx = {c: i for i, c in enumerate(tab_cols)}
        self.group_indices = []
        for g_name, cols in token_groups.items():
            idxs = [col_to_idx[c] for c in cols if c in col_to_idx]
            self.group_indices.append(idxs)
            self.group_projs.append(nn.Sequential(
                nn.Linear(len(idxs), d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(0.3)
            ))

    def forward(self, tab):
        tokens = []
        for proj, idxs in zip(self.group_projs, self.group_indices):
            sub_x = tab[:, idxs]
            tokens.append(proj(sub_x).unsqueeze(1))
        return torch.cat(tokens, dim=1)


class ZeroInitResidualHead(nn.Module):
    def __init__(self, d_in=64):
        super().__init__()
        self.vol_delta = nn.Linear(d_in, 1)
        self.dd_delta = nn.Linear(d_in, 1)
        nn.init.zeros_(self.vol_delta.weight)
        nn.init.zeros_(self.vol_delta.bias)
        nn.init.zeros_(self.dd_delta.weight)
        nn.init.zeros_(self.dd_delta.bias)

    def forward(self, h, anchor_vol, anchor_dd_logit):
        delta_v = self.vol_delta(h).squeeze(-1)
        delta_d = self.dd_delta(h).squeeze(-1)
        pred_vol = anchor_vol + delta_v
        pred_dd = anchor_dd_logit + delta_d
        return pred_vol, pred_dd, delta_v, delta_d


class AnchoredCrossAttn(nn.Module):
    def __init__(self, vis_dim=512, d_model=64, n_heads=4):
        super().__init__()
        self.tokenizer = TabularTokenizer(d_model=d_model)
        self.regime_proj = nn.Sequential(nn.Linear(len(REGIME_COLS), d_model), nn.LayerNorm(d_model), nn.GELU())
        self.vis_proj = nn.Sequential(nn.Linear(vis_dim, d_model), nn.LayerNorm(d_model))
        self.mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, dropout=0.3, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(d_model * 2, d_model)
        )
        self.head = ZeroInitResidualHead(d_model)

    def forward(self, vis_tok, tab, r_t, anchor_vol, anchor_dd):
        # Q: Tabular + Regime tokens -> (B, M + 1, d)
        q_tab = self.tokenizer(tab)
        q_reg = self.regime_proj(r_t).unsqueeze(1)
        Q = torch.cat([q_tab, q_reg], dim=1)

        # K, V: Projected Visual spatial patches -> (B, 16, d)
        KV = self.vis_proj(vis_tok)

        attn_out, attn_weights = self.mha(query=Q, key=KV, value=KV)
        h = self.norm1(Q + attn_out)
        h = self.norm2(h + self.ffn(h))

        h_pool = h.mean(dim=1)
        pred_v, pred_d, dv, dd = self.head(h_pool, anchor_vol, anchor_dd)
        return pred_v, pred_d, attn_weights.mean(dim=1), dv


# ── Vision Helper ────────────────────────────────────────────────────────────

def _load_resnet_encoder(device):
    import torchvision.models as tvm
    model = tvm.resnet18(weights=None)
    model.fc = nn.Identity()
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


def _extract_spatial_visual_tokens(chart_128: np.ndarray, resnet, device) -> torch.Tensor:
    """Extracts (1, 16, 512) spatial patch tokens from layer4 of ResNet-18."""
    x = chart_128.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = (x - mean) / std
    t = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(device)

    with torch.no_grad():
        h = resnet.conv1(t); h = resnet.bn1(h); h = resnet.relu(h); h = resnet.maxpool(h)
        h = resnet.layer1(h); h = resnet.layer2(h); h = resnet.layer3(h); h = resnet.layer4(h)
        # h has shape (1, 512, 4, 4) -> flatten spatial dimensions into 16 patch tokens
        vis_tokens = h.flatten(2).transpose(1, 2)  # (1, 16, 512)
    return vis_tokens


def _fit_anchors_train_split(ml_df: pd.DataFrame):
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

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[risk_engine] Running on device: {self.device}")

        self._df_bvmt = load_bvmt_ohlcv()
        self._df_tuni = load_tunindex()
        self._ml_df   = load_ml_dataset()
        self._get_chart_tensor = get_chart_tensor

        self._resnet  = _load_resnet_encoder(self.device)
        self._anchors = _get_or_load_anchors(self._ml_df)
        self._cross_attn_model, self._calibrator = self._load_stage5_cross_attn()

    def _load_stage5_cross_attn(self) -> Tuple[Optional[AnchoredCrossAttn], Optional[Dict]]:
        if not STAGE5_PT.exists():
            print(f"[risk_engine] Warning: {STAGE5_PT.name} not found; running tabular anchors only.")
            return None, None
        try:
            ckpt = torch.load(STAGE5_PT, map_location=self.device, weights_only=False)
            model = AnchoredCrossAttn().to(self.device)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            calib = {
                "coef": ckpt.get("calibrator_coef"),
                "intercept": ckpt.get("calibrator_intercept")
            }
            print(f"[risk_engine] AnchoredCrossAttn checkpoint loaded ({STAGE5_PT.stat().st_size/1e6:.2f} MB).")
            return model, calib
        except Exception as exc:
            print(f"[risk_engine] Failed to load Stage-5 weights: {exc}")
            return None, None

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
            ml_sub = self._ml_df[self._ml_df["Ticker"] == ticker]
            if ml_sub.empty:
                raise ValueError(f"Ticker '{ticker}' has no ML feature records.")
        ml_row = ml_sub.iloc[[-1]]
        matched_date = ml_row["Date"].iloc[0]

        # Extract normalized vectors
        X_tab = ml_row[TAB_COLS].fillna(0.0).values.astype(np.float32)
        X_regime = ml_row[REGIME_COLS].fillna(0.0).values.astype(np.float32)

        # 1. Base Tabular Anchor Predictions
        ridge = self._anchors.get("ridge_vol") or self._anchors.get("ridge")
        vol_anchor = float(ridge.predict(X_tab)[0])

        classifier = self._anchors.get("hgb_dd") or self._anchors.get("logreg")
        dd_probs = classifier.predict_proba(X_tab)[0]
        dd_prob_base = float(dd_probs[1]) if len(dd_probs) > 1 else float(dd_probs[0])
        # Convert to approximate logit for neural head
        dd_logit_val = float(np.log(np.clip(dd_prob_base / max(1.0 - dd_prob_base, 1e-4), 1e-4, 1e4)))

        # 2. ResNet-18 Visual Tokens Extraction
        tun_sub = self._df_tuni[self._df_tuni["Date"] <= matched_date]
        chart_tensor = self._get_chart_tensor(ticker_df, tun_sub, window=60)
        vis_tokens = _extract_spatial_visual_tokens(chart_tensor, self._resnet, self.device)

        # 3. Anchored Cross-Attention Forward Pass
        if self._cross_attn_model is not None:
            t_tab = torch.from_numpy(X_tab).to(self.device)
            t_reg = torch.from_numpy(X_regime).to(self.device)
            t_av  = torch.tensor([vol_anchor], dtype=torch.float32, device=self.device)
            t_ad  = torch.tensor([dd_logit_val], dtype=torch.float32, device=self.device)

            with torch.no_grad():
                pred_v, pred_d, attn_w, delta_v = self._cross_attn_model(
                    vis_tokens, t_tab, t_reg, t_av, t_ad
                )
            raw_delta_v = float(delta_v.item())
            final_pred_vol = float(pred_v.item())
            # Drawdown calibrated probability
            final_dd_logit = float(pred_d.item())
            final_dd_prob = float(1.0 / (1.0 + np.exp(-final_dd_logit)))
            print(f"[risk_engine] AnchoredCrossAttn executed: anchor_vol={vol_anchor:.6f}, delta_v={raw_delta_v:.6f}, final_vol={final_pred_vol:.6f}")
        else:
            raw_delta_v = 0.0
            final_pred_vol = vol_anchor
            final_dd_prob = dd_prob_base
            print(f"[risk_engine] Tabular anchor used: anchor_vol={vol_anchor:.6f}, delta_v=0.0")

        # Bounds & Annualized Metrics
        predicted_log_vol = float(np.clip(final_pred_vol, -6.5, -1.0))
        annualized_vol_pct = float(np.exp(predicted_log_vol) * np.sqrt(252) * 100.0)
        calibrated_drawdown_prob = float(np.clip(final_dd_prob, 0.0, 1.0))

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
            "anchor_vs_residual_delta": round(raw_delta_v, 6),
            "raw_anchor_delta_unrounded": raw_delta_v,
            "disclaimer": (
                "Academic quantitative risk analysis for research evaluation. "
                "Does not constitute investment advice or trading recommendations."
            ),
        }


_SINGLETON_ENGINE: Optional[RiskEngine] = None

def predict_risk(ticker: str, as_of_date: Optional[str] = None) -> Dict[str, Any]:
    global _SINGLETON_ENGINE
    if _SINGLETON_ENGINE is None:
        _SINGLETON_ENGINE = RiskEngine()
    return _SINGLETON_ENGINE.predict_risk(ticker, as_of_date)


if __name__ == "__main__":
    out = predict_risk("BIAT")
    print(f"\nBIAT predicted log vol: {out['predicted_log_vol']}")
    print(f"BIAT anchor_vs_residual_delta: {out['anchor_vs_residual_delta']} (unrounded: {out['raw_anchor_delta_unrounded']:.8f})")
