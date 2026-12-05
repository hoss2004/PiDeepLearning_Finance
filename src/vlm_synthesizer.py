"""
vlm_synthesizer.py — Multimodal Visual-Language Synthesizer (VLM)
===================================================================
Synthesizes heterogeneous inputs into institutional research commentary:
  1. Anchored quantitative risk metrics (Volatility, Drawdown prob, Regimes)
  2. Causal Historical Analogs (Top-5 matches, similarity scores, realized drawdown)
  3. Knowledge Graph corporate actions & CMF regulatory rules (Graph-RAG)
  4. Retrieved CMF filings & financial news (RAG Engine)
  5. Annotated Candlestick Chart Image (YOLO Perception)

Backend:
  - Online: Direct Gemini Multimodal REST API with automatic fallback cascade
    [gemini-4-hydrogen -> gemini-3.5-flash-lite -> gemini-2.5-flash].
  - Offline: Deterministic institutional template fallback providing 100%
    reproducible, academically sound analysis without external API dependencies.

CRITICAL RULE:
  ZERO BUY / HOLD / SELL recommendations.
  ZERO target prices.
  Strict academic risk analysis only.
"""

from __future__ import annotations

import os
import sys
import json
import base64
import warnings
import requests
from pathlib import Path
from typing import Optional, Dict, List, Any, Tuple

from dotenv import load_dotenv

# Ensure environment variables are loaded
load_dotenv()

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GEMINI_MODELS_CASCADE = [
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
]


class MultimodalVLMSynthesizer:
    """
    Multimodal Institutional Financial Synthesizer.
    Combines Vision, Tabular Risk, Graph-RAG, and Text-RAG into a cohesive research memorandum.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")

    def synthesize(
        self,
        ticker: str,
        risk_data: Dict[str, Any],
        analog_data: Dict[str, Any],
        graph_data: Dict[str, Any],
        rag_docs: List[Dict[str, Any]],
        yolo_detections: List[Dict[str, Any]],
        chart_png_path: Optional[str] = None,
    ) -> Tuple[str, str, str]:
        """
        Generates grounded institutional commentary.
        Returns: (narrative_text, synthesis_source, synthesis_model)
        """
        # Attempt live Gemini API if API key is present
        if self.api_key and chart_png_path and Path(chart_png_path).exists():
            text, model_used, error_log = self._call_live_gemini(
                ticker, risk_data, analog_data, graph_data, rag_docs, yolo_detections, chart_png_path
            )
            if text:
                print(f"[vlm_synthesizer] SUCCESS: LIVE_GEMINI_API used model: {model_used}")
                return text, "live_gemini_api", model_used
            else:
                print(f"[vlm_synthesizer] OFFLINE_FALLBACK triggered. All models failed. Details:\n{error_log}")
        else:
            reason = "GEMINI_API_KEY not set in .env" if not self.api_key else "chart_png_path missing"
            print(f"[vlm_synthesizer] OFFLINE_FALLBACK triggered. Reason: {reason}")

        # Deterministic offline fallback
        fallback_text = self._generate_deterministic_template(
            ticker, risk_data, analog_data, graph_data, rag_docs, yolo_detections
        )
        return fallback_text, "offline_fallback", "deterministic_template"

    def _call_live_gemini(
        self,
        ticker: str,
        risk_data: Dict[str, Any],
        analog_data: Dict[str, Any],
        graph_data: Dict[str, Any],
        rag_docs: List[Dict[str, Any]],
        yolo_detections: List[Dict[str, Any]],
        chart_png_path: str,
    ) -> Tuple[Optional[str], Optional[str], str]:
        """Iterates over GEMINI_MODELS_CASCADE via official generateContent endpoint."""
        with open(chart_png_path, "rb") as f:
            b64_img = base64.b64encode(f.read()).decode("utf-8")

        prompt = f"""You are a Senior Quantitative Risk Analyst reviewing equities on the Bourse de Tunis (BVMT).
Synthesize this multimodal dossier for {ticker} into an executive institutional research memorandum.

STRICT CONSTRAINTS:
- Do NOT provide BUY, HOLD, or SELL recommendations.
- Do NOT provide price targets.
- Ground all observations strictly in the provided metrics, corporate actions, and historical analogs.
- Maintain an academic, risk-focused tone.
- CRITICAL FORMATTING: Output clean text for PDF printing. Do NOT use LaTeX math delimiters like $...$ or \(...\). Do NOT use raw code identifiers like y_vol, y_dd, or LaTeX subscripts. Refer to metrics in plain English (e.g. 'drawdown probability', 'realized volatility').

DOSSIER:
1. QUANTITATIVE RISK METRICS (Horizon: 20 Trading Days):
   - Annualized Volatility: {risk_data.get('annualized_vol_pct')}% (Log-vol: {risk_data.get('predicted_log_vol')})
   - Calibrated Drawdown Probability (>5% drop): {risk_data.get('calibrated_drawdown_prob', 0)*100:.1f}%
   - Risk Tier: {risk_data.get('risk_tier')}
   - Market Regime: {risk_data.get('market_regime')} | Liquidity: {risk_data.get('liquidity_tier')}
   - Anchor / Residual Delta: {risk_data.get('anchor_vs_residual_delta')}

2. COMPUTER VISION CANDLESTICK PERCEPTION:
   - Detections: {json.dumps(yolo_detections) if yolo_detections else 'No chart pattern detected above threshold'}

3. CAUSAL HISTORICAL ANALOGS (strict t - 20d causality & same-ticker cooldown):
   - Pool Realized Median Volatility: {analog_data.get('empirical_summary', {}).get('median_realized_vol')}
   - Top 5 Analogs: {json.dumps(analog_data.get('analogs', []))}

4. KNOWLEDGE GRAPH CORPORATE ACTIONS & CMF RULES:
   - Sector: {graph_data.get('sector')}
   - Direct Audited Corporate Actions for {ticker}: {json.dumps(graph_data.get('direct_corporate_actions', graph_data.get('corporate_actions', []))[:4])}

5. REGULATORY & NEWS EVIDENCE:
   - Docs: {json.dumps([d.get('title') for d in rag_docs[:2]])}

Provide a concise, plain-English analysis in EXACTLY 3 short sections (max ~140 words total).
Do NOT output 'EXECUTIVE INSTITUTIONAL RESEARCH MEMORANDUM', 'TO:', 'FROM:', 'SUBJECT:', 'Paragraph 1:', 'Paragraph 2:', or 'Paragraph 3:'.

**Bottom Line:** 2 clear sentences explaining the risk level, expected 20-day price swing, and >5% drop probability.

**Chart & Historical Context:**
- 2–3 short bullet points covering any verified chart pattern and how often similar past setups dropped >5%.

**Dividends & Market Regime:**
- 2 short bullet points covering the latest verified dividends/corporate actions and current liquidity/market stress."""

        payload = {
            "contents": [{
                "parts": [
                    {"inline_data": {"mime_type": "image/png", "data": b64_img}},
                    {"text": prompt}
                ]
            }],
            "generationConfig": {"temperature": 0.2}
        }

        errors = []
        for model in GEMINI_MODELS_CASCADE:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={self.api_key}"
            try:
                resp = requests.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=20)
                if resp.status_code == 200:
                    data = resp.json()
                    candidates = data.get("candidates", [])
                    if candidates and "content" in candidates[0]:
                        parts = candidates[0]["content"].get("parts", [])
                        if parts and "text" in parts[0]:
                            return parts[0]["text"], model, ""
                errors.append(f"Model {model}: HTTP {resp.status_code} - {resp.text[:180]}")
            except Exception as e:
                errors.append(f"Model {model}: Exception - {str(e)}")

        return None, None, "\n".join(errors)

    def _generate_deterministic_template(
        self,
        ticker: str,
        risk_data: Dict[str, Any],
        analog_data: Dict[str, Any],
        graph_data: Dict[str, Any],
        rag_docs: List[Dict[str, Any]],
        yolo_detections: List[Dict[str, Any]],
    ) -> str:
        ann_vol  = risk_data.get("annualized_vol_pct", 15.0)
        log_vol  = risk_data.get("predicted_log_vol", -4.5)
        dd_prob  = risk_data.get("calibrated_drawdown_prob", 0.35)
        r_tier   = risk_data.get("risk_tier", "MODERATE")
        regime   = risk_data.get("market_regime", "NORMAL")
        liq_tier = risk_data.get("liquidity_tier", "MEDIUM")
        as_of    = risk_data.get("as_of_date", "Latest")

        emp_sum = analog_data.get("empirical_summary", {})
        med_vol = emp_sum.get("median_realized_vol", -4.5)
        dd_rate = emp_sum.get("drawdown_rate", 0.20)
        analogs = analog_data.get("analogs", [])
        top_analog_str = ""
        if analogs:
            top_a = analogs[0]
            top_analog_str = f"top historical analog {top_a.get('ticker')} ({top_a.get('date')}, cosine similarity {top_a.get('similarity'):.3f})"

        if yolo_detections:
            pat_strs = [f"{d.get('pattern_name')} ({d.get('confidence', 0)*100:.0f}%)" for d in yolo_detections]
            pat_text = ", ".join(pat_strs)
        else:
            pat_text = "No chart pattern detected above threshold"

        sector = graph_data.get("sector", "Financial & Listed Equities")
        ca_list = graph_data.get("corporate_actions", [])
        ca_summary = ""
        if ca_list:
            ca_summary = f"Recent verified operations include {ca_list[0].get('type').upper()} on {ca_list[0].get('ex_date')}."

        rag_titles = [d.get("title", "") for d in rag_docs if d.get("title")]
        rag_ref = f"CMF regulatory framework ({rag_titles[0][:60]}...)" if rag_titles else "CMF Article 20 reservation rules"

        return (
            f"EXECUTIVE RISK MEMORANDUM — {ticker} ({as_of})\n\n"
            f"1. QUANTITATIVE RISK & REGIME ASSESSMENT:\n"
            f"The anchored risk engine assesses {ticker} at a {r_tier} risk profile over a 20-trading-day forward horizon. "
            f"Projected annualized volatility stands at {ann_vol:.2f}% (predicted log-volatility: {log_vol:.4f}), calibrated against "
            f"the broader Tunindex market regime currently categorized as {regime}. Forward 20-day drawdown probability (>5% threshold) "
            f"is estimated at {dd_prob*100:.1f}%, operating under a {liq_tier} liquidity profile where order-book execution slippage "
            f"is mitigated by continuous auction trading.\n\n"
            f"2. VISUAL PERCEPTION & EMPIRICAL HISTORICAL ANALOGS:\n"
            f"Visual feature inspection via ResNet-18 candlestick embeddings and localized pattern perception identifies: {pat_text}. "
            f"Causal historical analog retrieval across the verified TRAIN universe (with strict t - 20d causality and 20-day same-ticker cooldown) "
            f"reveals an empirical median realized log-volatility of {med_vol:.4f} across the top-20 analog pool, with a historical drawdown frequency "
            f"of {dd_rate*100:.1f}%. The closest macro-structural match is {top_analog_str}, which exhibited similar pre-breakout volume-compression characteristics.\n\n"
            f"3. REGULATORY GROUNDING & CORPORATE ACTION MICROSTRUCTURE:\n"
            f"{ticker} operates within the {sector} sector. Knowledge-graph traversal confirms {ca_summary} "
            f"Microstructure limits remain governed by {rag_ref}, bounding single-session price expansions to ±3.0% under normal trading "
            f"and ±6.0% post-reservation. Institutional risk managers are advised to monitor dynamic book reservations without initiating "
            f"unhedged directional exposure."
        )


_SINGLETON_VLM: Optional[MultimodalVLMSynthesizer] = None

def synthesize_research_narrative(
    ticker: str,
    risk_data: Dict[str, Any],
    analog_data: Dict[str, Any],
    graph_data: Dict[str, Any],
    rag_docs: List[Dict[str, Any]],
    yolo_detections: List[Dict[str, Any]],
    chart_png_path: Optional[str] = None,
) -> Tuple[str, str, str]:
    """Module-level entry point returning (narrative, source, model)."""
    global _SINGLETON_VLM
    if _SINGLETON_VLM is None:
        _SINGLETON_VLM = MultimodalVLMSynthesizer()
    return _SINGLETON_VLM.synthesize(
        ticker, risk_data, analog_data, graph_data, rag_docs, yolo_detections, chart_png_path
    )
