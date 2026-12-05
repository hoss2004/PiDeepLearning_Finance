"""
Generative Multimodal LLM / VLM Synthesis Engine:
Synthesizes heterogeneous multimodal inputs:
  1. Visual Perception (YOLO / ResNet Bounding Boxes & Candlestick Wicks)
  2. Tabular Microstructure (RVOL, Z-Score, OBV, ATR)
  3. Machine Learning Meta-Classifier Probability (GMU / Gradient Boosting)
  4. Grounded Financial RAG Context (Scraped IlBoursa News & CMF Regulations)
Generates publication-quality institutional commentary for the 2-Page Research Memorandum.
"""

import os
import json
from typing import Dict, List, Optional

class MultimodalLLMSynthesizer:
    """
    Multimodal Financial Synthesizer.
    Supports live LLM/VLM generation when online, with an institutional
    deterministic financial logic fallback for guaranteed offline academic defenses.
    """
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")

    def build_multimodal_prompt(
        self,
        ticker: str,
        stock_name: str,
        last_price: float,
        pattern_name: str,
        pattern_conf: float,
        rvol: float,
        vol_zscore: float,
        obv_trend: str,
        fusion_score: float,
        gmu_vision_weight: float,
        rag_evidence: List[Dict]
    ) -> str:
        evidence_text = "\n".join([f"- {item.get('title', '')}: {item.get('content', '')[:180]}..." for item in rag_evidence])
        
        prompt = f"""
You are a Senior Equity Research Analyst specializing in the Bourse de Tunis (BVMT).
Synthesize the following multimodal intelligence into an institutional research memorandum.

ASSET: {ticker} ({stock_name}) | Current Price: {last_price:.2f} TND

1. COMPUTER VISION PERCEPTION (Layer 1):
   - Detected Pattern: {pattern_name}
   - Visual Detection Confidence: {pattern_conf*100:.1f}%

2. MARKET MICROSTRUCTURE & VOLUME (Layer 2):
   - Relative Volume (20-Day RVOL): {rvol:.2f}x
   - Volume Z-Score: {vol_zscore:+.2f} sigma
   - On-Balance Volume (OBV): {obv_trend}

3. CROSS-MODAL FUSION & META-CLASSIFIER (Layer 3):
   - GMU Fused Breakout Probability: {fusion_score*100:.1f}%
   - Gated Unit Weighting: Vision={gmu_vision_weight*100:.1f}%, Volume={(1-gmu_vision_weight)*100:.1f}%

4. RETRIEVED CMF REGULATIONS & LIVE SCRAPED NEWS (RAG Layer):
{evidence_text}

OUTPUT STRUCTURE REQUIRED:
- Executive Summary (3-4 sentences synthesizing the multimodal setup)
- Technical Candlestick Analysis (geometric wicks + multi-timeframe horizon)
- Market Microstructure & Regulatory Warning (CMF price limits + liquidity friction)
- Execution Plan (Entry, Stop-Loss, Take-Profit rationale)
"""
        return prompt.strip()

    def generate_commentary(
        self,
        ticker: str,
        stock_name: str,
        last_price: float,
        pattern_name: str,
        pattern_conf: float,
        rvol: float,
        vol_zscore: float,
        obv_trend: str,
        fusion_score: float,
        gmu_vision_weight: float,
        rag_evidence: List[Dict]
    ) -> Dict[str, str]:
        """
        Generates structured sections for the 2-page PDF memorandum.
        Attempts live Multimodal LLM generation via Gemini API when online;
        falls back gracefully to grounded institutional synthesis engine if offline.
        """
        if not self.api_key:
            try:
                from dotenv import load_dotenv
                load_dotenv()
                self.api_key = os.environ.get("GEMINI_API_KEY")
            except Exception:
                pass

        # 1. Attempt Live LLM Generation via Gemini API
        if self.api_key:
            import requests
            prompt = self.build_multimodal_prompt(
                ticker=ticker,
                stock_name=stock_name,
                last_price=last_price,
                pattern_name=pattern_name,
                pattern_conf=pattern_conf,
                rvol=rvol,
                vol_zscore=vol_zscore,
                obv_trend=obv_trend,
                fusion_score=fusion_score,
                gmu_vision_weight=gmu_vision_weight,
                rag_evidence=rag_evidence
            )
            prompt += (
                "\n\nCRITICAL INSTRUCTION: Respond ONLY with a valid JSON object containing exactly three keys: "
                "'executive_summary', 'technical_analysis', and 'regulatory_warning'. "
                "Ensure regulatory_warning explicitly cites the retrieved CMF articles. Do NOT wrap in markdown code blocks."
            )
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.3,
                    "maxOutputTokens": 600
                }
            }

            candidate_models = ["gemini-flash-lite-latest", "gemini-3.1-flash-lite", "gemini-3.8-flash"]
            for model_name in candidate_models:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={self.api_key}"
                try:
                    resp = requests.post(url, json=payload, timeout=12)
                    if resp.status_code == 200:
                        data = resp.json()
                        raw_text = data['candidates'][0]['content']['parts'][0]['text'].strip()
                        if raw_text.startswith("```json"):
                            raw_text = raw_text[7:]
                        if raw_text.startswith("```"):
                            raw_text = raw_text[3:]
                        if raw_text.endswith("```"):
                            raw_text = raw_text[:-3]
                        raw_text = raw_text.strip()
                        parsed = json.loads(raw_text)
                        if all(k in parsed for k in ["executive_summary", "technical_analysis", "regulatory_warning"]):
                            print(f"  [+] Generative LLM Synthesis: Successfully generated live institutional commentary via {model_name}!")
                            return parsed
                except Exception:
                    continue
            print("  [-] Live LLM API endpoint busy/unreachable — Engaged grounded institutional synthesis engine.")

        # 2. Institutional Financial Synthesis Engine (Deterministic Grounded Fallback)
        is_high_volume = rvol >= 1.2
        is_bullish = fusion_score >= 0.70

        # 1. Executive Summary
        if is_bullish and is_high_volume:
            exec_summary = (
                f"Quantitative and visual indicators converge to establish a high-conviction bullish accumulation "
                f"in {ticker} at {last_price:.2f} TND. Spatial computer vision localized a confirmed {pattern_name} "
                f"(confidence: {pattern_conf*100:.1f}%), verified by anomalous institutional volume (RVOL: {rvol:.2f}x, "
                f"Z-Score: +{vol_zscore:.2f}σ). The Gated Multimodal Unit (GMU) assigns a {fusion_score*100:.1f}% "
                f"probability of structural upside over the next 5-10 trading sessions."
            )
        else:
            exec_summary = (
                f"{ticker} displays technical consolidation around {last_price:.2f} TND. While visual pattern detectors "
                f"flagged a {pattern_name}, microstructure volume flow indicates cautious institutional participation "
                f"(RVOL: {rvol:.2f}x). The GMU fusion engine recommends a disciplined wait-for-breakout stance."
            )

        # 2. Technical Analysis
        tech_analysis = (
            f"On the daily clearing timeframe, the {pattern_name} pattern reflects strong bid-side absorption at key support. "
            f"Unlike intraday noise where micro-wicks are prone to illiquidity distortions, a daily formation on the BVMT "
            f"represents end-of-session institutional block allocation. The lower shadow demonstrates rejection of lower price levels, "
            f"while the GMU dynamic gating parameter (z = {gmu_vision_weight*100:.1f}%) confirms balanced multimodal agreement."
        )

        # 3. Microstructure & Regulatory Warning
        rag_snippets = "<br/>".join([f"• <b>{h.get('title', '')}:</b> {h.get('content', '')[:160]}..." for h in rag_evidence[:2]])
        reg_warning = (
            f"<b>Frontier Execution Safeguards:</b> Trading on the BVMT necessitates adherence to local market microstructure:<br/>"
            f"{rag_snippets}<br/>"
            f"• <b>CMF Static Bounds:</b> Daily price moves are restricted to ±3.0% bands (±6.0% post-reservation). Target profit horizons "
            f"must factor in multiple clearing sessions rather than expecting single-day parabolic runs.<br/>"
            f"• <b>Odd-Lot Friction:</b> Due to concentrated institutional float, market orders induce severe slippage; limit orders "
            f"during the opening auction (09:00 - 09:30) are mandatory."
        )

        return {
            "executive_summary": exec_summary,
            "technical_analysis": tech_analysis,
            "regulatory_warning": reg_warning
        }

if __name__ == '__main__':
    synthesizer = MultimodalLLMSynthesizer()
    res = synthesizer.generate_commentary(
        ticker="BIAT",
        stock_name="Banque Internationale Arabe de Tunisie",
        last_price=88.00,
        pattern_name="Bullish Engulfing",
        pattern_conf=0.948,
        rvol=1.85,
        vol_zscore=2.41,
        obv_trend="Bullish Accumulation (+12,500 sh)",
        fusion_score=0.884,
        gmu_vision_weight=0.52,
        rag_evidence=[{"title": "CMF Article 20", "content": "Seuils de variation fixes a +/-3.0%."}]
    )
    print("[+] Executive Summary Generated:")
    print(res["executive_summary"])
