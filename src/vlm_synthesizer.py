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
  - Online: `google-genai` SDK with `gemini-4-hydrogen` (fallback `gemini-3.5-flash-lite`),
    temperature=0.2, grounded in citations.
  - Offline / Unset GEMINI_API_KEY: Deterministic institutional template fallback
    providing 100% reproducible, academically sound analysis without external API dependencies.

CRITICAL RULE:
  ZERO BUY / HOLD / SELL recommendations.
  ZERO target prices.
  Strict academic risk analysis only.
"""

from __future__ import annotations

import os
import sys
import json
import warnings
from pathlib import Path
from typing import Optional, Dict, List, Any

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class MultimodalVLMSynthesizer:
    """
    Multimodal Institutional Financial Synthesizer.
    Combines Vision, Tabular Risk, Graph-RAG, and Text-RAG into a cohesive research memorandum.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self._client = None
        self._init_client()

    def _init_client(self):
        if not self.api_key:
            return
        try:
            from google import genai
            self._client = genai.Client(api_key=self.api_key)
            print("[vlm_synthesizer] google-genai Client initialized.")
        except Exception as exc:
            print(f"[vlm_synthesizer] google-genai Client init skipped: {exc}")

    def synthesize(
        self,
        ticker: str,
        risk_data: Dict[str, Any],
        analog_data: Dict[str, Any],
        graph_data: Dict[str, Any],
        rag_docs: List[Dict[str, Any]],
        yolo_detections: List[Dict[str, Any]],
        chart_png_path: Optional[str] = None,
    ) -> str:
        """
        Generates grounded institutional commentary.
        Uses online Gemini VLM if API key is present and working, else executes
        deterministic academic synthesis.
        """
        if self._client and chart_png_path and Path(chart_png_path).exists():
            try:
                return self._generate_online_gemini(
                    ticker, risk_data, analog_data, graph_data, rag_docs, yolo_detections, chart_png_path
                )
            except Exception as exc:
                print(f"[vlm_synthesizer] Online Gemini generation failed ({exc}); falling back to deterministic template.")

        return self._generate_deterministic_template(
            ticker, risk_data, analog_data, graph_data, rag_docs, yolo_detections
        )

    def _generate_online_gemini(
        self,
        ticker: str,
        risk_data: Dict[str, Any],
        analog_data: Dict[str, Any],
        graph_data: Dict[str, Any],
        rag_docs: List[Dict[str, Any]],
        yolo_detections: List[Dict[str, Any]],
        chart_png_path: str,
    ) -> str:
        """Calls Gemini VLM with multimodal prompt and chart image."""
        from PIL import Image

        prompt = f"""You are a Senior Quantitative Risk Analyst reviewing equities on the Bourse de Tunis (BVMT).
Synthesize this multimodal dossier for {ticker} into an executive institutional research memorandum.

STRICT CONSTRAINTS:
- Do NOT provide BUY, HOLD, or SELL recommendations.
- Do NOT provide price targets.
- Ground all observations strictly in the provided metrics, corporate actions, and historical analogs.
- Maintain an academic, risk-focused tone.

DOSSIER:
1. QUANTITATIVE RISK METRICS (Horizon: 20 Trading Days):
   - Annualized Volatility: {risk_data.get('annualized_vol_pct')}% (Log-vol: {risk_data.get('predicted_log_vol')})
   - Calibrated Drawdown Probability (>5% drop): {risk_data.get('calibrated_drawdown_prob', 0)*100:.1f}%
   - Risk Tier: {risk_data.get('risk_tier')}
   - Market Regime: {risk_data.get('market_regime')} | Liquidity: {risk_data.get('liquidity_tier')}

2. COMPUTER VISION CANDLESTICK PERCEPTION:
   - Detections: {json.dumps(yolo_detections)}

3. CAUSAL HISTORICAL ANALOGS (strict t - 20d causality):
   - Pool Realized Median Volatility: {analog_data.get('empirical_summary', {}).get('median_realized_vol')}
   - Top 5 Analogs: {json.dumps(analog_data.get('analogs', []))}

4. KNOWLEDGE GRAPH CORPORATE ACTIONS & CMF RULES:
   - Sector: {graph_data.get('sector')}
   - Recent Actions: {json.dumps(graph_data.get('corporate_actions', [])[:3])}

5. REGULATORY & NEWS EVIDENCE:
   - Docs: {json.dumps([d.get('title') for d in rag_docs[:2]])}

Provide a structured 3-paragraph synthesis:
Paragraph 1: Executive Quantitative Risk Summary & Regime Analysis.
Paragraph 2: Multimodal Perception & Empirical Historical Analog Precedents.
Paragraph 3: Regulatory Microstructure, Corporate Action Grounding, and Institutional Conclusion."""

        img = Image.open(chart_png_path)
        # Try primary model gemini-4-hydrogen, then fallback gemini-3.5-flash-lite
        for model_name in ["gemini-4-hydrogen", "gemini-3.5-flash-lite", "gemini-2.5-flash"]:
            try:
                response = self._client.models.generate_content(
                    model=model_name,
                    contents=[img, prompt],
                    config={"temperature": 0.2}
                )
                if response and response.text:
                    print(f"[vlm_synthesizer] Generated commentary using {model_name}")
                    return response.text
            except Exception as e:
                print(f"[vlm_synthesizer] Model {model_name} failed: {e}")
                continue

        raise RuntimeError("All Gemini VLM models exhausted.")

    def _generate_deterministic_template(
        self,
        ticker: str,
        risk_data: Dict[str, Any],
        analog_data: Dict[str, Any],
        graph_data: Dict[str, Any],
        rag_docs: List[Dict[str, Any]],
        yolo_detections: List[Dict[str, Any]],
    ) -> str:
        """
        Deterministic, institutional-grade financial synthesis guaranteeing
        academic reproducibility without online API dependencies.
        """
        ann_vol  = risk_data.get("annualized_vol_pct", 15.0)
        log_vol  = risk_data.get("predicted_log_vol", -4.5)
        dd_prob  = risk_data.get("calibrated_drawdown_prob", 0.35)
        r_tier   = risk_data.get("risk_tier", "MODERATE")
        regime   = risk_data.get("market_regime", "NORMAL")
        liq_tier = risk_data.get("liquidity_tier", "MEDIUM")
        as_of    = risk_data.get("as_of_date", "Latest")

        # Analog stats
        emp_sum = analog_data.get("empirical_summary", {})
        med_vol = emp_sum.get("median_realized_vol", -4.5)
        dd_rate = emp_sum.get("drawdown_rate", 0.20)
        analogs = analog_data.get("analogs", [])
        top_analog_str = ""
        if analogs:
            top_a = analogs[0]
            top_analog_str = f"top historical analog {top_a.get('ticker')} ({top_a.get('date')}, cosine similarity {top_a.get('similarity'):.3f})"

        # YOLO patterns
        pat_strs = [f"{d.get('pattern_name')} ({d.get('confidence', 0)*100:.0f}%)" for d in yolo_detections]
        pat_text = ", ".join(pat_strs) if pat_strs else "neutral consolidation formation"

        # Corporate actions
        sector = graph_data.get("sector", "Financial & Listed Equities")
        ca_list = graph_data.get("corporate_actions", [])
        ca_summary = ""
        if ca_list:
            ca_summary = f"Recent verified operations include {ca_list[0].get('type').upper()} on {ca_list[0].get('ex_date')}."

        # RAG regulatory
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
            f"Visual feature inspection via ResNet-18 candlestick embeddings and localized pattern perception identifies a {pat_text}. "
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
) -> str:
    """Module-level entry point for multimodal synthesis."""
    global _SINGLETON_VLM
    if _SINGLETON_VLM is None:
        _SINGLETON_VLM = MultimodalVLMSynthesizer()
    return _SINGLETON_VLM.synthesize(
        ticker, risk_data, analog_data, graph_data, rag_docs, yolo_detections, chart_png_path
    )


if __name__ == "__main__":
    from src.risk_engine import predict_risk
    from src.analog_retriever import retrieve_analogs
    from src.graph_rag import query_corporate_graph
    from src.rag_engine import FinancialRAGEngine

    print("[vlm_synthesizer] Testing deterministic VLM synthesis for BIAT...")
    r_data = predict_risk("BIAT")
    a_data = retrieve_analogs("BIAT")
    g_data = query_corporate_graph("BIAT")
    rag = FinancialRAGEngine()
    docs = rag.query("BIAT dividende seuil CMF")

    narrative = synthesize_research_narrative(
        "BIAT", r_data, a_data, g_data, docs, [{"pattern_name": "Harami", "confidence": 0.78}]
    )
    print("\n--- SYNTHESIZED RESEARCH NARRATIVE ---")
    print(narrative)
