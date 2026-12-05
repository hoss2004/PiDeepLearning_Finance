"""
main.py — BVMT Multimodal Quantitative Risk & Perception Engine
================================================================
Production entrypoint for institutional risk memorandums on Bourse de Tunis (BVMT).

Usage:
  # CLI
  python main.py --ticker BIAT --output reports/BIAT_smoke_test.pdf
  python main.py --ticker SFBT --date 2026-11-20

  # Importable API
  from main import run_full_analysis
  result = run_full_analysis("BIAT", date="2026-11-20", output_pdf="reports/BIAT_report.pdf")
"""

from __future__ import annotations

import os
import sys
import json
import argparse
import warnings
from pathlib import Path
from typing import Optional, Dict, Any

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import load_bvmt_ohlcv, get_ticker_ohlcv
from src.risk_engine import predict_risk
from src.analog_retriever import retrieve_analogs
from src.graph_rag import query_corporate_graph
from src.rag_engine import FinancialRAGEngine
from src.yolo_annotator import annotate_candlestick_chart
from src.vlm_synthesizer import synthesize_research_narrative
from src.report_generator import build_pdf_report


def run_full_analysis(
    ticker: str,
    date: Optional[str] = None,
    output_pdf: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executes end-to-end multimodal analysis for `ticker` as of `date`:
      1. Loads and validates adjusted historical quotes.
      2. Generates anchored quantitative risk predictions (Vol, DD Prob, Regime, Liquidity, Cross-Attn Delta).
      3. Retrieves top causal historical analogs (strict t - 20d causality, same-ticker cooldown).
      4. Traverses Knowledge Graph for audited corporate actions & CMF rules.
      5. Retrieves dense regulatory CMF filings and financial news.
      6. Renders presentation candlestick chart and overlays visible YOLO/pattern bounding boxes.
      7. Synthesizes publication-grade research narrative (Live Gemini VLM or deterministic fallback).
      8. Generates institutional 2-page PDF report.
    """
    ticker = ticker.upper().strip()
    print(f"\n=======================================================")
    print(f"BVMT MULTIMODAL QUANTITATIVE RISK ANALYSIS: {ticker}")
    print(f"=======================================================")

    # 1. Load Data
    b_df = load_bvmt_ohlcv()
    ticker_df = get_ticker_ohlcv(ticker, b_df)

    # 2. Risk Engine
    print(f"[*] Running Anchored Cross-Attention Risk Engine...")
    risk_data = predict_risk(ticker, as_of_date=date)
    as_of = risk_data["as_of_date"]
    import pandas as pd
    ticker_df = ticker_df[ticker_df["Date"] <= pd.Timestamp(as_of)].copy()
    print(f"    - Predicted Log-Vol: {risk_data['predicted_log_vol']:.6f} (Annualized: {risk_data['annualized_vol_pct']:.2f}%)")
    print(f"    - Calibrated Drawdown Prob: {risk_data['calibrated_drawdown_prob']*100:.1f}%")
    print(f"    - Anchor vs Residual Delta: {risk_data['anchor_vs_residual_delta']:.6f} (raw: {risk_data.get('raw_anchor_delta_unrounded', 0.0):.8f})")
    print(f"    - Risk Tier: {risk_data['risk_tier']} | Regime: {risk_data['market_regime']} | Liquidity: {risk_data['liquidity_tier']}")

    # 3. Causal Historical Analogs
    print(f"[*] Retrieving Causal Historical Analogs (t - 20d causality & cooldown)...")
    analog_data = retrieve_analogs(ticker, as_of_date=as_of, top_k_return=5)
    analogs = analog_data.get("analogs", [])
    if analogs:
        print(f"    - Retrieved {len(analogs)} deduplicated analogs. Top match: {analogs[0]['ticker']} ({analogs[0]['date']}, sim={analogs[0]['similarity']})")

    # 4. Knowledge Graph RAG
    print(f"[*] Querying Corporate Actions & Regulatory Knowledge Graph...")
    graph_data = query_corporate_graph(ticker, as_of_date=as_of, hops=2)
    print(f"    - Sector: {graph_data['sector']} ({len(graph_data['sector_peers'])} sector peers)")
    print(f"    - Historical Corporate Operations (<= {as_of}): {graph_data['n_corporate_actions']} verified actions")

    # 5. Regulatory RAG
    print(f"[*] Searching CMF Regulatory Filings & News...")
    rag = FinancialRAGEngine()
    rag_docs = rag.query(f"{ticker} dividende resultat reservation seuil CMF", top_k=2)

    # 6. Chart & YOLO Perception (Generate clean base chart + prominent bounding box annotated chart)
    print(f"[*] Rendering Candlestick Chart & YOLO Perception Overlays...")
    chart_dir = ROOT / "reports" / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)
    base_chart_png = str(chart_dir / f"{ticker}_candlestick_{as_of}_raw.png")
    annotated_chart_png = str(chart_dir / f"{ticker}_candlestick_{as_of}_annotated.png")

    annotated_chart_path, detections = annotate_candlestick_chart(
        ticker_df=ticker_df,
        ticker=ticker,
        base_chart_path=base_chart_png,
        annotated_chart_path=annotated_chart_png,
        window=60,
    )
    if detections:
        det_summary = ", ".join([f"{d['pattern_name']} ({d['confidence']*100:.0f}%)" for d in detections])
        print(f"    - Visual Detections: {det_summary} (Annotated BBoxes Plotted: YES)")
    else:
        print(f"    - Visual Detections: No chart pattern detected above threshold")

    # 7. Multimodal VLM Narrative (Passes ANNOTATED chart path to VLM)
    print(f"[*] Synthesizing Multimodal Research Commentary...")
    narrative, synthesis_source, synthesis_model = synthesize_research_narrative(
        ticker=ticker,
        risk_data=risk_data,
        analog_data=analog_data,
        graph_data=graph_data,
        rag_docs=rag_docs,
        yolo_detections=detections,
        chart_png_path=annotated_chart_path,
    )
    print(f"    - Synthesis Mode: {synthesis_source} (Model: {synthesis_model})")

    # 8. ReportLab PDF Generation (Passes ANNOTATED chart path to ReportLab)
    if output_pdf is None:
        output_pdf = str(ROOT / "reports" / f"{ticker}_Institutional_Report_{as_of}.pdf")

    print(f"[*] Generating Institutional Research PDF Memorandum...")
    pdf_path = build_pdf_report(
        ticker=ticker,
        risk_data=risk_data,
        analog_data=analog_data,
        graph_data=graph_data,
        rag_docs=rag_docs,
        yolo_detections=detections,
        vlm_narrative=narrative,
        chart_image_path=annotated_chart_path,
        output_pdf_path=output_pdf,
        synthesis_model=synthesis_model,
    )

    pdf_size = Path(pdf_path).stat().st_size
    print(f"    - Generated PDF: {pdf_path} ({pdf_size:,} bytes)")
    print(f"=======================================================")
    print(f"Analysis complete for {ticker} | Exit Code: 0")
    print(f"=======================================================\n")

    return {
        "ticker": ticker,
        "as_of_date": as_of,
        "risk_data": risk_data,
        "analog_data": analog_data,
        "graph_data": graph_data,
        "rag_docs": rag_docs,
        "yolo_detections": detections,
        "annotated_chart_path": annotated_chart_path,
        "vlm_narrative": narrative,
        "synthesis_source": synthesis_source,
        "synthesis_model": synthesis_model,
        "pdf_path": pdf_path,
        "pdf_size_bytes": pdf_size,
    }


def main():
    parser = argparse.ArgumentParser(
        description="BVMT Multimodal Quantitative Risk & Research Reporting Engine",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--ticker", type=str, default="BIAT",
        help="BVMT liquid equity ticker symbol (e.g. BIAT, SFBT, BT, TJARI)"
    )
    parser.add_argument(
        "--date", type=str, default=None,
        help="Evaluation as-of date (YYYY-MM-DD). Defaults to latest available."
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Path for generated institutional PDF report."
    )
    parser.add_argument(
        "--json-only", action="store_true",
        help="Output raw JSON analysis without building PDF."
    )

    args = parser.parse_args()

    out_pdf = args.output
    if args.json_only:
        out_pdf = None

    try:
        results = run_full_analysis(ticker=args.ticker, date=args.date, output_pdf=out_pdf)
        if args.json_only:
            print(json.dumps({
                "ticker": results["ticker"],
                "as_of_date": results["as_of_date"],
                "risk_data": results["risk_data"],
                "analog_summary": results["analog_data"]["empirical_summary"],
                "top_analogs": results["analog_data"]["analogs"],
                "synthesis_source": results["synthesis_source"],
                "synthesis_model": results["synthesis_model"],
                "annotated_chart": results["annotated_chart_path"],
            }, indent=2))
        sys.exit(0)
    except Exception as exc:
        print(f"\n[FATAL ERROR] Pipeline execution failed: {exc}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
