"""
main.py — BVMT Multimodal Quantitative Risk & Perception Engine
================================================================
Production entrypoint for institutional risk memorandums on Bourse de Tunis (BVMT).

Usage:
  # CLI
  python main.py --ticker BIAT --output reports/BIAT_report.pdf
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
      2. Generates anchored quantitative risk predictions (Vol, DD Prob, Regime, Liquidity).
      3. Retrieves top causal historical analogs (strict t - 20d causality, same-ticker cooldown).
      4. Traverses Knowledge Graph for audited corporate actions & CMF rules.
      5. Retrieves dense regulatory CMF filings and financial news.
      6. Renders candlestick chart with YOLO visual pattern detection overlays.
      7. Synthesizes publication-grade research narrative (VLM / deterministic template).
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
    print(f"    - Predicted Log-Vol: {risk_data['predicted_log_vol']:.4f} (Annualized: {risk_data['annualized_vol_pct']:.2f}%)")
    print(f"    - Calibrated Drawdown Prob: {risk_data['calibrated_drawdown_prob']*100:.1f}%")
    print(f"    - Risk Tier: {risk_data['risk_tier']} | Regime: {risk_data['market_regime']} | Liquidity: {risk_data['liquidity_tier']}")

    # 3. Causal Historical Analogs
    print(f"[*] Retrieving Causal Historical Analogs (t - 20d causality & cooldown)...")
    analog_data = retrieve_analogs(ticker, as_of_date=as_of, top_k_return=5)
    analogs = analog_data.get("analogs", [])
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

    # 6. Chart & YOLO Perception
    print(f"[*] Rendering Presentation Candlestick Chart & YOLO Perception...")
    chart_dir = ROOT / "reports" / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)
    chart_png = str(chart_dir / f"{ticker}_candlestick_{as_of}.png")
    _, detections = annotate_candlestick_chart(ticker_df, ticker, chart_png, window=60)
    print(f"    - Localized Visual Detections: {len(detections)} pattern(s) identified")

    # 7. Multimodal VLM Narrative
    print(f"[*] Synthesizing Multimodal Research Commentary...")
    narrative = synthesize_research_narrative(
        ticker=ticker,
        risk_data=risk_data,
        analog_data=analog_data,
        graph_data=graph_data,
        rag_docs=rag_docs,
        yolo_detections=detections,
        chart_png_path=chart_png,
    )

    # 8. ReportLab PDF Generation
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
        chart_image_path=chart_png,
        output_pdf_path=output_pdf,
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
        "vlm_narrative": narrative,
        "chart_png_path": chart_png,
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
            # Print serializable JSON
            print(json.dumps({
                "ticker": results["ticker"],
                "as_of_date": results["as_of_date"],
                "risk_data": results["risk_data"],
                "analog_summary": results["analog_data"]["empirical_summary"],
                "top_analogs": results["analog_data"]["analogs"],
            }, indent=2))
        sys.exit(0)
    except Exception as exc:
        print(f"\n[FATAL ERROR] Pipeline execution failed: {exc}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
