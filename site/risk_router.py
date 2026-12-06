"""
risk_router.py — FastAPI Router for BVMT Multimodal Quantitative Risk & Perception
=================================================================================
Exposes Yassine's Anchored Cross-Attention, Causal FAISS Analogs, Knowledge Graph,
YOLOv8 Candlestick Perception, Gemini VLM, and 2-page PDF Memorandum inside InvestIQ.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Dict, Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import run_full_analysis  # noqa: E402

router = APIRouter(tags=["Multimodal Risk"])

# In-memory cache of the latest run per ticker so chart/PDF endpoints serve instantaneously
_LATEST_RUNS: Dict[str, Dict[str, Any]] = {}


@router.get("/api/risk/tickers")
def api_risk_tickers():
    import pandas as pd
    ml_path = ROOT / "data" / "processed" / "ml_dataset.parquet"
    if not ml_path.exists():
        raise HTTPException(status_code=404, detail="ml_dataset.parquet not found")
    df = pd.read_parquet(ml_path, columns=["Ticker", "Date"])
    df["Date"] = pd.to_datetime(df["Date"])
    grouped = df.groupby("Ticker")["Date"].agg(["min", "max"]).reset_index().sort_values("Ticker")
    tickers = [
        {
            "ticker": str(row["Ticker"]),
            "min_date": str(row["min"].date()),
            "max_date": str(row["max"].date()),
        }
        for _, row in grouped.iterrows()
    ]
    return {"tickers": tickers}


@router.get("/api/risk/{ticker}")
def api_run_risk(
    ticker: str,
    date: Optional[str] = Query(default=None, description="Optional EOD date YYYY-MM-DD"),
):
    tkr = ticker.upper().strip()
    cache_key = f"{tkr}::{date or 'latest'}"
    try:
        out_pdf = str(ROOT / "reports" / f"{tkr}_ui_report_{date or 'latest'}.pdf")
        res = run_full_analysis(ticker=tkr, date=date, output_pdf=out_pdf)
        _LATEST_RUNS[cache_key] = res
        _LATEST_RUNS[tkr] = res
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Risk pipeline failed for {tkr}: {exc}")

    # ── Strictly Causal Vol Percentile & Historical Outcome Verification ──
    import numpy as np
    import pandas as pd
    ml_path = ROOT / "data" / "processed" / "ml_dataset.parquet"
    vol_percentile_data = {"percentile": 50, "label": "Normal", "history_start_year": 2010, "as_of_date": res["as_of_date"]}
    realized_outcome = {"available": False}
    if ml_path.exists():
        df_ml = pd.read_parquet(ml_path, columns=["Ticker", "Date", "y_vol", "y_dd"])
        df_tkr = df_ml[df_ml["Ticker"] == tkr].copy()
        df_tkr["Date"] = pd.to_datetime(df_tkr["Date"])
        df_tkr = df_tkr.sort_values("Date").reset_index(drop=True)
        as_of_dt = pd.Timestamp(res["as_of_date"])

        # Causal history: only 20-day windows that completed on or before as_of_dt
        causal_cutoff = as_of_dt - pd.tseries.offsets.BusinessDay(20)
        hist_sub = df_tkr[(df_tkr["Date"] <= causal_cutoff) & df_tkr["y_vol"].notna()]
        if not hist_sub.empty:
            hist_ann = np.exp(hist_sub["y_vol"].values) * np.sqrt(252) * 100.0
            pred_ann = float(res["risk_data"]["annualized_vol_pct"])
            pct = int(round(float(np.mean(hist_ann <= pred_ann)) * 100.0))
            pct = max(0, min(100, pct))
            lbl = "Calm" if pct < 33 else ("Normal" if pct <= 66 else ("Elevated" if pct <= 85 else "High"))
            vol_percentile_data = {
                "percentile": pct,
                "label": lbl,
                "history_start_year": int(hist_sub["Date"].min().year),
                "as_of_date": res["as_of_date"],
            }

        # Realized outcome: available if >= 20 trading days exist after as_of_dt and targets are non-null
        future_rows = df_tkr[df_tkr["Date"] > as_of_dt]
        target_row = df_tkr[df_tkr["Date"] <= as_of_dt].tail(1)
        if len(future_rows) >= 20 and not target_row.empty:
            yv = target_row["y_vol"].iloc[0]
            yd = target_row["y_dd"].iloc[0]
            if pd.notna(yv) and pd.notna(yd):
                realized_outcome = {
                    "available": True,
                    "realized_annualized_vol_pct": round(float(np.exp(float(yv)) * np.sqrt(252) * 100.0), 2),
                    "realized_dd_gt_5pct": bool(float(yd) > 0.05),
                }

    dt_qs = f"?date={date}" if date else ""
    return {
        "ticker": res["ticker"],
        "as_of_date": res["as_of_date"],
        "risk_data": res["risk_data"],
        "vol_percentile_data": vol_percentile_data,
        "realized_outcome": realized_outcome,
        "analog_data": res["analog_data"],
        "graph_data": {
            "sector": res["graph_data"].get("sector"),
            "sector_peers": res["graph_data"].get("sector_peers", []),
            "n_direct_actions": res["graph_data"].get("n_direct_actions", 0),
            "direct_corporate_actions": res["graph_data"].get("direct_corporate_actions", []),
            "rules": res["graph_data"].get("rules", []),
        },
        "yolo_detections": res["yolo_detections"],
        "annotated_chart_url": f"/api/risk/chart/{tkr}{dt_qs}",
        "vlm_narrative": res["vlm_narrative"],
        "synthesis_source": res["synthesis_source"],
        "synthesis_model": res["synthesis_model"],
        "pdf_url": f"/api/risk/pdf/{tkr}{dt_qs}",
    }


@router.get("/api/risk/chart/{ticker}")
def api_risk_chart(
    ticker: str,
    date: Optional[str] = Query(default=None, description="Optional EOD date YYYY-MM-DD"),
):
    tkr = ticker.upper().strip()
    cache_key = f"{tkr}::{date or 'latest'}"
    res = _LATEST_RUNS.get(cache_key) or _LATEST_RUNS.get(tkr)
    if res and Path(res["annotated_chart_path"]).exists():
        return FileResponse(res["annotated_chart_path"], media_type="image/png")

    charts = sorted((ROOT / "reports" / "charts").glob(f"{tkr}_candlestick_*_annotated.png"))
    if charts:
        return FileResponse(str(charts[-1]), media_type="image/png")
    raise HTTPException(status_code=404, detail=f"No annotated chart found for {tkr}. Run /api/risk/{tkr} first.")


@router.get("/api/risk/pdf/{ticker}")
def api_risk_pdf(
    ticker: str,
    date: Optional[str] = Query(default=None, description="Optional EOD date YYYY-MM-DD"),
):
    tkr = ticker.upper().strip()
    cache_key = f"{tkr}::{date or 'latest'}"
    res = _LATEST_RUNS.get(cache_key) or _LATEST_RUNS.get(tkr)
    if res and Path(res["pdf_path"]).exists():
        return FileResponse(
            res["pdf_path"],
            media_type="application/pdf",
            filename=f"{tkr}_BVMT_Risk_Memorandum.pdf",
        )

    fallback_pdf = ROOT / "reports" / f"{tkr}_ui_report_{date or 'latest'}.pdf"
    if fallback_pdf.exists():
        return FileResponse(
            str(fallback_pdf),
            media_type="application/pdf",
            filename=f"{tkr}_BVMT_Risk_Memorandum.pdf",
        )
    raise HTTPException(status_code=404, detail=f"No PDF found for {tkr}. Run /api/risk/{tkr} first.")
