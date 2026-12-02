"""Layer 2: Multimodal Market & Flow Context Extraction.

Uses page_router.py + Gemini Vision structured outputs to extract market breadth
(Hausse/Baisse/NC/Suspendu), TUNINDEX trend, block-trade share (Marché de Blocs),
investor-category flows (OPCVM, Etranger, Contrat de liquidité), and top movers
from the BVMT visual charts & summary pages.

Also builds deterministic session-level microstructure features from Layer 1
extracted JSONs so Layer 3 fusion works seamlessly even while VLM context
extraction is being backfilled across all sessions.

Usage:
  python extract_context.py --build-table          # compile cached + panel context -> data/processed/daily_context.csv
  python extract_context.py --extract 2026-10-27   # VLM-extract rich visual context for one date
  python extract_context.py --extract-all --limit 5 --max-calls 10
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pymupdf
from PIL import Image
from pydantic import BaseModel, Field

from config import ROOT
from llm_client import BudgetExceeded, CallBudget, generate_structured
from page_router import pdf_path_for, route_pdf

CTX_DIR = ROOT / "data" / "context"
IMG_DIR = ROOT / "data" / "img" / "pages"
OUT_CSV = ROOT / "data" / "processed" / "daily_context.csv"
EXTRACTED_DIR = ROOT / "data" / "extracted"

for d in (CTX_DIR, IMG_DIR, OUT_CSV.parent):
    d.mkdir(parents=True, exist_ok=True)


class DailyMarketContext(BaseModel):
    """Structured multimodal context extracted from BVMT summary & chart pages."""

    date: str = ""
    tunindex_level: float | None = None
    tunindex_var_pct: float | None = None
    listed_count: int | None = None
    advancers_count: int | None = None
    decliners_count: int | None = None
    unchanged_count: int | None = None
    nc_count: int | None = Field(default=None, description="Non-coté (zero trades) pill count.")
    suspended_count: int | None = Field(default=None, description="Suspendu pill count.")
    central_book_tnd: float | None = None
    block_market_tnd: float | None = None
    opcvm_buy_tnd: float | None = None
    opcvm_sell_tnd: float | None = None
    foreign_buy_tnd: float | None = None
    foreign_sell_tnd: float | None = None
    liquidity_contract_buy_tnd: float | None = None
    liquidity_contract_sell_tnd: float | None = None
    top_active_names: list[str] = Field(default_factory=list)
    top_gainers: list[str] = Field(default_factory=list)
    top_losers: list[str] = Field(default_factory=list)
    chart_trend: str = Field(
        default="unknown",
        description="One of: uptrend, pullback, range_bound, selloff, unknown",
    )
    liquidity_regime: str = Field(
        default="concentrated",
        description="One of: broad_liquid, concentrated, thin_defensive, block_driven",
    )
    analyst_notes: list[str] = Field(
        default_factory=list,
        description="2-4 concise grounded bullets citing exact figures from the pages/charts.",
    )


CONTEXT_PROMPT = """You are a quantitative market-structure analyst reading pages from the BVMT daily report ("Physionomie Boursière").
Extract the exact figures and visual chart readings into the schema:
1. From "Indicateurs & Activité des marchés":
   - TUNINDEX level & daily Var. du jour (%)
   - Sociétés Cotées, Hausse (advancers), Baisse (decliners), Inchangé (unchanged), NC, Suspendu pill counts
   - Visual TUNINDEX / TUNINDEX20 chart trend (uptrend, pullback, range_bound, selloff)
2. From "Marché Principal : par compartiment & par groupe de cotation" (if provided):
   - Carnet d'ordres Central vs Marché de Blocs (Capitaux en TND)
3. From "Marché Principal : par catégorie d'avoirs" (if provided):
   - Achat & Vente (Capitaux en TND) for OPCVM, Etranger + Etranger Géré (sum or Etranger), and Contrat de liquidité / Rachat
4. From "Marché Principal : Palmarès" (if provided):
   - Top 5 most active stock names (Valeurs les plus actives by Capitaux en TND), top gainers, top losers
5. Synthesize `liquidity_regime` and `analyst_notes` strictly grounded in the visible numbers and charts.
French numbers: spaces=thousands, comma=decimal."""


def _render_page(date: str, page_no: int, dpi: int = 180) -> Path:
    out = IMG_DIR / f"{date}_ctx_p{page_no}.png"
    if out.exists():
        return out
    doc = pymupdf.open(pdf_path_for(date))
    doc[page_no - 1].get_pixmap(dpi=dpi).save(out)
    doc.close()
    return out


def extract_vlm_context(
    date: str,
    model: str | None = None,
    provider: str = "ollama",
    budget: CallBudget | None = None,
    force: bool = False,
) -> DailyMarketContext:
    """Extract and cache VLM multimodal context for one session."""
    cache = CTX_DIR / f"{date}.json"
    if cache.exists() and not force:
        return DailyMarketContext.model_validate_json(cache.read_text(encoding="utf-8"))

    from local_ocr import route_pdf_local
    route = route_pdf_local(date)
    if route.report_type != "standard":
        ctx = DailyMarketContext(date=date, analyst_notes=["Abbreviated report; standard context pages absent."])
        cache.write_text(ctx.model_dump_json(indent=2), encoding="utf-8")
        return ctx

    pages: list[int] = []
    if route.market_indicators_page:
        pages.append(route.market_indicators_page)
    if route.investor_category_page:
        pages.append(route.investor_category_page)
    if not pages:
        pages = [2]

    # Attach at most 2 key summary pages (Market Indicators + Investor Flow) so 4B local VLMs stay crisp
    imgs = [Image.open(_render_page(date, p, dpi=140)) for p in pages[:2]]
    ctx, used_model = generate_structured(
        prompt=f"{CONTEXT_PROMPT}\n\nSession date: {date} | Pages attached: {pages[:2]}",
        schema=DailyMarketContext,
        images=imgs,
        model=model,
        provider=provider,
        budget=budget,
        max_output_tokens=2048,
    )
    ctx.date = date
    ctx.analyst_notes.append(f"[extracted_by={used_model}]")
    cache.write_text(ctx.model_dump_json(indent=2), encoding="utf-8")
    return ctx


def _panel_microstructure_rows() -> pd.DataFrame:
    """Compute session-level market microstructure features from extracted JSONs + panel."""
    rows: list[dict] = []
    for f in sorted(EXTRACTED_DIR.glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        date = d.get("date", f.stem)
        stocks = [r for r in d.get("p22", {}).get("rows", []) if r.get("row_type") == "stock"]
        p2_val = (d.get("p2", {}).get("market_principal") or {}).get("value_tnd") or 0
        groups = {g.get("group"): g for g in d.get("p7", {}).get("groups", [])}
        g99_val = (groups.get(99) or {}).get("value_tnd") or 0
        g_tot_val = (groups.get(0) or {}).get("value_tnd") or p2_val or 0

        vals = np.array([float(r.get("value_tnd") or 0.0) for r in stocks], dtype=float)
        tot_eq_val = float(vals.sum())
        if len(vals) > 0 and tot_eq_val > 0:
            shares = vals / tot_eq_val
            hhi = float(np.sum(shares ** 2))
            top5_share = float(np.sort(shares)[-5:].sum())
            zero_share = float(np.mean([(r.get("trades") or 0) == 0 for r in stocks]))
        else:
            hhi = np.nan
            top5_share = np.nan
            zero_share = np.nan

        rows.append(
            {
                "date": date,
                "mkt_principal_value_tnd": float(g_tot_val),
                "mkt_g99_share": float(g99_val / g_tot_val) if g_tot_val > 0 else np.nan,
                "mkt_hhi_concentration": hhi,
                "mkt_top5_share": top5_share,
                "mkt_zero_trade_share": zero_share,
                "mkt_n_extracted_stocks": len(stocks),
            }
        )
    return pd.DataFrame(rows)


def build_context_table() -> pd.DataFrame:
    """Merge cached VLM contexts with session-level microstructure features into daily_context.csv."""
    base = _panel_microstructure_rows()
    vlm_rows: list[dict] = []
    for f in sorted(CTX_DIR.glob("*.json")):
        try:
            c = DailyMarketContext.model_validate_json(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        tot_cat = (c.central_book_tnd or 0.0) + (c.block_market_tnd or 0.0)
        mkt_val = max(tot_cat, 1.0)
        vlm_rows.append(
            {
                "date": c.date,
                "tunindex_var_pct": c.tunindex_var_pct,
                "breadth_ratio": (c.advancers_count or 0) / max((c.advancers_count or 0) + (c.decliners_count or 0), 1),
                "nc_share": (c.nc_count or 0) / max(c.listed_count or 1, 1) if c.listed_count else np.nan,
                "suspended_count": c.suspended_count,
                "block_share": (c.block_market_tnd or 0.0) / tot_cat if tot_cat > 0 else np.nan,
                "opcvm_net_share": ((c.opcvm_buy_tnd or 0.0) - (c.opcvm_sell_tnd or 0.0)) / mkt_val,
                "foreign_net_share": ((c.foreign_buy_tnd or 0.0) - (c.foreign_sell_tnd or 0.0)) / mkt_val,
                "chart_trend": c.chart_trend,
                "liquidity_regime": c.liquidity_regime,
            }
        )
    vlm_df = pd.DataFrame(vlm_rows)
    if len(base) == 0 and len(vlm_df) == 0:
        merged = pd.DataFrame(columns=["date"])
    elif len(vlm_df) == 0:
        merged = base.copy()
    elif len(base) == 0:
        merged = vlm_df.copy()
    else:
        merged = base.merge(vlm_df, on="date", how="outer")

    merged = merged.sort_values("date").reset_index(drop=True)
    merged.to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV} ({len(merged)} dates, {len(vlm_rows)} VLM-enriched)")
    return merged


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", type=str, default="", help="Extract VLM context for one date (YYYY-MM-DD)")
    ap.add_argument("--extract-all", action="store_true", help="Extract VLM context across available PDFs")
    ap.add_argument("--build-table", action="store_true", help="Build data/processed/daily_context.csv")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--max-calls", type=int, default=20)
    ap.add_argument("--provider", type=str, default="ollama")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    budget = CallBudget(max_calls=args.max_calls)
    if args.extract:
        ctx = extract_vlm_context(args.extract, model=args.model, provider=args.provider, budget=budget, force=args.force)
        print(ctx.model_dump_json(indent=2))
        build_context_table()
    elif args.extract_all:
        raw_dir = ROOT / "data" / "raw" / "physionomie" / "fr"
        dates = sorted(p.stem.replace("fr-physionomie-seance-", "") for p in raw_dir.glob("*.pdf"))
        done = 0
        for d in dates:
            if not args.force and (CTX_DIR / f"{d}.json").exists():
                continue
            if done >= args.limit:
                break
            try:
                extract_vlm_context(d, model=args.model, provider=args.provider, budget=budget, force=args.force)
                done += 1
                print(f"[{d}] context extracted")
            except BudgetExceeded:
                print(f"[{d}] stopped: budget reached")
                break
            except Exception as err:
                print(f"[{d}] error: {err}")
        build_context_table()
    else:
        build_context_table()
