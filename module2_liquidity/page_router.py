"""Dynamic multimodal page router for BVMT Physionomie PDFs.

Replaces hardcoded page numbers (2, 7, 22) with contact-sheet VLM routing
so variable-length PDFs (23-36 pages) and multi-page 'Instruments - Actions'
tables are located accurately and cached on disk.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import pymupdf
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from config import ROOT
from llm_client import CallBudget, generate_structured

RAW_DIR = ROOT / "data" / "raw" / "physionomie" / "fr"
ROUTE_DIR = ROOT / "data" / "extracted" / "routes"
SHEET_DIR = ROOT / "data" / "img" / "sheets"


class PageRoute(BaseModel):
    """Structured map of 1-indexed page numbers inside one daily BVMT PDF."""

    date: str
    page_count: int
    report_type: Literal["standard", "abbreviated", "empty_pdf", "no_equity_session", "unknown"]
    market_indicators_page: int | None = Field(
        default=None, description="Page titled 'Indicateurs & Activité des marchés'."
    )
    palmares_pages: list[int] = Field(
        default_factory=list, description="Pages titled 'Marché Principal : Palmarès' or 'Principaux écarts'."
    )
    group_breakdown_page: int | None = Field(
        default=None, description="Page with table 'Répartition du volume par groupe de cotation'."
    )
    investor_category_page: int | None = Field(
        default=None, description="Page titled 'Marché Principal : par catégorie d'avoirs' (OPCVM, Etranger, etc.)."
    )
    actions_pages: list[int] = Field(
        default_factory=list,
        description="ALL 1-indexed pages containing the equity table 'Instruments – Actions' (1 or 2 consecutive pages ending with a Total row, BEFORE 'Instruments – Lignes secondaires').",
    )
    bonds_start_page: int | None = Field(
        default=None, description="First page of 'Instruments – Lignes secondaires' or bond tables."
    )
    notes: str = ""


ROUTER_PROMPT = """You are inspecting a contact sheet of numbered pages from a BVMT daily stock-market PDF ('Physionomie Boursière').
Each tile has a red label `[P#]` in the top-left corner indicating its 1-indexed page number.

Identify the exact 1-indexed page numbers for:
1. `market_indicators_page`: page titled "Indicateurs & Activité des marchés" (usually page 2).
2. `palmares_pages`: pages titled "Marché Principal : Palmarès" or "Principaux écarts".
3. `group_breakdown_page`: page containing the table "Répartition du volume par groupe de cotation" (rows 11, 99, 12, 32, Total).
4. `investor_category_page`: page titled "Marché Principal : par catégorie d'avoirs" (Achat/Vente by T. Libre, OPCVM, Etranger...).
5. `actions_pages`: ALL pages of the equity table "Instruments – Actions" (Marché principal).
   IMPORTANT:
   - Sometimes "Instruments – Actions" fits on 1 page (e.g. P22).
   - Sometimes it spans 2 consecutive pages: the first has the dark blue banner "Instruments – Actions", and the second page continues the equity table (sector rows like SANTE, SERVICES FINANCIERS, TELECOMMUNICATIONS) and ends with the "Total" row right BEFORE "Instruments – Lignes secondaires".
   - NEVER include "Instruments – Lignes secondaires" (which lists bonds with Da/DA and group 32) or "Marché Hors Cote".
6. `bonds_start_page`: first page titled "Instruments – Lignes secondaires".

Return ONLY the structured JSON matching the schema."""


def pdf_path_for(date: str) -> Path:
    return RAW_DIR / f"fr-physionomie-seance-{date}.pdf"


def build_contact_sheets(
    pdf_path: Path,
    out_dir: Path = SHEET_DIR,
    thumb_width: int = 440,
    cols: int = 4,
    max_pages_per_sheet: int = 20,
) -> tuple[list[Path], int, bool]:
    """Render numbered thumbnail contact sheet(s) for a PDF.

    Returns (sheet_paths, page_count, is_landscape_standard).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf_path)
    n_pages = doc.page_count
    is_landscape = all(doc[i].rect.width > doc[i].rect.height for i in range(min(n_pages, 3)))

    thumbs: list[tuple[int, Image.Image]] = []
    header_h = 26
    for idx in range(n_pages):
        page = doc[idx]
        zoom = thumb_width / max(page.rect.width, 1.0)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
        page_im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        tile = Image.new("RGB", (page_im.width, page_im.height + header_h), (255, 255, 255))
        tile.paste(page_im, (0, header_h))
        draw = ImageDraw.Draw(tile)
        draw.rectangle([0, 0, page_im.width, header_h], fill=(24, 38, 66))
        draw.rectangle([4, 2, 72, header_h - 2], fill=(185, 28, 28))
        draw.text((12, 6), f"P{idx + 1}", fill=(255, 255, 255))
        thumbs.append((idx + 1, tile))
    doc.close()

    sheets: list[Path] = []
    stem = pdf_path.stem.replace("fr-physionomie-seance-", "")
    for chunk_idx in range(0, len(thumbs), max_pages_per_sheet):
        chunk = thumbs[chunk_idx : chunk_idx + max_pages_per_sheet]
        tw = max(im.width for _, im in chunk)
        th = max(im.height for _, im in chunk)
        rows = (len(chunk) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * tw, rows * th), (240, 240, 240))
        for pos, (_pno, im) in enumerate(chunk):
            r, c = divmod(pos, cols)
            canvas.paste(im, (c * tw, r * th))
        out_path = out_dir / f"{stem}_sheet{chunk_idx // max_pages_per_sheet}.jpg"
        canvas.save(out_path, quality=85)
        sheets.append(out_path)
    return sheets, n_pages, is_landscape


def route_pdf(
    date: str,
    model: str | None = None,
    provider: str = "ollama",
    budget: CallBudget | None = None,
    force: bool = False,
) -> PageRoute:
    """Locate section page numbers for a date, caching the result in routes/{date}.json."""
    ROUTE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = ROUTE_DIR / f"{date}.json"
    if cache_path.exists() and not force:
        return PageRoute.model_validate_json(cache_path.read_text(encoding="utf-8"))

    pdf_path = pdf_path_for(date)
    if not pdf_path.exists():
        raise FileNotFoundError(f"Missing PDF: {pdf_path}")

    sheets, n_pages, is_landscape = build_contact_sheets(pdf_path)
    if n_pages < 10 or not is_landscape:
        route = PageRoute(
            date=date,
            page_count=n_pages,
            report_type="abbreviated",
            notes=f"Pre-filtered without LLM call (pages={n_pages}, landscape={is_landscape}).",
        )
        cache_path.write_text(route.model_dump_json(indent=2), encoding="utf-8")
        return route

    imgs = [Image.open(s) for s in sheets]
    prompt = f"{ROUTER_PROMPT}\n\nPDF date: {date} | Total pages: {n_pages} | Contact sheets: {len(imgs)}."
    route, used_model = generate_structured(
        prompt=prompt,
        schema=PageRoute,
        images=imgs,
        model=model,
        provider=provider,
        budget=budget,
        max_output_tokens=2048,
    )
    route.date = date
    route.page_count = n_pages
    if not route.actions_pages:
        route.report_type = "abbreviated"
    else:
        route.report_type = "standard"
    route.notes = f"routed_by={used_model}"
    cache_path.write_text(route.model_dump_json(indent=2), encoding="utf-8")
    return route


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build contact sheets and/or route BVMT PDF pages.")
    ap.add_argument("date", help="Session date YYYY-MM-DD (e.g., 2026-04-02)")
    ap.add_argument("--sheets-only", action="store_true", help="Render contact sheets without calling LLM.")
    ap.add_argument("--provider", type=str, default="ollama")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.sheets_only:
        sheets, n_pages, is_landscape = build_contact_sheets(pdf_path_for(args.date))
        print(f"{args.date}: pages={n_pages}, landscape={is_landscape}, sheets={[str(s) for s in sheets]}")
    else:
        r = route_pdf(args.date, model=args.model, provider=args.provider, force=args.force)
        print(r.model_dump_json(indent=2))
