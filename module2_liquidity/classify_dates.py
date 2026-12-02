"""T1: Classify all 123 BVMT Physionomie PDFs into data/processed/v3/date_status.csv.

Statuses:
  - full_session: standard report with non-empty Actions table and extracted JSON
  - abbreviated_bulletin: short bulletin (<10 pages) or non-standard layout without Actions table
  - no_equity_session: blank placeholder PDF or "Aucune donnée" on Actions page
  - missing_json: standard full_session PDF whose extracted JSON does not exist yet

Usage:
  python classify_dates.py --limit 10
  python classify_dates.py
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

from config import ROOT

RAW_DIR = ROOT / "data" / "raw" / "physionomie" / "fr"
EXT_DIR = ROOT / "data" / "extracted"
ROUTE_DIR = EXT_DIR / "routes"
OUT_CSV = ROOT / "data" / "processed" / "v3" / "date_status.csv"


def _page_ink_fraction(doc: pymupdf.Document, page_no_1idx: int) -> float:
    if page_no_1idx < 1 or page_no_1idx > doc.page_count:
        return 0.0
    pix = doc[page_no_1idx - 1].get_pixmap(dpi=50)
    im = Image.frombytes("L", [pix.width, pix.height], pix.samples)
    arr = np.asarray(im)
    return float(np.mean(arr < 245))


def _actions_pages_heuristic(doc: pymupdf.Document, date: str) -> tuple[list[int], int, int]:
    """Use cached route if available, else fast deterministic layout rule without slow full-PDF OCR."""
    rcache = ROUTE_DIR / f"{date}.json"
    if rcache.exists():
        r = json.loads(rcache.read_text(encoding="utf-8"))
        return (
            r.get("actions_pages") or [],
            r.get("market_indicators_page") or 2,
            r.get("group_breakdown_page") or 7,
        )
    # Standard BVMT Physionomie layout: 29 pages -> April 2-page Actions [19,20]; >=30 pages -> [22]
    n = doc.page_count
    if n == 29:
        return [19, 20], 2, 7
    if n >= 30:
        return [22], 2, 7
    if 19 <= n <= 28:
        return [19], 2, 7
    return [], 2, 7


def classify_one(pdf_path: Path) -> dict[str, str]:
    date = pdf_path.stem.replace("fr-physionomie-seance-", "")
    doc = pymupdf.open(pdf_path)
    n_pages = doc.page_count
    is_landscape = all(doc[i].rect.width > doc[i].rect.height for i in range(min(n_pages, 2)))

    ext_path = EXT_DIR / f"{date}.json"
    rcache = ROUTE_DIR / f"{date}.json"
    ext_obj = json.loads(ext_path.read_text(encoding="utf-8")) if ext_path.exists() else None
    route_obj = json.loads(rcache.read_text(encoding="utf-8")) if rcache.exists() else None

    if n_pages < 10 or not is_landscape:
        doc.close()
        return {
            "date": date,
            "status": "abbreviated_bulletin",
            "reason_code": "short_bulletin_pages",
            "page_count": str(n_pages),
            "actions_pages": "",
            "p2_page": "",
            "p7_page": "",
        }

    # Fast ink check on page 2 & page 19 detects 36-page blank placeholder PDFs in <10ms
    ink_p2 = _page_ink_fraction(doc, 2)
    ink_p19 = _page_ink_fraction(doc, 19)
    if ink_p2 < 0.002 and ink_p19 < 0.002:
        doc.close()
        return {
            "date": date,
            "status": "no_equity_session",
            "reason_code": "blank_pages_pdf",
            "page_count": str(n_pages),
            "actions_pages": "",
            "p2_page": "2",
            "p7_page": "7",
        }

    actions_pages, p2_no, p7_no = _actions_pages_heuristic(doc, date)

    if (route_obj and route_obj.get("report_type") == "no_equity_session") or (
        ext_obj and ext_obj.get("report_type") == "no_equity_session"
    ):
        doc.close()
        return {
            "date": date,
            "status": "no_equity_session",
            "reason_code": "aucune_donnee_actions",
            "page_count": str(n_pages),
            "actions_pages": "",
            "p2_page": str(p2_no),
            "p7_page": str(p7_no),
        }

    # Check if Actions page is "Aucune donnée" (23-page PDFs have tiny ink <0.008 on p19)
    if actions_pages and _page_ink_fraction(doc, actions_pages[0]) < 0.009:
        doc.close()
        return {
            "date": date,
            "status": "no_equity_session",
            "reason_code": "aucune_donnee_actions",
            "page_count": str(n_pages),
            "actions_pages": ",".join(str(p) for p in actions_pages),
            "p2_page": str(p2_no),
            "p7_page": str(p7_no),
        }

    doc.close()
    if not ext_path.exists():
        return {
            "date": date,
            "status": "missing_json",
            "reason_code": "no_extracted_json",
            "page_count": str(n_pages),
            "actions_pages": ",".join(str(p) for p in actions_pages),
            "p2_page": str(p2_no),
            "p7_page": str(p7_no),
        }

    return {
        "date": date,
        "status": "full_session",
        "reason_code": "standard_actions_session",
        "page_count": str(n_pages),
        "actions_pages": ",".join(str(p) for p in actions_pages),
        "p2_page": str(p2_no),
        "p7_page": str(p7_no),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    pdfs = sorted(RAW_DIR.glob("fr-physionomie-seance-*.pdf"))
    if args.limit > 0:
        pdfs = pdfs[: args.limit]

    rows = [classify_one(p) for p in pdfs]
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["date", "status", "reason_code", "page_count", "actions_pages", "p2_page", "p7_page"])
        w.writeheader()
        w.writerows(rows)

    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"wrote {OUT_CSV} ({len(rows)} PDFs): {counts}")


if __name__ == "__main__":
    main()
