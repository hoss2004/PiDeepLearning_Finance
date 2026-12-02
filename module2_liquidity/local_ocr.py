"""Local RapidOCR-based router and structured table extractor for BVMT PDFs.

Replaces slow/throttled VLM row-by-row transcription with deterministic
bounding-box OCR + direct cell-crop text_recognizer fallback for tiny
1-digit cells (~20-35s per PDF, zero API calls), leaving Ollama/VLMs for
targeted self-healing of any remaining edge cases, Layer-2 synthesis, and
Layer-3 analyst reasoning.
"""
from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from PIL import Image, ImageOps
from rapidocr_onnxruntime import RapidOCR

from page_router import PageRoute, ROUTE_DIR, pdf_path_for

_OCR: RapidOCR | None = None

CANONICAL_SECTORS = [
    "AGRO ALIMENTAIRE ET BOISSONS",
    "ASSURANCE",
    "AUTOMOBILES ET EQUIPEMENTIERS",
    "BANQUES",
    "BATIMENT ET MATERIAUX DE CONSTRUCTION",
    "BIENS ET SERVICES INDUSTRIELS",
    "CHIMIE",
    "DISTRIBUTION",
    "MATIERES PREMIERES",
    "PETROLE ET GAZ",
    "PRODUITS MENAGERS ET DE SOIN PERSONNEL",
    "SANTE",
    "SERVICES FINANCIERS",
    "TECHNOLOGIE",
    "TELECOMMUNICATIONS",
    "VOYAGE ET LOISIRS",
]
SECTOR_KEYWORDS = (
    "AGRO", "ASSURANCE", "AUTOMOBILE", "BANQUE", "BATIMENT", "BIENS",
    "CHIMIE", "DISTRIBUTION", "MATIERES", "PETROLE", "PRODUITS",
    "SANTE", "SERVICES", "TECHNOLOGIE", "TELECOMMUNICATION", "VOYAGE",
)

DEFAULT_COLS = {
    "name": (0.005, 0.100),
    "isin": (0.100, 0.168),
    "mnemo": (0.168, 0.198),
    "compar": (0.196, 0.214),
    "grp_mode": (0.212, 0.258),
    "trades": (0.435, 0.492),
    "qty": (0.492, 0.529),
    "value_tnd": (0.529, 0.562),
    "close": (0.562, 0.594),
    "change_pct": (0.594, 0.630),
    "vwap_veille": (0.632, 0.665),
    "vwap": (0.665, 0.695),
}


def get_ocr() -> RapidOCR:
    global _OCR
    if _OCR is None:
        _OCR = RapidOCR()
    return _OCR


def parse_fr_num(txt: str | None) -> float | None:
    if not txt:
        return None
    s = txt.strip()
    if s in ("-", "–", "—", "NC", ""):
        return None
    s = re.sub(r"\s+[A-Za-z\-–]+$", "", s).strip()
    s = s.replace("%", "").replace("\u202f", "").replace("\xa0", "").replace(" ", "")
    s = s.replace(",", ".")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def parse_fr_int(txt: str | None) -> int | None:
    v = parse_fr_num(txt)
    if v is None:
        return None
    return int(round(v))


def _ocr_image(im: Image.Image) -> list[tuple[list[list[float]], str, float]]:
    arr = np.asarray(im.convert("RGB"))
    res, _ = get_ocr()(arr)
    return res or []


def _rec_cell(im: Image.Image, x0_frac: float, x1_frac: float, yc: float, page_w: int, half_h: int = 18) -> str:
    """Bypass DBNet detector and run text_recognizer directly on a tiny cell crop."""
    w, h = im.size
    left = max(0, int(page_w * x0_frac))
    right = min(w, int(page_w * x1_frac))
    top = max(0, int(yc - half_h))
    bot = min(h, int(yc + half_h))
    if right <= left or bot <= top:
        return ""
    crop = im.crop((left, top, right, bot)).convert("RGB")
    res, _ = get_ocr().text_recognizer([np.asarray(crop)])
    if not res:
        return ""
    txt, _score = res[0]
    return (txt or "").strip()


def _header_text(page: pymupdf.Page, dpi: int = 110) -> str:
    """Read inverted dark banner + header + bottom Total strip in ONE RapidOCR call."""
    pix = page.get_pixmap(dpi=dpi)
    im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    gray = np.asarray(im.convert("L"))
    # Skip blank placeholder pages (e.g., 2026-04-13) in <5ms instead of running OCR
    if float(np.mean(gray < 245)) < 0.002:
        return ""
    w, h = im.size
    inv_top = ImageOps.invert(im.crop((0, 0, w, int(h * 0.13))))
    top = im.crop((0, int(h * 0.13), w, int(h * 0.24)))
    bot = im.crop((0, int(h * 0.85), w, h))
    stacked = Image.new("RGB", (w, inv_top.height + top.height + bot.height), (255, 255, 255))
    stacked.paste(inv_top, (0, 0))
    stacked.paste(top, (0, inv_top.height))
    stacked.paste(bot, (0, inv_top.height + top.height))
    return " | ".join(txt for _b, txt, _s in _ocr_image(stacked))


def route_pdf_local(date: str, force: bool = False) -> PageRoute:
    """Locate BVMT report sections offline using RapidOCR on page headers/footers."""
    ROUTE_DIR.mkdir(parents=True, exist_ok=True)
    cache = ROUTE_DIR / f"{date}.json"
    if cache.exists() and not force:
        return PageRoute.model_validate_json(cache.read_text(encoding="utf-8"))

    pdf_path = pdf_path_for(date)
    if not pdf_path.exists():
        raise FileNotFoundError(f"Missing PDF: {pdf_path}")

    doc = pymupdf.open(pdf_path)
    n_pages = doc.page_count
    is_landscape = all(doc[i].rect.width > doc[i].rect.height for i in range(min(n_pages, 3)))
    if n_pages < 10 or not is_landscape:
        doc.close()
        route = PageRoute(
            date=date,
            page_count=n_pages,
            report_type="abbreviated",
            notes=f"local_ocr pre-filter (pages={n_pages}, landscape={is_landscape})",
        )
        cache.write_text(route.model_dump_json(indent=2), encoding="utf-8")
        return route

    market_ind = None
    palmares: list[int] = []
    grp_page = None
    inv_page = None
    actions_pages: list[int] = []
    bonds_start = None
    in_actions = False
    non_blank_pages = 0

    for idx in range(n_pages):
        pno = idx + 1
        # Pages 10..15 hold bonds/annual recaps; skipping them cuts routing OCR time in half
        if 10 <= pno <= 15:
            continue
        txt = _header_text(doc[idx]).lower()
        if not txt:
            continue
        non_blank_pages += 1
        norm = re.sub(r"\s+", " ", txt)
        nospace = norm.replace(" ", "")

        if "indicateurs" in norm and "march" in norm and market_ind is None:
            market_ind = pno
        if "palmar" in norm or ("principaux" in norm and "cart" in norm):
            palmares.append(pno)
        if "repartitionduvolumepargroupedecotation" in nospace and pno <= 12:
            grp_page = pno
        if "avoirs" in nospace and "categorie" in nospace and pno <= 12:
            inv_page = pno

        if (
            "lignessecondaires" in nospace
            or "secondaires" in nospace
            or "obligations" in nospace
            or "horscote" in nospace
            or "derniercours" in nospace
            or "emetteur" in nospace
        ):
            if pno >= 12 and bonds_start is None and (
                "lignes" in nospace or "secondaires" in nospace or "obligations" in nospace or "emetteur" in nospace
            ):
                bonds_start = pno
            if in_actions:
                in_actions = False
            if actions_pages and bonds_start is not None:
                break
            continue

        if "instruments" in nospace and "actions" in nospace:
            if "aucunedonnee" in nospace:
                doc.close()
                route = PageRoute(
                    date=date,
                    page_count=n_pages,
                    report_type="no_equity_session",
                    market_indicators_page=market_ind or 2,
                    palmares_pages=palmares,
                    group_breakdown_page=grp_page or 7,
                    investor_category_page=inv_page,
                    actions_pages=[],
                    bonds_start_page=bonds_start,
                    notes="routed_by=local_ocr (Aucune donnee on Actions page)",
                )
                cache.write_text(route.model_dump_json(indent=2), encoding="utf-8")
                return route
            in_actions = True
            actions_pages.append(pno)
            if "total" in nospace:
                in_actions = False
            continue

        if in_actions:
            actions_pages.append(pno)
            if "total" in nospace:
                in_actions = False
                if bonds_start is not None:
                    break

    doc.close()
    rtype = "standard" if actions_pages else ("empty_pdf" if non_blank_pages <= 1 else "abbreviated")
    route = PageRoute(
        date=date,
        page_count=n_pages,
        report_type=rtype,
        market_indicators_page=market_ind or 2,
        palmares_pages=palmares,
        group_breakdown_page=grp_page or 7,
        investor_category_page=inv_page,
        actions_pages=actions_pages,
        bonds_start_page=bonds_start,
        notes="routed_by=local_ocr",
    )
    cache.write_text(route.model_dump_json(indent=2), encoding="utf-8")
    return route


def _cluster_rows(
    items: list[tuple[list[list[float]], str, float]], y_tol: float
) -> list[tuple[float, list[tuple[float, float, str]]]]:
    """Group OCR boxes into horizontal rows returning (y_center, sorted_cells)."""
    pts = []
    for box, txt, _sc in items:
        x0 = min(p[0] for p in box)
        x1 = max(p[0] for p in box)
        yc = sum(p[1] for p in box) / 4.0
        pts.append((yc, x0, x1, txt.strip()))
    pts.sort(key=lambda t: t[0])

    rows: list[list[tuple[float, float, float, str]]] = []
    for item in pts:
        if not rows or abs(item[0] - rows[-1][0][0]) > y_tol:
            rows.append([item])
        else:
            rows[-1].append(item)
    return [
        (
            float(np.mean([it[0] for it in r])),
            [(x0, x1, txt) for _y, x0, x1, txt in sorted(r, key=lambda t: t[1])],
        )
        for r in rows
    ]


def extract_p2_local(page_png: Path) -> dict[str, Any]:
    """Extract p2 Marché Principal numbers and Cap. Titres de capital."""
    im = Image.open(page_png)
    w, h = im.size
    top_im = im.crop((0, 0, w, int(h * 0.55)))
    items = _ocr_image(top_im)
    rows = _cluster_rows(items, y_tol=max(10.0, h * 0.005))

    trades = qty = value_tnd = cap_eq = None
    for _yc, row in rows:
        joined = " ".join(t for _, _, t in row)
        nums = [(x0 / w, parse_fr_int(t)) for x0, _x1, t in row if parse_fr_int(t) is not None]
        # Marché Principal numbers sit in 0.46 < x/w < 0.68; Sociétés Cotées pills are x/w >= 0.68
        right_nums = [v for xf, v in nums if 0.46 < xf < 0.68 and v is not None]
        if len(right_nums) == 3 and ("marche" in joined.lower() or right_nums[2] > right_nums[1]):
            if trades is None:
                trades, qty, value_tnd = right_nums

    if value_tnd is None:
        for _yc, row in rows:
            right_nums = [parse_fr_int(t) for x0, _x1, t in row if 0.46 < (x0 / w) < 0.68 and parse_fr_int(t) is not None]
            if len(right_nums) == 3 and right_nums[2] and right_nums[2] > 1000:
                trades, qty, value_tnd = right_nums
                break

    # Look in left sidebar (x < 0.24, y > 0.30*h) for "Cote : Titres de capital" value
    for idx, (yc, row) in enumerate(rows):
        if yc < h * 0.28:
            continue
        joined = " ".join(t for _, _, t in row if x0_in_left(row, w))
        if "titres de capital" in joined.lower():
            # Value sits on the same row or the row immediately above
            for check_idx in (idx, max(0, idx - 1)):
                cand = [parse_fr_int(t) for x0, _x1, t in rows[check_idx][1] if (x0 / w) < 0.24 and parse_fr_int(t) is not None]
                if cand:
                    cap_eq = float(cand[0])
                    break
            if cap_eq is not None:
                break

    return {
        "market_principal": {"trades": trades, "qty": qty, "value_tnd": value_tnd},
        "cap_titres_de_capital": cap_eq if cap_eq is not None else value_tnd,
    }


def x0_in_left(row: list[tuple[float, float, str]], w: int) -> bool:
    return any((x0 / w) < 0.25 for x0, _x1, _t in row)


def extract_p7_local(page_png: Path) -> dict[str, Any]:
    """Extract p7 'Répartition du volume par groupe de cotation' (top or bottom half)."""
    im = Image.open(page_png)
    w, h = im.size
    crop = im.crop((0, 0, int(w * 0.54), int(h * 0.85)))
    items = _ocr_image(crop)
    rows = _cluster_rows(items, y_tol=max(10.0, h * 0.005))

    # If both Compartiment and Groupe tables exist on p7, start after 'groupe de cotation'
    start_idx = 0
    for idx, (_yc, row) in enumerate(rows):
        joined = " ".join(t for _, _, t in row).lower()
        if "groupe de cotation" in joined or "groupedecotation" in joined:
            start_idx = idx + 1

    groups: list[dict[str, Any]] = []
    seen: set[int] = set()
    for _yc, row in rows[start_idx:]:
        texts = [t for _, _, t in row]
        if not texts:
            continue
        first = texts[0].strip()
        grp_id = 0 if "total" in first.lower() else parse_fr_int(first)
        if grp_id not in (0, 11, 12, 32, 99) or grp_id in seen:
            continue
        vals = [parse_fr_int(t) for _x0, _x1, t in row[1:]]
        nums = [v for v in vals if v is not None]
        if len(nums) >= 3:
            seen.add(grp_id)
            groups.append({"group": grp_id, "trades": nums[0], "qty": nums[1], "value_tnd": nums[2]})
            if grp_id == 0:
                break
    return {"groups": groups}


def _assign_col(xc: float) -> str | None:
    for name, (lo, hi) in DEFAULT_COLS.items():
        if lo <= xc <= hi:
            return name
    return None


def _canonical_sector(name: str) -> str | None:
    u = re.sub(r"[^A-Z ]", " ", name.upper()).strip()
    u = re.sub(r"\s+", " ", u)
    if len(u) < 4:
        return None
    matches = difflib.get_close_matches(u, CANONICAL_SECTORS, n=1, cutoff=0.58)
    if matches:
        return matches[0]
    u_nospace = u.replace(" ", "")
    for cs in CANONICAL_SECTORS:
        if u_nospace == cs.replace(" ", "") or (len(u_nospace) >= 6 and u_nospace[:6] == cs.replace(" ", "")[:6]):
            return cs
    if any(k in u_nospace for k in SECTOR_KEYWORDS):
        return u
    return None


def _extract_band_ocr(band_png: Path, page_w: int, band_idx: int, n_bands: int) -> list[dict[str, Any]]:
    im = Image.open(band_png)
    w, h = im.size
    left_x0, left_x1 = 0, int(w * 0.27)
    right_x0, right_x1 = int(w * 0.43), int(w * 0.70)
    left_items = _ocr_image(im.crop((left_x0, 0, left_x1, h)))
    right_items = _ocr_image(im.crop((right_x0, 0, right_x1, h)))
    items = list(left_items)
    for box, txt, sc in right_items:
        shifted = [[pt[0] + right_x0, pt[1]] for pt in box]
        items.append((shifted, txt, sc))
    if not items:
        return []
    session_crop = im.crop((0, 0, int(w * 0.71), h))

    rows = _cluster_rows(items, y_tol=max(10.0, page_w * 0.0028))
    out: list[dict[str, Any]] = []

    for yc, row in rows:
        # Drop rows clipped on the overlapping top/bottom edge of interior bands
        edge_margin = min(yc, h - yc)
        if band_idx > 0 and yc < 22:
            continue
        if band_idx < n_bands - 1 and (h - yc) < 22:
            continue

        cells: dict[str, list[str]] = {}
        for x0, x1, txt in row:
            xc_norm = ((x0 + x1) * 0.5) / page_w
            x1_norm = x1 / page_w
            low = txt.lower()
            if any(k in low for k in ("secteur", "code isin", "mnemo", "memo", "cloture", "clôture", "séance", "seance", "marché", "instruments")):
                cells = {}
                break
            col = _assign_col(x1_norm if xc_norm > 0.44 else xc_norm)
            if col:
                cells.setdefault(col, []).append(txt)
        if not cells:
            continue

        name_txt = " ".join(cells.get("name", [])).strip()
        isin_txt = " ".join(cells.get("isin", [])).strip().upper().replace(" ", "")
        if len(isin_txt) > 12 and isin_txt.startswith("TN"):
            isin_txt = isin_txt[:12]
        if isin_txt.startswith("TNO"):
            isin_txt = "TN0" + isin_txt[3:]
        mnemo_txt = " ".join(cells.get("mnemo", [])).strip().upper()
        gm_txt = " ".join(cells.get("grp_mode", [])).strip()

        trades = parse_fr_int(" ".join(cells.get("trades", [])))
        qty = parse_fr_int(" ".join(cells.get("qty", [])))
        val = parse_fr_num(" ".join(cells.get("value_tnd", [])))
        close = parse_fr_num(" ".join(cells.get("close", [])))
        chg = parse_fr_num(" ".join(cells.get("change_pct", [])))
        vwap_veille = parse_fr_num(" ".join(cells.get("vwap_veille", [])))
        vwap = parse_fr_num(" ".join(cells.get("vwap", [])))

        if name_txt.upper().startswith("TOTAL"):
            out.append(
                {
                    "row_type": "total",
                    "sector": None,
                    "mnemo": None,
                    "compar": None,
                    "group": None,
                    "mode": None,
                    "trades": trades,
                    "qty": qty,
                    "value_tnd": val,
                    "close": None,
                    "change_pct": None,
                    "vwap": None,
                    "_margin": float(edge_margin),
                }
            )
            continue

        has_isin = bool(re.match(r"^TN[A-Z0-9]{8,12}$", isin_txt))
        canon_sec = _canonical_sector(name_txt) if (not has_isin and not mnemo_txt and not gm_txt) else None
        if canon_sec and (trades is not None or qty is not None or val is not None):
            if trades is None and ((qty is not None and qty > 0) or (val is not None and val > 0)):
                trades = parse_fr_int(_rec_cell(session_crop, 0.452, 0.491, yc, page_w))
            out.append(
                {
                    "row_type": "sector_subtotal",
                    "sector": canon_sec,
                    "mnemo": None,
                    "compar": None,
                    "group": None,
                    "mode": None,
                    "trades": trades,
                    "qty": qty,
                    "value_tnd": val,
                    "close": None,
                    "change_pct": None,
                    "vwap": None,
                    "_margin": float(edge_margin),
                }
            )
            continue

        if not (has_isin or re.match(r"^[A-Z]{2,8}$", mnemo_txt)):
            continue
        if not has_isin:
            rec_i = _rec_cell(session_crop, 0.105, 0.172, yc, page_w).upper().replace(" ", "")
            if rec_i.startswith("TNO"):
                rec_i = "TN0" + rec_i[3:]
            if re.match(r"^TN[A-Z0-9]{8,12}$", rec_i):
                isin_txt = rec_i
                has_isin = True

        # Direct cell-crop text_recognizer rescue for 1-digit numbers or missed cells
        if trades is None and ((qty is not None and qty > 0) or (val is not None and val > 0)):
            trades = parse_fr_int(_rec_cell(session_crop, 0.452, 0.491, yc, page_w))
        if qty is None and ((trades is not None and trades > 0) or (val is not None and val > 0)):
            qty = parse_fr_int(_rec_cell(session_crop, 0.493, 0.528, yc, page_w))
        if val is None and ((trades is not None and trades > 0) or (qty is not None and qty > 0)):
            val = parse_fr_num(_rec_cell(session_crop, 0.530, 0.561, yc, page_w))
        # Arithmetic sanity cross-check: if qty * vwap diverges >2% from value_tnd, re-read qty with text_recognizer
        px = vwap if (vwap is not None and vwap > 0) else close
        if qty and val and px and px > 0 and abs(qty * px - val) / max(val, 1.0) > 0.02:
            rec_q = parse_fr_int(_rec_cell(session_crop, 0.493, 0.528, yc, page_w))
            if rec_q and abs(rec_q * px - val) < abs(qty * px - val):
                qty = rec_q
        if (not mnemo_txt or not re.match(r"^[A-Z]{2,8}$", mnemo_txt)) and has_isin:
            rec_m = _rec_cell(session_crop, 0.171, 0.197, yc, page_w).upper()
            if re.match(r"^[A-Z]{2,8}$", rec_m):
                mnemo_txt = rec_m

        grp = None
        mode = None
        m_grp = re.search(r"\b(11|12|99)\b", gm_txt)
        if m_grp:
            grp = int(m_grp.group(1))
        if "continu" in gm_txt.lower():
            mode = "Continu"
        elif "fix" in gm_txt.lower():
            mode = "Fixing"
        if grp is None:
            rec_g = _rec_cell(session_crop, 0.210, 0.228, yc, page_w)
            m_rg = re.search(r"\b(11|12|99)\b", rec_g)
            if m_rg:
                grp = int(m_rg.group(1))
        if grp is None and mode == "Continu":
            grp = 11
        elif grp is None and mode == "Fixing":
            grp = 12

        compar = " ".join(cells.get("compar", [])).strip().upper()
        if compar not in ("A", "B", "S"):
            compar = None

        out.append(
            {
                "row_type": "stock",
                "isin": isin_txt if has_isin else None,
                "sector": None,
                "mnemo": mnemo_txt or None,
                "compar": compar,
                "group": grp,
                "mode": mode,
                "trades": trades,
                "qty": qty,
                "value_tnd": val,
                "close": close,
                "change_pct": chg,
                "vwap_veille": vwap_veille,
                "vwap": vwap,
                "_margin": float(edge_margin),
            }
        )

    return out


def extract_actions_bands_ocr(band_paths: list[Path], page_w: int) -> list[list[dict[str, Any]]]:
    """Run local RapidOCR on each non-blank band image."""
    n = len(band_paths)
    return [_extract_band_ocr(p, page_w=page_w, band_idx=i, n_bands=n) for i, p in enumerate(band_paths)]


if __name__ == "__main__":
    import argparse
    import time
    from self_heal import _assemble_p22, check_result, gate_fails, make_bands, render

    ap = argparse.ArgumentParser()
    ap.add_argument("date")
    ap.add_argument("--force-route", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    r = route_pdf_local(args.date, force=args.force_route)
    print("ROUTE:", r.actions_pages, "| p2:", r.market_indicators_page, "| p7:", r.group_breakdown_page)
    if r.report_type != "standard":
        print("Abbreviated report:", r.report_type)
        raise SystemExit(0)

    p2 = extract_p2_local(render(args.date, r.market_indicators_page or 2))
    p7 = extract_p7_local(render(args.date, r.group_breakdown_page or 7))
    print("P2:", p2)
    print("P7:", p7)

    ordered, cache = [], {}
    for pno in r.actions_pages:
        pg = render(args.date, pno)
        pw = Image.open(pg).size[0]
        bs = make_bands(pg)
        for bi, rows in enumerate(extract_actions_bands_ocr(bs, pw)):
            ordered.append((pno, bi))
            cache[(pno, bi)] = rows

    p22, _ = _assemble_p22(cache, ordered)
    res = {"date": args.date, "report_type": "standard", "p2": p2, "p7": p7, "p22": p22}
    fs = check_result(res)
    stocks = [x for x in p22["rows"] if x["row_type"] == "stock"]
    subs = [x for x in p22["rows"] if x["row_type"] == "sector_subtotal"]
    tot = [x for x in p22["rows"] if x["row_type"] == "total"]
    print(f"elapsed={time.time()-t0:.1f}s | stocks={len(stocks)} | subs={len(subs)} | tot={tot}")
    print(f"ALL FAILS={len(fs)} | GATE FAILS={len(gate_fails(fs))}")
    for f in fs[:15]:
        print(" ", f)
