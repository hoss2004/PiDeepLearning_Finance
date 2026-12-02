"""Layer 1 self-healing v9: dynamic page routing + Pydantic structured extraction
+ targeted band-level retry with reconciliation feedback.

Preserves backward-compatible JSON contract (p2, p7, p22) while routing dynamically
to the actual pages (including multi-page 'Instruments - Actions') via page_router.py.

Usage:
  python self_heal.py --audit
  python self_heal.py --show 2026-10-27
  python self_heal.py --heal --limit 3 --max-calls 20 --model gemini-2.5-flash
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Literal

import numpy as np
import pymupdf
from PIL import Image
from pydantic import BaseModel, Field

from config import ROOT
from config_gates import GATE_TAGS, RECON_ABS_TOL, RECON_REL_TOL
from llm_client import BudgetExceeded, CallBudget, generate_structured
from page_router import route_pdf
from repair_rows import repair_result

RAW = ROOT / "data" / "raw" / "physionomie" / "fr"
OUT = ROOT / "data" / "extracted"
IMG = ROOT / "data" / "img" / "pages"
QUAR = OUT / "quarantine"
for d in (OUT, IMG, QUAR):
    d.mkdir(parents=True, exist_ok=True)

DPI = 300
GATE = GATE_TAGS


class MarketPrincipal(BaseModel):
    trades: int | None = None
    qty: int | None = None
    value_tnd: int | None = None


class P2Indicators(BaseModel):
    market_principal: MarketPrincipal
    cap_titres_de_capital: float | None = None


class GroupRow(BaseModel):
    group: int
    trades: int | None = None
    qty: int | None = None
    value_tnd: int | None = None


class P7Groups(BaseModel):
    groups: list[GroupRow] = Field(default_factory=list)


class ActionRow(BaseModel):
    row_type: Literal["stock", "sector_subtotal", "total"]
    sector: str | None = None
    mnemo: str | None = None
    compar: Literal["A", "B", "S"] | None = None
    group: int | None = None
    mode: Literal["Continu", "Fixing"] | None = None
    trades: int | None = None
    qty: int | None = None
    value_tnd: float | None = None
    close: float | None = None
    change_pct: float | None = None
    vwap: float | None = None


class BandRows(BaseModel):
    rows: list[ActionRow] = Field(default_factory=list)


P2_PROMPT = """From this "Indicateurs & Activité des marchés" page, extract:
- market_principal: row "Marché Principal" (columns Echanges, Quantité, Capitaux (TND))
- cap_titres_de_capital: from "Capitaux traités en TND / Cote : Titres de capital".
French numbers: spaces=thousands, comma=decimal."""

P7_PROMPT = """From the table "Répartition du volume par groupe de cotation", extract rows 11, 99, 12, 32
and the Total row as group=0 (columns Echanges=trades, Quantité=qty, Capitaux en TND=value_tnd)."""

P_BAND_PROMPT = """This image is ONE horizontal band of the table "Instruments – Actions" (BVMT daily report).
Transcribe EVERY row whose text is FULLY visible. IGNORE rows cut by the top or bottom edge of the image.
Rules:
- Orange sector rows carrying numbers => row_type="sector_subtotal", sector=<sector name>, mnemo=null.
- Final row "Total" / "TOTAL" => row_type="total".
- Stock rows => row_type="stock", sector=null, mnemo=<MNEMO code>.
- Session columns (left half under "Séance du ..."): Echanges=trades, Qté/Quantité=qty, Cap. en TND=value_tnd, Clôture=close, Var du jour=change_pct, VWAP=vwap.
- Ignore "Année 2026" cumulative columns on the far right.
- Dash "-" or empty => null. French numbers: spaces=thousands, comma=decimal ("372 231"->372231, "18,940"->18.94).
- For stock rows, group is ALWAYS one of 11, 12, 99. Never invent or omit rows."""


def n0(x):
    return 0 if x in (None, "") else x


def render(date: str, page_no: int) -> Path:
    out = IMG / f"{date}_p{page_no}.png"
    if out.exists():
        return out
    doc = pymupdf.open(RAW / f"fr-physionomie-seance-{date}.pdf")
    pix = doc[page_no - 1].get_pixmap(dpi=DPI)
    pix.save(out)
    doc.close()
    return out


def make_bands(page_png: Path, n: int = 5, overlap_frac: float = 0.08) -> list[Path]:
    im = Image.open(page_png)
    width, height = im.size
    step = height // n
    ov = int(height * overlap_frac)
    paths: list[Path] = []
    for i in range(n):
        top = max(0, i * step - ov)
        bot = min(height, (i + 1) * step + ov)
        crop = im.crop((0, top, width, bot))
        # Skip blank whitespace bands (e.g., bottom half of a half-filled continuation page)
        gray = np.asarray(crop.convert("L"))
        if float(np.mean(gray < 235)) < 0.002:
            continue
        p = page_png.with_name(f"{page_png.stem}_band{i}.png")
        crop.save(p)
        paths.append(p)
    return paths


def key(r: dict) -> tuple:
    t = r.get("row_type")
    if t == "sector_subtotal":
        return ("b", re.sub(r"\s+", "", (r.get("sector") or "").upper()))
    if t == "total":
        return ("t",)
    isin = (r.get("isin") or "").strip().upper()
    if re.match(r"^TN[A-Z0-9]{8,12}$", isin):
        return ("i", isin)
    m = (r.get("mnemo") or "").strip().upper()
    return ("s", m or f"{r.get('close')}|{r.get('trades')}")


def check_result(res: dict) -> list[dict]:
    if res.get("report_type") == "abbreviated":
        return []
    fails: list[dict] = []
    rows = res.get("p22", {}).get("rows", [])
    stocks = [r for r in rows if r.get("row_type") == "stock"]
    subs = [r for r in rows if r.get("row_type") == "sector_subtotal"]
    tot = next((r for r in rows if r.get("row_type") == "total"), None)

    def chk(tag: str, a: float, b: float) -> None:
        if abs(a - b) > max(RECON_ABS_TOL, RECON_REL_TOL * abs(b)):
            fails.append({"tag": tag, "got": a, "exp": b})

    if not stocks:
        fails.append({"tag": "Z no stock rows", "got": 0, "exp": 1})
    for s in subs:
        mem = [r for r in stocks if r.get("sector") == s.get("sector")]
        for c in ("trades", "qty", "value_tnd"):
            chk(f"A sector {s.get('sector')} {c}", sum(n0(r.get(c)) for r in mem), n0(s.get(c)))
    if tot:
        for c in ("trades", "qty", "value_tnd"):
            chk(f"B subtotals->TOTAL {c}", sum(n0(s.get(c)) for s in subs), n0(tot.get(c)))
    g = {x["group"]: x for x in res.get("p7", {}).get("groups", [])}
    if tot:
        for c in ("trades", "qty", "value_tnd"):
            chk(f"C TOTAL vs p7 {c}", n0(tot.get(c)), sum(n0(g[k].get(c)) for k in (11, 99, 12) if k in g))
        chk(
            "D p7 Total vs p2 value",
            n0((g.get(0) or {}).get("value_tnd")),
            n0(res.get("p2", {}).get("market_principal", {}).get("value_tnd")),
        )
    for k in (11, 99, 12):
        if k in g:
            mem = [r for r in stocks if r.get("group") == k]
            for c in ("trades", "qty", "value_tnd"):
                chk(f"E group {k} {c}", sum(n0(r.get(c)) for r in mem), n0(g[k].get(c)))
    return fails


def gate_fails(fails: list[dict]) -> list[dict]:
    return [f for f in fails if f["tag"][0] in GATE]


def _assemble_p22(
    band_cache: dict[tuple[int, int], list[dict]],
    ordered_bands: list[tuple[int, int]],
) -> tuple[dict, dict]:
    merged: dict[tuple, dict] = {}
    row_band: dict[tuple, tuple[int, int]] = {}
    order: list[tuple] = []
    sec_bands: dict[str, set[tuple[int, int]]] = {}
    tot_bands: set[tuple[int, int]] = set()
    grp_bands: dict[int | None, set[tuple[int, int]]] = {}

    for bid in ordered_bands:
        for r in band_cache.get(bid, []):
            k = key(r)
            margin = r.get("_margin", 0.0)
            if k not in merged or margin > merged[k].get("_margin", -1.0):
                if k not in merged:
                    order.append(k)
                merged[k] = dict(r)
                row_band[k] = bid
                if r.get("row_type") == "sector_subtotal":
                    sec_bands.setdefault((r.get("sector") or "").upper(), set()).add(bid)
                elif r.get("row_type") == "total":
                    tot_bands.add(bid)
                elif r.get("row_type") == "stock":
                    grp_bands.setdefault(r.get("group"), set()).add(bid)

    out_rows: list[dict] = []
    cur: str | None = None
    for k in order:
        r = merged[k]
        r.pop("_margin", None)
        if r.get("row_type") == "sector_subtotal":
            cur = r.get("sector")
        elif r.get("row_type") == "stock":
            r["sector"] = cur
            if cur:
                sec_bands.setdefault(cur.upper(), set()).add(row_band[k])
        out_rows.append(r)

    return {"rows": out_rows}, {
        "sec_bands": sec_bands,
        "tot_bands": tot_bands,
        "grp_bands": grp_bands,
        "all_bands": set(ordered_bands),
    }


def run_pass(
    date: str,
    model: str | None,
    provider: str,
    engine: str,
    budget: CallBudget,
    state: dict | None = None,
    fb_band: dict[tuple[int, int], str] | None = None,
    fb_page: dict[str, str] | None = None,
    force_route: bool = False,
) -> tuple[dict, dict, dict]:
    """Run extraction (pass 0 uses local OCR in hybrid/ocr mode; retries use VLM on failing bands)."""
    fb_band = fb_band or {}
    fb_page = fb_page or {}
    use_ocr_now = (engine == "ocr") or (engine == "hybrid" and state is None)

    if state is None:
        if engine in ("ocr", "hybrid"):
            from local_ocr import route_pdf_local
            route = route_pdf_local(date, force=force_route)
        else:
            route = route_pdf(date, model=model, provider=provider, budget=budget, force=force_route)
        if route.report_type != "standard":
            return (
                {"date": date, "report_type": route.report_type, "route": route.model_dump(), "p2": {}, "p7": {"groups": []}, "p22": {"rows": []}},
                {},
                {"route": route, "band_cache": {}, "ordered_bands": []},
            )
        p2_no = route.market_indicators_page or 2
        p7_no = route.group_breakdown_page or 7
        ordered_bands: list[tuple[int, int]] = []
        band_paths: dict[tuple[int, int], Path] = {}
        page_widths: dict[int, int] = {}
        for pno in route.actions_pages:
            pg = render(date, pno)
            page_widths[pno] = Image.open(pg).size[0]
            for b_idx, b_path in enumerate(make_bands(pg)):
                bid = (pno, b_idx)
                ordered_bands.append(bid)
                band_paths[bid] = b_path
        state = {
            "route": route,
            "p2_path": render(date, p2_no),
            "p7_path": render(date, p7_no),
            "band_paths": band_paths,
            "page_widths": page_widths,
            "ordered_bands": ordered_bands,
            "band_cache": {},
            "p2": None,
            "p7": None,
        }

    if use_ocr_now:
        from local_ocr import extract_actions_bands_ocr, extract_p2_local, extract_p7_local

        if state["p2"] is None:
            state["p2"] = extract_p2_local(state["p2_path"])
        if state["p7"] is None:
            state["p7"] = extract_p7_local(state["p7_path"])
        by_page: dict[int, list[tuple[int, int]]] = {}
        for bid in state["ordered_bands"]:
            by_page.setdefault(bid[0], []).append(bid)
        for pno, bids in by_page.items():
            paths = [state["band_paths"][b] for b in bids]
            ocr_rows = extract_actions_bands_ocr(paths, page_w=state["page_widths"][pno])
            for bid, rows in zip(bids, ocr_rows):
                state["band_cache"][bid] = rows
                print(f"  [ocr] page {bid[0]} band {bid[1]}: {len(rows)} rows", flush=True)
    else:
        if state["p2"] is None or "p2" in fb_page:
            p2_obj, _ = generate_structured(
                P2_PROMPT + fb_page.get("p2", ""),
                P2Indicators,
                images=[Image.open(state["p2_path"])],
                model=model,
                provider=provider,
                budget=budget,
            )
            state["p2"] = p2_obj.model_dump()

        if state["p7"] is None or "p7" in fb_page:
            p7_obj, _ = generate_structured(
                P7_PROMPT + fb_page.get("p7", ""),
                P7Groups,
                images=[Image.open(state["p7_path"])],
                model=model,
                provider=provider,
                budget=budget,
            )
            state["p7"] = p7_obj.model_dump()

        target_bands = list(state["ordered_bands"]) if not fb_band else [b for b in state["ordered_bands"] if b in fb_band]
        for bid in target_bands:
            b_obj, _ = generate_structured(
                P_BAND_PROMPT + fb_band.get(bid, ""),
                BandRows,
                images=[Image.open(state["band_paths"][bid])],
                model=model,
                provider=provider,
                budget=budget,
            )
            state["band_cache"][bid] = [r.model_dump() for r in b_obj.rows]
            print(f"  [vlm] page {bid[0]} band {bid[1]}: {len(b_obj.rows)} rows", flush=True)

    p22, meta = _assemble_p22(state["band_cache"], state["ordered_bands"])
    res = {
        "date": date,
        "report_type": "standard",
        "route": state["route"].model_dump(),
        "p2": state["p2"],
        "p7": state["p7"],
        "p22": p22,
    }
    res = repair_result(res, ext_dir=OUT)
    return res, meta, state


def build_feedback(fails: list[dict], meta: dict) -> tuple[dict[tuple[int, int], str], dict[str, str]]:
    band_msgs: dict[tuple[int, int], list[str]] = {}
    page_msgs: dict[str, list[str]] = {"p2": [], "p7": []}
    all_bands = meta.get("all_bands", set())

    for f in gate_fails(fails):
        t = f["tag"]
        msg = f"{t}: got {f['got']:.0f} expected {f['exp']:.0f}"
        if t.startswith("A sector"):
            sec = t.split(" ")[2]
            for b in meta.get("sec_bands", {}).get(sec.upper(), all_bands):
                band_msgs.setdefault(b, []).append(msg)
        elif t.startswith("E group"):
            k = int(t.split(" ")[2])
            for b in meta.get("grp_bands", {}).get(k, all_bands):
                band_msgs.setdefault(b, []).append(msg)
        elif t.startswith("C"):
            page_msgs["p7"].append(msg)
            for b in meta.get("tot_bands", all_bands):
                band_msgs.setdefault(b, []).append(msg)
        elif t.startswith("D"):
            page_msgs["p2"].append(msg)
            page_msgs["p7"].append(msg)
        elif t.startswith("Z"):
            for b in all_bands:
                band_msgs.setdefault(b, []).append(msg)

    hdr = "\nRECONCILIATION ERRORS IN PREVIOUS PASS (fix ONLY what is wrong, keep every visible row):\n"
    fb_band = {b: hdr + "\n".join("- " + m for m in ms) + "\n" for b, ms in band_msgs.items()}
    fb_page = {p: hdr + "\n".join("- " + m for m in ms) + "\n" for p, ms in page_msgs.items() if ms}
    return fb_band, fb_page


def heal(
    date: str,
    model: str | None,
    provider: str,
    engine: str,
    budget: CallBudget,
    max_retries: int = 2,
    force: bool = False,
) -> str:
    p = OUT / f"{date}.json"
    if p.exists() and not force:
        try:
            old = json.loads(p.read_text(encoding="utf-8"))
            if not gate_fails(check_result(old)):
                print(f"[{date}] already gate-passing, skip")
                return "healed"
        except Exception:
            pass

    state = fb_band = fb_page = None
    res = {}
    fs = []
    retries = 0 if engine == "ocr" else max_retries
    for attempt in range(retries + 1):
        print(f"[{date}] pass {attempt} ({engine}/{provider})")
        res, meta, state = run_pass(
            date,
            model=model,
            provider=provider,
            engine=engine,
            budget=budget,
            state=state,
            fb_band=fb_band,
            fb_page=fb_page,
            force_route=(force and attempt == 0),
        )
        if res.get("report_type") != "standard":
            p.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[{date}] abbreviated report -> saved metadata")
            return "healed"
        fs = check_result(res)
        # Non-trading / BVMT source-damaged "Aucune donnée" pages have <=2 non-blank bands and 0 stock rows
        p2_tr = n0(res.get("p2", {}).get("market_principal", {}).get("trades"))
        has_stocks = any(r.get("row_type") == "stock" for r in res.get("p22", {}).get("rows", []))
        if not has_stocks and (p2_tr == 0 or len(state["ordered_bands"]) <= 2):
            res["report_type"] = "no_equity_session"
            p.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[{date}] no_equity_session (Aucune donnee / empty Actions table in source PDF) -> saved metadata")
            return "healed"
        if not gate_fails(fs):
            p.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[{date}] GATE PASS after {attempt} retries -> saved")
            return "healed"
        fb_band, fb_page = build_feedback(fs, meta)

    (QUAR / f"{date}.json").write_text(
        json.dumps({"result": res, "fails": fs}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"[{date}] QUARANTINED: {[f['tag'] for f in gate_fails(fs)][:6]}")
    return "quarantined"


def audit() -> list[str]:
    pdfs = sorted(p.stem.replace("fr-physionomie-seance-", "") for p in RAW.glob("fr-physionomie-seance-*.pdf"))
    have = sorted(p.stem for p in OUT.glob("*.json"))
    missing = [d for d in pdfs if d not in have]
    bad = []
    non_eq = 0
    for d in have:
        res = json.loads((OUT / f"{d}.json").read_text(encoding="utf-8"))
        if res.get("report_type", "standard") != "standard":
            non_eq += 1
            continue
        try:
            gf = gate_fails(check_result(res))
        except Exception as e:
            gf = [{"tag": f"Z-ERR {e}", "got": 0, "exp": 0}]
        if gf:
            bad.append((d, sorted({f["tag"][0] for f in gf})))
    std_pass = len(have) - non_eq - len(bad)
    print(f"pdfs={len(pdfs)} extracted={len(have)} missing_json={len(missing)}")
    print(f"GATE-PASSING={std_pass} | non_equity/empty={non_eq} | GATE-FAILING={len(bad)}")
    print("missing:", missing)
    for d, cs in bad[:20]:
        print("  ", d, cs)
    if len(bad) > 20:
        print(f"   ... and {len(bad) - 20} more failing dates")
    return [d for d, _ in bad] + missing


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--heal", action="store_true")
    ap.add_argument("--show", type=str, default="")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--dates", type=str, default="")
    ap.add_argument("--engine", type=str, default="hybrid", choices=("hybrid", "ocr", "vlm"))
    ap.add_argument("--provider", type=str, default="ollama", choices=("ollama", "gemini", "openai", "openrouter"))
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--max-calls", type=int, default=20)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    budget = CallBudget(max_calls=a.max_calls)
    if a.show:
        res = json.loads((OUT / f"{a.show}.json").read_text(encoding="utf-8"))
        fs = check_result(res)
        for f in fs:
            print(f["tag"], "| got", f["got"], "| expected", f["exp"])
        print("GATE:", "PASS" if not gate_fails(fs) else "FAIL")
    elif a.heal:
        targets = a.dates.split(",") if a.dates else audit()
        done = {"healed": 0, "quarantined": 0, "error": 0, "budget_stop": 0}
        for d in [t.strip() for t in targets if t.strip()][: a.limit]:
            try:
                done[heal(d, model=a.model, provider=a.provider, engine=a.engine, budget=budget, force=a.force)] += 1
            except BudgetExceeded:
                print(f"[{d}] STOPPED: call budget exhausted (resume later)")
                done["budget_stop"] += 1
                break
            except Exception as e:
                print(f"[{d}] ERROR: {e}")
                done["error"] += 1
        print(f"summary: {done} | calls used: {budget.used}/{a.max_calls}")
    else:
        audit()
