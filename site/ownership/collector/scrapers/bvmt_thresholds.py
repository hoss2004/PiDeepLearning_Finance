"""Threshold-crossing declarations (Déclarations de franchissement de seuil) -> ownership rows, no LLM.

    python -m ownership.collector.scrapers.bvmt_thresholds --out raw

Input: PDFs downloaded by `bvmt filings --categories 3329` (filings/franchissement_seuil/) + filings_index.csv
(listing date, company, description). Most declarations use the CMF form "ANNEXE 5 au règlement portant sur
l'appel public à l'épargne":
  1 déclarant · 2 société visée (+ number of shares) · 3 seuil(s) franchi(s), sens, date · holdings before /
  traded / after the crossing (directement / indirectement / de concert / TOTAL: shares and % of capital) ·
  concert parties table · objectives · 4 operation · 6 signataire (date, broker)

Outputs (<out>/bvmt/):
  threshold_declarations.csv  one row per declaration: declarant, target, thresholds, direction, crossing date,
                              shares/% before, traded, after (direct, indirect, concert, total), operation,
                              broker, listing date, file, parse_status (form | partial | free_text | text_only),
                              source (filing | bulletin), same_as (earlier row of the same declaration)
  threshold_concert.csv       concert parties: declaration file, party name, shares, % of capital
Declarations not in the form (older free-text letters) keep listing metadata + `text_only`; they are the
ones to send to the LLM later.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

NUM = r"(?:\d{1,3}(?:[  .]\d{3})*(?:,\d+)?|\d+(?:,\d+)?)"          # non-capturing: safe inside larger patterns
PCT = r"(\d+(?:[,.]\d+)?)\s*%"


def _int(s):
    s = re.sub(r"[  .]", "", s or "")
    return int(s) if s.isdigit() else ""


def _pct(s):
    return float(s.replace(",", ".")) if s else ""


def _text(path: Path) -> str:
    import pymupdf
    with pymupdf.open(path) as d:
        t = "\n".join(p.get_text("text", sort=True) for p in d)
    return "\n".join(" ".join(l.split()) for l in t.splitlines() if l.strip())


def _block(t: str, start: str, end: str) -> str:
    m = re.search(start + r"(.*?)(?=" + end + r"|\Z)", t, re.S | re.I)
    return m.group(1) if m else ""


def _holding_lines(block: str) -> dict:
    """'- directement 2 415 007 Actions ..., soit 10,06% du capital' (also 'du capital 1,96%')"""
    out = {}
    for key in ("directement", "indirectement", "de concert", "TOTAL"):
        m = re.search(rf"(?:^|\n)\s*[-♦▪]?\s*{key}\b(.*)", block, re.I)
        if not m:
            continue
        line = m.group(1)
        sh = re.match(rf"\s*({NUM})\s+actions", line, re.I)
        pc = re.search(PCT, line)
        k = {"directement": "direct", "indirectement": "indirect", "de concert": "concert", "TOTAL": "total"}[key]
        out[f"{k}_shares"] = _int(sh.group(1)) if sh else ""
        out[f"{k}_pct"] = _pct(pc.group(1)) if pc else ""
    return out


def parse_declaration(path: Path) -> tuple[dict, list[dict]]:
    return parse_text(_text(path), str(path))


def parse_text(t: str, file: str) -> tuple[dict, list[dict]]:
    row: dict = {"file": file, "parse_status": "text_only"}
    if not re.search(r"D[ÉE]CLARANT", t, re.I) or not re.search(r"SOCI[ÉE]T[ÉE] VIS[ÉE]E", t, re.I):
        row["text_start"] = " ".join(t.split())[:300]
        free = parse_free_text(t)
        if free:
            row.update(free)
            row["parse_status"] = "free_text"
        return row, []
    g = lambda rx: (lambda m: " ".join(m.group(1).split()).strip(" :.;") if m else "")(re.search(rx, t, re.I | re.S))
    sec = re.search(r"D[ÉE]CLARANT\s*\n([\s\S]*?)(?:SOCI[ÉE]T[ÉE] VIS[ÉE]E|$)", t, re.I)   # "I. DECLARANT" section
    gs = lambda rx: (lambda m: " ".join(m.group(1).split()).strip(" :.;-") if m else "")(re.search(rx, sec.group(1), re.I))
    label = r"(?:Nom\s*(?:&|et)\s*Pr[ée]nom|D[ée]nomination\s+sociale|Raison\s+sociale)\s*:\s*(.+?)\n"
    row["declarant"] = ((gs(label) if sec else "")
                        or g(r"Nom\s*(?:&|et)\s*Pr[ée]nom\s*:?\s*(.+?)\n(?![\s\S]{0,40}actions)") or g(r"D[ée]nomination\s+sociale\s*:?\s*(.+?)\n(?=[\s\S]*SOCI[ÉE]T[ÉE] VIS[ÉE]E)")
                        or g(r"D[ÉE]CLARANT\s*\n(?:.*?:)?\s*(.+?)\n"))
    row["declarant_address"] = g(r"Adresse\s*:?\s*(.+?)\n")
    row["target"] = g(r"VIS[ÉE]E PAR LA D[ÉE]CLARATION\s*\n.*?(?:D[ée]nomination|Raison) sociale\s*:?\s*(.+?)\n")
    row["target_shares"] = _int(g(rf"droits de vote existants\s*:?\s*\n?\s*({NUM})\s*actions")
                                or g(rf"Capital social\s*:?\s*{NUM}\s*(?:de\s+)?(?:dinars?|D\.?|DT)\s*,?\s*(?:r[ée]parti|divis[ée])\s+en\s*({NUM})\s*actions"))
    row["target_capital_tnd"] = _int(g(rf"Capital social\s*:?\s*({NUM})\s*(?:de\s+)?(?:dinars?|D\.?|DT)\b"))
    row["thresholds"] = g(r"Seuils?(?:\(s\))?\s*franchis?(?:\(s\))?\s*:?\s*(.+?)\n")
    row["direction"] = g(r"Sens du franchissement\s*:?\s*(.+?)\n")
    row["crossing_date"] = g(r"Date du franchissement du seuil\s*:?\s*(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})")
    for label, rx_start, rx_end in (("before", r"d[ée]tenus[^\n]*avant le franchissement", r"c[ée]d[ée]s|acquis|d[ée]tenus[^\n]*apr[èe]s"),
                                    ("traded", r"(?:c[ée]d[ée]s|acquis)[^\n]*franchissement", r"d[ée]tenus[^\n]*apr[èe]s"),
                                    ("after", r"d[ée]tenus[^\n]*apr[èe]s le franchissement", r"Actionnaires agissant|Objectifs|IV\s*[.-]|4\s*-")):
        h = _holding_lines(_block(t, rx_start, rx_end))
        if h and h.get("total_pct", "") == "":              # older forms: no TOTAL line -> sum of the parts
            parts = [h.get(f"{k}_pct") for k in ("direct", "indirect", "concert")]
            if any(isinstance(x, float) for x in parts):
                h["total_pct"] = round(sum(x for x in parts if isinstance(x, float)), 4)
                h["total_shares"] = sum(h.get(f"{k}_shares") or 0 for k in ("direct", "indirect", "concert")
                                        if isinstance(h.get(f"{k}_shares"), int)) or ""
        for k, v in h.items():
            row[f"{label}_{k}"] = v
    row["traded_side"] = ("sold" if re.search(r"c[ée]d[ée]s[^\n]{0,40}en franchissement", t, re.I) else
                          "bought" if re.search(r"acquis[^\n]{0,40}en franchissement", t, re.I) else "")
    if row.get("after_total_pct", "") == "" and isinstance(row.get("before_total_pct"), float) \
            and isinstance(row.get("traded_total_pct"), float) and row["traded_side"]:
        sign = -1 if row["traded_side"] == "sold" else 1    # older forms (2005..): no "after" section
        row["after_total_pct"] = round(row["before_total_pct"] + sign * row["traded_total_pct"], 4)
        if isinstance(row.get("before_total_shares"), int) and isinstance(row.get("traded_total_shares"), int):
            row["after_total_shares"] = row["before_total_shares"] + sign * row["traded_total_shares"]
        row["after_derived"] = 1
    row["objectives"] = g(r"Objectifs vis[ée]s[^:]*:\s*(.+?)(?:\n\d|\n4)")[:300]
    row["operation"] = g(r"OPERATION DONNANT LIEU A LA D[ÉE]CLARATION\s*:?\s*(.+?)\n")
    row["broker"] = g(r"par l.interm[ée]diaire en Bourse\s+(.+?)[.\n]")
    row["declared_on"] = g(r"communiqu[ée]e? [àa] la Bourse de Tunis,?\s*le\s+(.+?)\s+par")
    concert = []
    tbl = _block(t, r"(?:Actionnaires agissant d[ue] concert[^\n]*|TIERS AVEC QUI LE\s*D[ÉE]CLARANT\s*AGIT DE CONCERT[^\n]*"
                    r"|\nCONCERT(?: APRES TRANSACTION)?\s*:?)\n",
                 r"\n\s*(?:[IVX]+\s*[-–.]|\d\s*[-.]\s*OP|OP[ÉE]RATION DONNANT|Objectifs|Cette d[ée]claration)")
    for line in tbl.splitlines():
        # one or two parties per line (two-column tables: "A 1 258 712 8,150% B 990 000 6,410%")
        for m in re.finditer(rf"(\S.*?)\s+({NUM})\s+(\d+(?:[,.]\d+)?)\s*%", line):
            name = m.group(1).strip(" ,;:-")
            if name and len(re.findall(r"[A-Za-z]", name)) >= 2 and not re.match(r"(D[ée]nomination|Total|de vote|de droits|Nombre)", name, re.I):
                concert.append({"file": file, "party": name, "shares": _int(m.group(2)), "pct": _pct(m.group(3))})
    have = sum(row.get(k) not in ("", None) for k in ("declarant", "target", "thresholds", "direction", "after_total_pct"))
    row["parse_status"] = "form" if have == 5 else "partial"
    return row, concert


MONTHS = {"janvier": 1, "février": 2, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6, "juillet": 7,
          "août": 8, "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11, "décembre": 12, "decembre": 12}
FR_DATE = r"\d{1,2}(?:er)?\s+[a-zéû]+\s+\d{4}|\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}"


def iso_date(s: str) -> str:
    s = (s or "").strip().lower().replace("1er", "1")
    m = re.match(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})$", s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        y += 2000 if y < 100 else 0
        return f"{y:04d}-{mo:02d}-{d:02d}" if 1 <= mo <= 12 and 1 <= d <= 31 else ""
    m = re.match(r"(\d{1,2})\s+([a-zéû]+)\s+(\d{4})$", s)
    return f"{m.group(3)}-{MONTHS[m.group(2)]:02d}-{int(m.group(1)):02d}" if m and m.group(2) in MONTHS else ""


def parse_free_text(t: str) -> dict:
    """Announcement wording (2006-2016), e.g. "M. X, qui détenait directement 3 890 626 actions et droits de vote
    représentant 29,47% du capital de la société ADWYA, a déclaré avoir franchi à la hausse, le 18 février 2014,
    le seuil de 33,3% du capital suite à l'acquisition en bourse de 624 396 actions ..., représentant 4,73% ..."."""
    t = " ".join(t.split())
    m = re.search(r"(?:^|\.\s)([^.]{3,200}?),?\s+(?:qui\s+(?:ne\s+)?d[ée]tenait|a\s+d[ée]clar[ée])", t)
    if not m or not re.search(r"franchi", t, re.I):
        return {}
    r = {"declarant": m.group(1).strip(" ,"), "free_text": 1}
    # title glued to the declarant: "DECLARATION DE FRANCHISSEMENT ... DE [LA SOCIETE |l']ARAB INTERNATIONAL LEASE
    # La Banque Tuniso-Koweitienne (BTK)" -> target from the capitals after "DE", declarant = the rest
    tm = re.match(r"D[ÉE]CLARATION DE FRANCHISSEMENT\b[^a-zé]*?DROITS DE VOTE\s+(?:DE\s+(?:LA\s+SOCI[ÉE]T[ÉE]\s+|[Ll][’']\s*)?|D[’']\s*)"
                  r"((?:[A-Z0-9][A-Z0-9É&.\-’']*\s+)+?)(?=[A-Z][a-zé])(.+)$", r["declarant"])
    if tm:
        r["declarant"], title_target = tm.group(2).strip(" ,"), tm.group(1).strip()
    else:
        title_target = ""
    b = re.search(rf"d[ée]tenait\s+(?:(?:directement|indirectement|de concert)\s+(?:et\s+\w+\s+)?)?({NUM})\s+actions[^%]{{0,80}}?{PCT}", t, re.I)
    if b:
        r["before_total_shares"], r["before_total_pct"] = _int(b.group(1)), _pct(b.group(2))
    elif re.search(r"ne\s+d[ée]tenait\s+aucune", t, re.I):
        r["before_total_shares"], r["before_total_pct"] = 0, 0.0
    m = re.search(r"capital\s+(?:social\s+)?de\s+la\s+soci[ée]t[ée]\s+[«\"“]?\s*([^,»\"”]{2,80}?)\s*[»\"”]?\s*[,.]", t, re.I)
    r["target"] = m.group(1).strip() if m else title_target
    m = (re.search(r"franchi\s+(?:(?:directement|indirectement|de\s+concert)\s+(?:et\s+\w+\s+)?)?(?:[àa]\s+la\s+)?(hausse|baisse)", t, re.I)
         or re.search(r"FRANCHISSEMENTS? DE SEUILS? [AÀ] LA (HAUSSE|BAISSE)", t))          # title
    r["direction"] = m.group(1).capitalize() if m else ""
    m = re.search(rf"franchi[^,]*,\s*(?:en\s+date\s+du\s+|le\s+)({FR_DATE})", t, re.I)
    r["crossing_date"] = m.group(1) if m else ""
    m = re.search(r"seuils?\s+(?:de\s+|des\s+)?(?:\d/\d\s*\(\s*)?((?:\d+(?:[,.]\d+)?\s*%\s*(?:,|et)?\s*)+)", t, re.I)
    r["thresholds"] = m.group(1).strip(" ,") if m else ""                  # "le seuil des 2/3 (66,6%)" -> 66,6%
    m = re.search(rf"suite\s+[àa]\s+(?:l.|la\s+)?(acquisition|cession|vente|achat|souscription|attribution)[^%]{{0,60}}?de\s+({NUM})\s+actions[^%]{{0,80}}?{PCT}", t, re.I)
    if m:
        r["traded_side"] = "sold" if m.group(1).lower() in ("cession", "vente") else "bought"
        r["traded_total_shares"], r["traded_total_pct"] = _int(m.group(2)), _pct(m.group(3))
    elif m := re.search(rf"suite\s+[àa]\s+(?:l.|la\s+)?(acquisition|cession|vente|achat|souscription|attribution)[^%.]{{0,60}}?de\s+({NUM})\s+actions", t, re.I):
        r["traded_side"] = "sold" if m.group(1).lower() in ("cession", "vente") else "bought"   # shares, no %
        r["traded_total_shares"] = _int(m.group(2))
    m = re.search(rf"(?:d[ée]tient|d[ée]tenir)\s+(?:d[ée]sormais|ainsi|actuellement)?\s*(?:directement\s+)?({NUM})\s+actions[^%]{{0,80}}?{PCT}", t, re.I)
    if m:
        r["after_total_shares"], r["after_total_pct"] = _int(m.group(1)), _pct(m.group(2))
    elif isinstance(r.get("before_total_pct"), float) and isinstance(r.get("traded_total_pct"), float):
        sign = -1 if r.get("traded_side") == "sold" else 1
        r["after_total_pct"] = round(r["before_total_pct"] + sign * r["traded_total_pct"], 4)
        if isinstance(r.get("before_total_shares"), int) and isinstance(r.get("traded_total_shares"), int):
            r["after_total_shares"] = r["before_total_shares"] + sign * r["traded_total_shares"]
        r["after_derived"] = 1
    m = re.search(r"communiqu[ée]e?\s+[àa]\s+la\s+Bourse[^.]{0,20}?le\s+(" + FR_DATE + r")\s+par\s+([^,.]+)", t, re.I)
    if m:
        r["declared_on"], r["broker"] = m.group(1), m.group(2).strip()
    return r


TITLE_RX = re.compile(r"^D[ÉE]CLARATIONS? DE FRANCHISSEMENTS? DE SEUILS? (?:DE PARTICIPATION )?[AÀ] LA (?:HAUSSE|BAISSE)\s*"
                      r"(?P<on>SUR LES ACTIONS ET (?:LES )?DROITS DE VOTE\s+(?:DE\s+(?:LA\s+SOCI[ÉE]T[ÉE]\s+|LA\s+|[Ll][’']\s*)?|D[’']\s*))?")


def clean_declarant(r: dict):
    """Title glued in front of the declarant (all capitals, no case boundary): drop the title, then the target's
    words (target / filing-card company), then trailing clauses ("..., qui détient", "..., de nationalité")."""
    d = r.get("declarant") or ""
    m = TITLE_RX.match(d)
    if m:
        d = d[m.end():]
        if m.group("on"):
            words = d.split()
            known = {w.upper().strip("«»\"“”-–,") for x in (r.get("target"), r.get("listing_company"))
                     for w in re.findall(r"[\w’'&.-]+", x or "") if len(w) > 1}
            k = 0
            while k < len(words) - 1 and words[k].upper().strip("«»\"“”-–,") in known | {"SA", "S.A", "S.A."}:
                k += 1
            if k == 0 and not r.get("target"):
                k = 1                             # one-word target ("LA SOPAT ...") when nothing else is known
            if not r.get("target"):
                r["target"] = " ".join(words[:k])
            d = " ".join(words[k:])
    d = re.sub(r"^(?:L[’']actionnaire|Par courrier reçu le [^,]+,)\s*", "", d, flags=re.I)
    d = re.split(r",\s*(?:qui\s+d[ée]t|de\s+nationalit|agissant|soci[ée]t[ée] anonyme)|\s+d[ée]tenant\s", d)[0]
    r["declarant"] = d.strip(" ,.;:")
    t = re.split(r"\s+(?:suite\s+[àa]|et\s+ce\b|apr[èe]s\s+)|,", r.get("target") or "")[0]
    r["target"] = "" if re.match(r"apr[èe]s\b|suite\b", t, re.I) else t.strip(" ,.;:-")   # "après augmentation du capital"


DECL_FIELDS = ["listing_date", "listing_company", "listing_description", "declarant", "declarant_address", "target",
               "target_shares", "target_capital_tnd", "thresholds", "direction", "crossing_date", "traded_side",
               *[f"{w}_{k}_{u}" for w in ("before", "traded", "after") for k in ("direct", "indirect", "concert", "total")
                 for u in ("shares", "pct")],
               "after_derived", "operation", "broker", "declared_on", "objectives", "parse_status", "source",
               "crossing_date_iso", "same_as", "notice_id", "file", "url", "text_start"]


def _words(*xs) -> set:
    return {w for x in xs for w in re.findall(r"[a-z0-9]{4,}", (x or "").lower())} - {
        "societe", "tunisie", "tunisienne", "banque", "actions", "groupe", "holding", "international"}


def build(out: Path) -> dict:
    """filings (franchissement_seuil PDFs) + declarations printed in the daily bulletins (bulletin_notices)"""
    import gzip
    import json
    b = out / "bvmt"
    idx = {}
    if (b / "filings_index.csv").exists():
        with (b / "filings_index.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["category_id"] == "3329" and r["path"]:
                    idx[str(Path(r["path"]))] = r
    files = sorted((b / "filings" / "franchissement_seuil").rglob("*.pdf"))
    rows, conc = [], []
    for p in files:
        try:
            r, c = parse_declaration(p)
        except Exception as e:                                  # damaged PDF
            r, c = {"file": str(p), "parse_status": f"error: {type(e).__name__}"}, []
        meta = idx.get(str(p), {})
        r.update({"listing_date": meta.get("date", ""), "listing_company": meta.get("company", ""),
                  "listing_description": meta.get("description", ""), "url": meta.get("url", ""),
                  "source": "filing"})
        rows.append(r)
        conc += c
    nb = b / "bulletin_notices.jsonl.gz"
    if nb.exists():
        with gzip.open(nb, "rt", encoding="utf-8") as f:
            for line in f:
                n = json.loads(line)
                if not re.search(r"franchissement", n["title"] + " " + n["text"][:300], re.I):
                    continue
                r, c = parse_text(n["text"], n["first_file"])          # body only: the title is not a name
                if not r.get("target"):                                     # "... DROITS DE VOTE DE LA SOCIETE X"
                    m = re.search(r"(?:DROITS\s+DE\s+VOTE|ACTIONS)\s+(?:DE\s+LA\s+SOCI[ÉE]T[ÉE]\s+|DE\s+LA\s+|DE\s+L[’']|DE\s+|DU\s+)"
                                  r"(.{2,80})$", n["title"])
                    r["target"] = m.group(1).strip(" «»\"-–") if m else ""
                r.update({"listing_date": n["first_date"], "listing_description": n["title"][:300],
                          "source": "bulletin", "notice_id": n["id"]})
                rows.append(r)
                conc += [{**x, "notice_id": n["id"]} for x in c]
    for r in rows:
        clean_declarant(r)
    # same declaration in both sources (or printed twice): same crossing date + a shared name word
    seen: dict[str, list] = {}
    for i, r in enumerate(rows):
        r["crossing_date_iso"] = iso_date(r.get("crossing_date", ""))
        if not r["crossing_date_iso"]:
            continue
        wd, wt = _words(r.get("declarant")), _words(r.get("target"), r.get("listing_company"))
        for j, wd2, wt2 in seen.get(r["crossing_date_iso"], []):   # same declarant AND same (or unknown) target
            if wd & wd2 and (wt & wt2 or not wt or not wt2):
                r["same_as"] = rows[j].get("notice_id") or rows[j]["file"]
                break
        seen.setdefault(r["crossing_date_iso"], []).append((i, wd, wt))
    with (b / "threshold_declarations.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, DECL_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with (b / "threshold_concert.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["file", "notice_id", "party", "shares", "pct"], extrasaction="ignore")
        w.writeheader()
        w.writerows(conc)
    from collections import Counter
    st = Counter((r["source"], r["parse_status"]) for r in rows)
    dup = sum(bool(r.get("same_as")) for r in rows)
    print(f"  {len(rows)} declarations -> threshold_declarations.csv ({dict(st)}); {dup} repeat an earlier row "
          f"(same_as); {len(conc)} concert parties")
    return dict(Counter(r["parse_status"] for r in rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="raw")
    build(Path(ap.parse_args().out))


if __name__ == "__main__":
    main()
