"""Pages of company reports that state links -> LLM queue (same format as the JORT queue, one item per page group).

    python -m ownership.collector.extract.build_report_queue --out test4/llm_reports/report_queue.jsonl.gz \
        [--cmf test4/cmf/text_ef] [--filings test4/filings_text] [--ocr test4/ocr_backfill] [--stats]

Sources: CMF financial statements (cmf_text/etats-financiers, pdftotext -layout, 2010-2026: listed and unlisted companies making
public offerings) and exchange filings (annual statements, management reports, post-AGM reports, financial statements;
texts made on cloudera-node by ocr/remote_filings_extract.sh). Scanned pages (< 50 characters) are replaced by the OCR backfill
text of the same page when there is one. Fund statements (SICAV / FCP) are left out: fund portfolios are parsed by
scrapers/cmf_portfolios.py. Interim (half-year) statements are left out: their notes repeat the annual ones.

Pages kept (topic = first match):
  participations   note on equity holdings with a % column ("titres de participation", "immobilisations financières")
  consolidation    consolidation scope with control / interest % ("périmètre de consolidation")
  related_parties  related-party note, auditors' special report on regulated agreements (art. 200 / 475 CSC, art. 43 / 62)
  capital          shareholder structure ("répartition du capital", "structure du capital", "actionnariat")
  mandates         directors' mandates in other companies ("mandats exercés dans d'autres sociétés")
A run of kept pages becomes one item with the next page added (tables and lists go on over the page break); items of more than
MAX_CHARS are cut on page boundaries. The same page printed in several documents (CMF copy and exchange copy of one statement,
the same note in the annual and consolidated statements) is sent once (hash of its folded text).
Item: {id, doc, source, company_hint, kind, period, topics, pages, text, priority, part}; text starts with a header that names
the reporting company as written on its first page.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

MAX_CHARS = 12000
TOPICS = [
    ("consolidation", re.compile(r"perimetre de (?:la )?consolidation|pourcentage (?:de controle|d.interet)|% (?:de )?controle"
                                 r"|% d.interet|methode de consolidation|integration globale|mise en equivalence")),
    ("participations", re.compile(r"titres de participation|immobilisations financieres|portefeuille d.investissement"
                                  r"|participations (?:et|dans|detenues)|liste des filiales|filiales et participations")),
    ("related_parties", re.compile(r"parties? liees|conventions? (?:et operations )?(?:reglementees|visees)|rapport special"
                                   r"|articles? (?:200|475)\b|articles? (?:43|62) de la loi|operations? avec les (?:societes|parties)")),
    ("capital", re.compile(r"repartition du capital|structure du capital|actionnariat|repartition des droits de vote"
                           r"|principaux actionnaires|composition du capital")),
    ("mandates", re.compile(r"mandats? (?:d.administrateurs? )?(?:exerces|occupes|detenus)|autres mandats|fonctions exercees"
                            r"(?: par les administrateurs)? dans d.autres|administrateurs? dans d.autres societes")),
]
NEED_PCT = {"participations", "consolidation", "capital"}      # these pages are useful only with percentages / a table
FUND = re.compile(r"\bsicav\b|fonds commun de placement|\bfcpr?\b|valeur liquidative|societe d.investissement a capital variable")
# a share without "%" at the end of a row: "91,72" / "100,00" (comma decimal <= 100, not the tail of "26 157 144,574")
PCT_END = re.compile(r"(?<!\d )(?<![\d.,])(?:100|\d{1,2}),\d{1,3}\s*$")
AGREEMENT = re.compile(r"\bconventions? (?:de|d.|par|conclue|portant|signee|relative)|\bcontrats? (?:de|d.|conclu|signe)|\ba (?:conclu|loue|facture|"
                       r"accorde|consenti|souscrit|cede|acquis)\b|\bloue\b|\bpret\b|\bprets\b|\bavances?\b|\bgaranties?\b|\bcautions?\b"
                       r"|\bredevances?\b|compte courant|refactur|\blocation\b|sous-traitance|assistance technique|\bportage\b"
                       r"|\bretrocession\b|\bdepots?\b a terme|emprunts? obligataires? souscrits?")
COMPANYISH = re.compile(r"\b(?!TOTAL\b|DT\b|TND\b|KDT\b|MDT\b|EUR\b|USD\b|NET\b|BRUT\b)[A-Z][A-Z'&.-]{2,}\b"
                        r"|(?i:\bsoci[ée]t[ée]\b|\bst[ée]\b|\bsicar\b|\bsicaf\b|\bholding\b|\bbank\b|\bbanque\b|assurance"
                        r"|leasing|\bs\.?a\.?r?\.?l?\.?$)")
POS_PCT = re.compile(r"(?<![-(\d.,])(?:100|\d{1,2})(?:[,.]\d+)?\s?%")
RATE_ROW = re.compile(r"\bans?\b|\bannees?\b|\btaux\b|amortiss|duree|lineaire|degressif|\btva\b|\bimpot|interet|\btmm\b"
                      r"|variation|evolution|\bmois\b")
PRIORITY = {"participations": 0, "consolidation": 0, "capital": 0, "related_parties": 1, "mandates": 1}


def fold(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def page_key(text: str) -> str:
    return hashlib.sha1(re.sub(r"[^a-z0-9]", "", fold(text))[:4000].encode()).hexdigest()


class Seen:
    """Pages already sent. Same text (hash), or the same large numbers in another layout (the CMF and the exchange print
    the same statement as two PDFs; the post-AGM report reprints the auditors' special report): Jaccard >= 0.6 of the
    numbers with 5+ digits, when the page has at least 6 of them."""

    def __init__(self):
        self.keys, self.sigs, self.by_num = set(), [], {}

    @staticmethod
    def numbers(text: str) -> frozenset:
        return frozenset(n for n in (re.sub(r"[ .,]", "", x) for x in re.findall(r"\d{1,3}(?:[ .]\d{3})+(?:,\d+)?|\d{5,}", text))
                         if len(n) >= 5)

    def dup(self, text: str) -> bool:
        if page_key(text) in self.keys:
            return True
        sig = self.numbers(text)
        if len(sig) < 6:
            return False
        cand = Counter(j for n in sig for j in self.by_num.get(n, ()))
        return any(c / len(sig | self.sigs[j]) >= 0.6 for j, c in cand.most_common(5))

    def add(self, text: str) -> None:
        self.keys.add(page_key(text))
        sig = self.numbers(text)
        if len(sig) >= 6:
            self.sigs.append(sig)
            for n in sig:
                self.by_num.setdefault(n, []).append(len(self.sigs) - 1)


def period_of(name: str, head: str) -> str:
    n = name.lower()
    m = re.search(r"(?<!\d)(31|30)[._-]?(12|06|09|03)[._-]?(20\d\d|\d\d)(?!\d)", n)
    if m:
        y = m.group(3)
        return f"{'20' + y if len(y) == 2 else y}-{m.group(2)}-{m.group(1)}"
    m = re.search(r"(?:au|arretes? au|clos le|exercice clos au)\s+(31|30)\s+(decembre|juin)\s+(20\d\d|19\d\d)", fold(head))
    if m:
        return f"{m.group(3)}-{'12' if m.group(2) == 'decembre' else '06'}-{m.group(1)}"
    m = re.search(r"\b(20[0-2]\d|19\d\d)\b", fold(head))
    return f"{m.group(1)}" if m else ""


def kind_of(name: str, head: str, category: str = "") -> str:
    n, h = name.lower(), fold(head)
    if category == "rapport_annuel_gestion":
        return "management_report"
    if category == "post_assemblee":
        return "post_agm"
    m = re.search(r"_ef([cdi])", n)
    if m:
        if m.group(1) != "i" and re.search(r"_ef[cd]_?(?:3[01][-_.]?(?:0[369])|30[-_.]?06)", n):
            return "interim"                          # sah_efc300624 = half-year consolidated
        return {"c": "consolidated", "d": "annual", "i": "interim"}[m.group(1)]
    if re.search(r"semestriel|intermediaire|30 juin|30/06|300[0-9]{3}|30[-_.]06", n + " " + h[:1500]):
        return "interim"
    if re.search(r"consolid", n + " " + h[:1500]):
        return "consolidated"
    return "annual"


def company_hint(name: str) -> str:
    n = re.sub(r"\.txt\.gz$", "", name)
    n = re.sub(r"(?i)^ef[cdi]?_(?:20|19)\d\d_", "", n)           # "efd_2025_cil" -> "cil"
    n = re.split(r"(?i)_ef[cdi]|_ef_|[-_]annuel|[-_]\d{1,2}[-_.]\d{2}[-_.]\d{2,4}|_\d{6,8}\b|-[0-9a-f]{8}$", n)[0]
    return re.sub(r"[_]+", " ", n).strip().upper()


def first_name_lines(pages: list[str]) -> str:
    """The first non-empty lines of the document (company name, title, period) for the item header."""
    lines = [ln.strip() for ln in "\n".join(pages[:2]).splitlines() if len(ln.strip()) > 2]
    return " | ".join(lines[:6])[:400]


def select(pages: list[str], kind: str = "") -> list[tuple[int, str, bool]]:
    """(page index, topic, add the next page): the next page is added when the section starts in the lower part of the page."""
    out = []
    for i, p in enumerate(pages):
        f = fold(p)
        if len(f.strip()) < 200:
            continue
        # table rows naming something with a percentage: "SOSTEM  ...  14 674 942  91,72" / "LAND'OR MAROC  9 000 000 MAD  100%";
        # not rate / duration tables ("Logiciels  3 ans  33%", "taux d'amortissement")
        pct_rows = sum(1 for ln in f.splitlines()
                       if re.search(r"[a-z]{3}", ln) and not RATE_ROW.search(ln)
                       and (re.search(r"\d\s?%", ln) or PCT_END.search(ln)))
        # equity-holding rows: the label looks like a company (all-capital name or company word), share > 0, not a change
        hold_rows = sum(1 for ln in p.splitlines() if COMPANYISH.search(ln) and not RATE_ROW.search(fold(ln))
                        and (POS_PCT.search(ln) or (PCT_END.search(ln) and not re.search(r"(?<!\d)0,0+\s*$", ln))))
        for topic, rx in TOPICS:
            m = rx.search(f)
            if not m:
                continue
            if topic == "related_parties" and (kind == "post_agm" or len(AGREEMENT.findall(f)) < 2):
                continue                              # post-AGM: resolutions only cite "le rapport spécial"
            if topic in ("participations", "related_parties") and kind == "consolidated":
                continue                              # consolidated: scope says the holdings; related parties = annual note                              # the consolidation scope says the same with control / interest %
            if topic in NEED_PCT and pct_rows < 3 or topic == "participations" and hold_rows < 3:
                continue
            out.append((i, topic, m.start() > 0.55 * len(f)))
            break
    return out


def items_for(doc: str, source: str, name: str, pages: list[str], kind: str, period: str, seen: "Seen",
              company: str) -> list[dict]:
    picked = select(pages, kind)
    if not picked:
        return []
    sel = {i: t for i, t, _ in picked}
    keep = sorted(set(sel) | {i + 1 for i, _, nxt in picked if nxt and i + 1 < len(pages)})
    head = first_name_lines(pages)
    groups, cur = [], []
    for i in keep:
        if cur and (i != cur[-1] + 1 or sum(len(pages[j]) for j in cur) + len(pages[i]) > MAX_CHARS):
            groups.append(cur)
            cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        g = [i for i in g if not seen.dup(pages[i])]
        if not any(i in sel for i in g):
            continue
        for i in g:
            seen.add(pages[i])
        topics = sorted({sel[i] for i in g if i in sel}, key=lambda t: PRIORITY[t])
        hdr = (f"[document: {company} | {kind.replace('_', ' ')} | period {period or '?'} | pages {g[0] + 1}-{g[-1] + 1}]\n"
               f"[first lines of the document: {head}]\n")
        text = hdr + "\n".join(f"<!-- page {i + 1} -->\n{pages[i].rstrip()}" for i in g)
        out.append({"id": f"{doc}#p{g[0] + 1}", "doc": doc, "source": source, "file": name, "company_hint": company,
                    "kind": kind, "period": period, "year": int(period[:4]) if period[:4].isdigit() else None,
                    "topics": topics, "pages": [i + 1 for i in g], "text": text, "priority": PRIORITY[topics[0]]})
    return out


def ocr_pages(ocr_dir: Path) -> dict[str, list[str]]:
    """Original PDF path -> OCR pages (\\f-separated; empty where the page had a text layer)."""
    out = {}
    dc = ocr_dir / "docs.csv"
    if not dc.exists():
        return out
    for r in csv.DictReader(open(dc, encoding="utf-8")):
        f = ocr_dir / "docs" / r["source"] / f"{r['doc']}.txt.gz"
        if f.exists():
            out[r["path"]] = f
    return out


def merge_ocr(pages: list[str], ocr_file: Path | None) -> list[str]:
    if not ocr_file:
        return pages
    o = gzip.open(ocr_file, "rt", encoding="utf-8", errors="replace").read().split("\f")
    return [o[i] if len("".join(p.split())) < 50 and i < len(o) and o[i].strip() else p for i, p in enumerate(pages)] + \
        o[len(pages):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmf", default="test4/cmf/text_ef")
    ap.add_argument("--filings", default="test4/filings_text", help="<folder>/<yyyy-mm>/<name>.txt.gz from cloudera-node")
    ap.add_argument("--index", default="test4/bvmt/filings_index.csv")
    ap.add_argument("--ocr", default="test4/ocr_backfill")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kinds", default="annual,consolidated,management_report,post_agm")
    ap.add_argument("--folders", default="etats_financiers_annuels,rapport_annuel_gestion,post_assemblee,etats_financiers",
                    help="filing folders read (the first pages of other folders, extracted for the shock causes on "
                         "2026-11-15, are not report pages)")
    a = ap.parse_args()
    kinds = set(a.kinds.split(","))
    ocr = ocr_pages(Path(a.ocr))
    seen, items, stats = Seen(), [], Counter()
    docs = []                                         # (doc id, source, name, text file, original pdf path, category, company)
    for f in sorted(Path(a.cmf).glob("*.txt.gz")):
        docs.append((f"CMF:{f.name[:-7]}", "cmf_statement", f.name, f,
                     f"/home/yoyo/CMF/cmf_documents/etats-financiers/{f.name[:-7]}.pdf", "", company_hint(f.name)))
    idx = {}
    if Path(a.index).exists():
        for r in csv.DictReader(open(a.index, encoding="utf-8")):
            if r.get("path"):
                idx[r["path"].split("/bvmt/filings/", 1)[-1][:-4]] = r
    fdir = Path(a.filings)
    folders = set(a.folders.split(","))
    for f in sorted(fdir.rglob("*.txt.gz")) if fdir.exists() else []:
        rel = str(f.relative_to(fdir))[:-7]
        if rel.split("/")[0] not in folders:
            continue
        r = idx.get(rel, {})
        docs.append((f"BVMT:{rel}", "bvmt_filing", f.name, f, f"/home/yoyo/B/bourse_test4/bvmt/filings/{rel}.pdf",
                     rel.split("/")[0], (r.get("company") or company_hint(f.name)).upper()))
    # annual before consolidated, CMF before exchange copies: the first copy of a page is the one sent
    for doc, source, name, f, pdf, cat, comp in docs:
        pages = gzip.open(f, "rt", encoding="utf-8", errors="replace").read().split("\f")
        pages = merge_ocr(pages, ocr.get(pdf))
        head = "\n".join(pages[:2])
        title = " ".join(ln.strip() for ln in head.splitlines() if ln.strip())[:700]
        if (FUND.search(fold(name)) or FUND.search(fold(title))) and not re.search(r"(?i)sicar|sicaf", title + name):
            stats["skip_fund"] += 1
            continue
        kind = kind_of(name, head, cat)
        if kind not in kinds:
            stats[f"skip_{kind}"] += 1
            continue
        its = items_for(doc, source, name, pages, kind, period_of(name, head), seen, comp)
        stats[f"docs_{source}"] += 1
        stats[f"docs_with_items_{source}"] += bool(its)
        items += its
    items.sort(key=lambda q: (q["priority"], -(q["year"] or 0), q["id"]))
    size = [0, 0]
    for q in items:
        k = 0 if size[0] <= size[1] else 1
        q["part"] = k
        size[k] += len(q["text"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(a.out, "wt", encoding="utf-8") as fh:
        fh.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in items)
    tc = Counter(t for q in items for t in q["topics"])
    print(dict(stats))
    print(f"{len(items):,} items, {sum(len(q['text']) for q in items):,} characters ({size[0]:,} / {size[1]:,} per part); "
          f"topics {dict(tc)}; kinds {dict(Counter(q['kind'] for q in items))} -> {a.out}")


if __name__ == "__main__":
    main()
