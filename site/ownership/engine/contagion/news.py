"""Why did a share make a sharp move? The documents around each price shock, for the LLM that names the cause.

    python -m ownership.engine.contagion.news build --out test4
        -> test4/contagion/news/shock_items.jsonl.gz   every shock of ownership.engine.contagion.study with its documents and market facts
           test4/contagion/news/shock_queue.jsonl.gz   the shocks with at least one document (LLM work list, Kaggle)
           test4/contagion/news/build_report.txt
    python -m ownership.engine.contagion.news import --out test4 --runs <cause run folders / zips, oldest first>
        -> test4/contagion/shock_causes.csv           one row per shock: cause, news direction, consistent with the move,
                                                      document, date, quote checked in the document; shocks without any
                                                      document = cause none (no LLM call)

Documents of the shocked company published from 10 calendar days before the shock's first day to 5 days after it
(a communiqué often explains a fall afterwards), all on this machine:
  N  exchange bulletin notices ("Décisions et avis", "Avis des sociétés"; full text) linked to the share
  C  CMF bulletin pages (quarterly indicators, statements, press releases, AGM, dividends, capital increases, takeovers…):
     the table of contents of each bulletin (cmf/bulletin_index.csv) names the company and the page; the text around the
     company's name on that page (OCR-filled texts of cmf/text_best)
  F  exchange filings (title; text of the first pages when the PDF is on this machine: thresholds, significant
     operations, dividends, capital increases, takeovers, CMF communiqués)
  I  ilboursa headlines (2012 ->)
  J  JORT notices about the company (redacted like the link quotes)
  M  market facts from the price data: block trades on the shock days, ex-dates of corporate actions, suspect prints
The LLM gets one item per shock (contagion/news_run.py, CAUSE_GUIDE below) and names the cause with a quote that must be in
the document it cites.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import OrderedDict, defaultdict
from pathlib import Path

import pandas as pd

BEFORE, AFTER = 10, 5                      # calendar days around the shock's first day
MAX_CHARS = 9000                           # documents per item (the shock line comes on top)
DOC_CHARS = {"N": 1400, "C": 2200, "F": 1400, "J": 1000}
CAUSES = ["results", "dividend", "capital_operation", "ownership_change", "governance", "deal", "distress",
          "legal_regulatory", "rating", "trading", "none"]
CAUSE_TEXT = {
    "results": "earnings, activity indicators, revenue, financial statements, profit warning, outlook",
    "dividend": "dividend proposed / decided / cut / omitted",
    "capital_operation": "capital increase, rights or bonus issue, split, reduction, bond or share issue",
    "ownership_change": "takeover / buy-out offer, sale or purchase of a stake, threshold crossing, privatisation, "
                        "new reference shareholder, delisting / withdrawal offer",
    "governance": "change of chief executive / chair / board, AGM decisions other than dividend",
    "deal": "merger, acquisition, disposal of an activity or asset, contract, partnership, new project or licence",
    "distress": "losses, equity below half the capital, going-concern doubt, insolvency, restructuring, default",
    "legal_regulatory": "sanction, litigation, regulator or court decision, tax adjustment, trading suspension decided by "
                        "the regulator, change of market / segment",
    "rating": "credit rating change, or a broker's / analyst's buy or sell recommendation",
    "trading": "no news about the company itself, but a market fact explains the move: block trade, resumption after a "
               "suspension, ex-date of a corporate action, index change",
    "none": "none of the documents explains the move",
}

CAUSE_GUIDE = """You read the documents published around a sharp move of a share on the Tunis stock exchange and say what
caused the move, using ONLY these documents.

Causes (pick one):
""" + "\n".join(f"- {k}: {v}" for k, v in CAUSE_TEXT.items()) + """

Rules:
- A document explains the move only if it is about THIS company (not another company named on the same page) and was
  published before the move or during it. The move runs from its first day (day 0) over up to three trading days: a
  document dated day 0 to day +3 (a headline, a notice) appeared while the price was still moving and CAN be the cause.
  A document of day +4 or +5 counts only if it explains the move after the fact (e.g. a communiqué on the reasons).
- Routine documents with nothing new (a meeting notice, an unchanged rating, an indicator release without any figure
  change, the payment notice of a dividend already decided earlier) do not explain a move by themselves: say so with
  cause "none" unless the document brings new figures or a new decision.
- results: read the figures; news_direction = positive when revenue / earnings / net banking income rose clearly,
  negative when they fell.
- If several documents matter, take the one that most plausibly moved the price.
- news_direction is the direction of the news for the shareholders (positive / negative / mixed / neutral / unclear),
  independently of the price move.
- quote: copy, character for character, a short passage (10-200 characters) of the cited document that shows the cause
  (a figure line, a decision sentence, a headline). For cause none: doc and quote null.
- summary: one sentence in English, at most 25 words; no person names.
Answer with JSON only."""

CAUSE_SCHEMA = {
    "type": "object",
    "properties": {
        "cause": {"type": "string", "enum": CAUSES},
        "doc": {"type": ["string", "null"]},
        "quote": {"type": ["string", "null"]},
        "news_direction": {"type": "string", "enum": ["positive", "negative", "mixed", "neutral", "unclear"]},
        "summary": {"type": "string"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["cause", "doc", "quote", "news_direction", "summary", "confidence"],
}
CAUSE_TOOL = "shock_cause"


def fold(s: str) -> str:
    from ownership.collector.extract.run import fold as f
    return f(s)


def squeeze(text: str) -> str:
    """Layout text -> shorter: runs of spaces to 3, blank lines dropped."""
    out = []
    for line in str(text).splitlines():
        line = re.sub(r" {3,}", "   ", line.rstrip())
        body = line.replace(" ", "")
        if body and len(GARBLED.findall(body)) / len(body) > 0.3:
            continue                                  # Arabic in a font without a character map: unreadable bytes
        if line.strip():
            out.append(line)
    return "\n".join(out)


GARBLED = re.compile(r"[\x00-\x1f\x7f-\x9f\u0600-\u06ff\u202a-\u202e\ufe70-\ufeff\uf000-\uf8ff]")


PERSONAL_LINE = re.compile(r"(?i)adresse|t[ée]l[ée]phone|\bt[ée]l\b|\bfax\b|\bgsm\b|mobile|e-?mail|[ée]lectronique|"
                           r"\bcin\b|passeport|carte d.identit|\bn[ée]e? le\b|domicil|demeurant|r[ée]sidant")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def clean_personal(text: str) -> str:
    """No personal data in the documents sent to the model: lines with an address, phone, e-mail, ID card / passport
    or birth date dropped (insider declaration forms), then the redaction of the link quotes ([CIN], [adresse], [date])."""
    from ownership.collector.extract.run import redact_personal
    lines = [x for x in str(text).splitlines() if not PERSONAL_LINE.search(x)]
    return EMAIL.sub("[e-mail]", redact_personal("\n".join(lines)))


def day_diff(d: str, d0: str) -> int:
    return (pd.Timestamp(d[:10]) - pd.Timestamp(d0)).days


def load_shocks(out: Path) -> pd.DataFrame:
    res = out / "contagion"
    frames = []
    for name in ("shocks_down.csv", "shocks_up.csv"):
        frames.append(pd.read_csv(res / name, dtype={"security_id": str, "date": str}))
    s = pd.concat(frames, ignore_index=True)
    s["shock_id"] = s.kind.str.replace("price_", "") + ":" + s.security_id + ":" + s.date
    return s


class Sources:
    def __init__(self, out: Path):
        from ownership.collector.scrapers.bvmt_link import Resolver
        self.out = out
        b = out / "bvmt"
        self.res = Resolver(out)
        self._rcache: dict = {}
        nodes = pd.read_csv(out / "graph" / "nodes.csv", dtype=str, keep_default_na=False, low_memory=False,
                            usecols=["node_id", "name", "ticker"])
        self.name = dict(zip(nodes.node_id, nodes.name))
        self.ticker_of = dict(zip(nodes.node_id, nodes.ticker))
        # N: bulletin notices
        n = pd.read_csv(b / "bulletin_notices.csv", dtype=str, keep_default_na=False)
        self.notices = defaultdict(list)
        for r in n.itertuples():
            for sid in set(filter(None, r.linked_security_ids.split(";"))):
                self.notices[sid].append((r.first_date, r.id, r.type, r.title))
        self._notice_text: dict | None = None
        # C: CMF bulletin table of contents
        ci = pd.read_csv(out / "cmf" / "bulletin_index.csv", dtype=str, keep_default_na=False)
        self.cmf = defaultdict(list)
        for r in ci.itertuples():
            sid = r.security_id or self.resolve(r.entity)
            if sid:
                self.cmf[sid].append((r.bulletin_date, r.bulletin, r.event, r.section, r.entity, r.page))
        self.cmf_files = {}
        for folder in ("bulletin-officiel", "bulletin-officiel-zip"):
            d = out / "cmf" / "text_best" / folder
            if d.exists():
                for p in d.glob("*.txt.gz"):
                    self.cmf_files.setdefault(p.name[:-7].lower(), p)
        self._texts: OrderedDict = OrderedDict()
        # F: filings
        f = pd.read_csv(b / "filings_index.csv", dtype=str, keep_default_na=False)
        self.filings = defaultdict(list)
        for r in f.itertuples():
            sid = self.resolve(r.company)
            if sid:
                self.filings[sid].append((r.date, r.category, r.title, r.description, r.path))
        # I: ilboursa headlines
        self.heads = defaultdict(list)
        p = out / "ilboursa" / "news.csv"
        if p.exists():
            for r in pd.read_csv(p, dtype=str, keep_default_na=False).itertuples():
                sid = self.res.ticker.get(r.ticker.strip().upper())
                if sid:
                    self.heads[sid].append((r.published[:10], r.title))
        # J: JORT notices about the company
        self.jort = defaultdict(list)
        p = out / "jort" / "notice_matches.csv"
        if p.exists():
            m = pd.read_csv(p, dtype=str, keep_default_na=False, usecols=["notice_id", "published", "entity_id", "about"])
            for r in m[m.about == "1"].itertuples():
                self.jort[r.entity_id].append((r.published, r.notice_id))
        self._jort_text: dict | None = None
        # M: market facts
        ph = pd.read_csv(b / "prices_history_plus.csv", dtype={"security_id": str, "date": str},
                         usecols=["date", "security_id", "volume", "block_shares", "flag"], low_memory=False)
        ph = ph[(ph.block_shares.fillna(0) > 0) | (ph.flag.fillna("") != "")]
        self.blocks = {(r.security_id, r.date): (r.block_shares, r.volume, r.flag) for r in ph.itertuples()}
        af = pd.read_csv(b / "adjustment_factors.csv", dtype=str, keep_default_na=False)
        self.exdates = defaultdict(list)
        for r in af.itertuples():
            self.exdates[r.security_id].append((r.ex_date, r.kind, r.ratio, r.factor))

    def resolve(self, name: str) -> str:
        name = str(name or "").strip()
        if not name or len(name) > 160:
            return ""
        if name not in self._rcache:
            try:                                         # strict: "ATTIJARI SICAR" is not Attijari Bank
                sid = self.res.resolve_strict(name)[1] or ""
            except Exception:
                sid = ""
            self._rcache[name] = sid
        return self._rcache[name]

    # ---- texts
    def notice_text(self, nid: str) -> str:
        if self._notice_text is None:
            self._notice_text = {}
            with gzip.open(self.out / "bvmt" / "bulletin_notices.jsonl.gz", "rt", encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    self._notice_text[r["id"]] = r.get("text") or ""
        return self._notice_text.get(nid, "")

    def jort_text(self, nid: str) -> str:
        if self._jort_text is None:
            want = {x[1] for v in self.jort.values() for x in v}
            self._jort_text = {}
            p = self.out / "jort" / "selected.jsonl"
            if p.exists():
                with open(p, encoding="utf-8") as fh:
                    for line in fh:
                        r = json.loads(line)
                        if r["id"] in want:
                            self._jort_text[r["id"]] = r.get("text") or ""
        return self._jort_text.get(nid, "")

    def cmf_pages(self, bulletin: str) -> list[str] | None:
        k = bulletin.lower()
        if k in self._texts:
            self._texts.move_to_end(k)
            return self._texts[k]
        p = self.cmf_files.get(k)
        if p is None:
            return None
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
            pages = fh.read().split("\f")
        self._texts[k] = pages
        if len(self._texts) > 40:
            self._texts.popitem(last=False)
        return pages

    def cmf_excerpt(self, bulletin: str, entity: str, page: str, sid: str) -> str:
        pages = self.cmf_pages(bulletin)
        if not pages:
            return ""
        words = [w for w in re.findall(r"[a-z0-9]{3,}", fold(entity)) if w not in GENERIC]
        names = {fold(a) for a in self.res.alias.get(sid, ()) if len(a) >= 4}
        m = re.match(r"\d+", page or "")
        cand = range(len(pages))
        if m:
            p0 = int(m.group(0))
            cand = [p for p in range(p0 - 2, p0 + 6) if 0 <= p < len(pages)] + [p for p in range(2, len(pages))]
        best = None
        for p in cand:
            if listing_page(pages[p]):
                continue
            lines = pages[p].splitlines()
            for i, line in enumerate(lines):
                fl = fold(" ".join(lines[i:i + 2]))
                hit = (sum(w in fl for w in words) / len(words) >= 0.6) if words else False
                if hit or any(n in fold(line) for n in names if len(n) >= 6):
                    best = (p, i)
                    break
            if best:
                break
        if not best:
            return ""
        p, i = best
        lines = pages[p].splitlines()
        text = "\n".join(lines[max(0, i - 4):]) + ("\n" + pages[p + 1] if p + 1 < len(pages) else "")
        return clean_personal(squeeze(text))[:DOC_CHARS["C"]]

    def filing_text(self, path: str) -> str:
        """First pages of a filing: the local PDF, else its text extracted on cloudera-node (test4/filings_text/<folder>/
        <yyyy-mm>/<name>.txt.gz), else / also the OCR text of its scanned pages (test4/ocr_backfill/docs)."""
        if not path:
            return ""
        rel = path.split("bvmt/filings/", 1)[-1]
        t = ""
        p = self.out / "bvmt" / "filings" / rel
        if p.exists():
            try:
                import pymupdf
                with pymupdf.open(p) as doc:
                    t = "\n".join(doc[i].get_text() for i in range(min(2, len(doc))))
            except Exception:
                t = ""
        if len(re.findall(r"[A-Za-z]", t)) < 200:
            tp = self.out / "filings_text" / (rel.rsplit(".", 1)[0] + ".txt.gz")
            if tp.exists():
                with gzip.open(tp, "rt", encoding="utf-8", errors="replace") as fh:
                    t = fh.read(8000)
        if len(re.findall(r"[A-Za-z]", t)) < 200:
            doc = self.ocr_docs().get(rel)
            if doc:
                op = self.out / "ocr_backfill" / "docs" / doc[0] / f"{doc[1]}.txt.gz"
                if op.exists():
                    with gzip.open(op, "rt", encoding="utf-8", errors="replace") as fh:
                        t = fh.read(8000)
        return clean_personal(squeeze(t))[:DOC_CHARS["F"]]

    def ocr_docs(self) -> dict:
        if getattr(self, "_ocr", None) is None:
            self._ocr = {}
            p = self.out / "ocr_backfill" / "docs.csv"
            if p.exists():
                for r in pd.read_csv(p, dtype=str, keep_default_na=False).itertuples():
                    if r.source.startswith("filing") and "bvmt/filings/" in r.path:
                        self._ocr[r.path.split("bvmt/filings/", 1)[1]] = (r.source, r.doc)
        return self._ocr

    # ---- per shock
    def docs(self, sid: str, d0: str, trading_days: list[str]) -> list[dict]:
        lo = (pd.Timestamp(d0) - pd.Timedelta(days=BEFORE)).strftime("%Y-%m-%d")
        hi = (pd.Timestamp(d0) + pd.Timedelta(days=AFTER)).strftime("%Y-%m-%d")
        inwin = lambda d: bool(d) and lo <= d[:10] <= hi
        out = []
        for d, nid, typ, title in self.notices.get(sid, []):
            if inwin(d):
                t = clean_personal(squeeze(self.notice_text(nid)))[:DOC_CHARS["N"]]
                out.append({"src": "N", "date": d[:10], "kind": f"exchange notice ({typ})", "title": title[:160], "text": t})
        seen_c = set()
        for d, bul, ev, section, entity, page in self.cmf.get(sid, []):
            if inwin(d) and (bul, ev, entity) not in seen_c:
                seen_c.add((bul, ev, entity))
                t = self.cmf_excerpt(bul, entity, page, sid)
                out.append({"src": "C", "date": d[:10], "kind": f"CMF bulletin ({ev})", "title": section[:160], "text": t})
        for d, cat, title, desc, path in self.filings.get(sid, []):
            if inwin(d) and not stale_filing(title, d0):
                out.append({"src": "F", "date": d[:10], "kind": f"exchange filing ({cat})", "title": title[:200],
                            "text": self.filing_text(path)})
        for d, title in self.heads.get(sid, []):
            if inwin(d):
                out.append({"src": "I", "date": d[:10], "kind": "ilboursa headline", "title": title[:200], "text": ""})
        for d, nid in self.jort.get(sid, []):
            if inwin(d):
                out.append({"src": "J", "date": d[:10], "kind": "JORT notice", "title": "",
                            "text": clean_personal(squeeze(self.jort_text(nid)))[:DOC_CHARS["J"]]})
        # market facts on the shock days (first day + 2)
        for k, td in enumerate(trading_days):
            b = self.blocks.get((sid, td))
            if b and b[0] and b[0] == b[0] and float(b[0]) > 0:
                share = f" ({float(b[0]) / float(b[1]):.0%} of the day's volume)" if b[1] == b[1] and b[1] else ""
                out.append({"src": "M", "date": td, "kind": "market fact", "title": "",
                            "text": f"block trades on {td}: {int(float(b[0])):,} shares{share}"})
            if b and isinstance(b[2], str) and b[2]:
                out.append({"src": "M", "date": td, "kind": "market fact", "title": "",
                            "text": f"price row flagged '{b[2]}' on {td} (possible misprint in the bulletin)"})
        for ex, kind, ratio, factor in self.exdates.get(sid, []):
            if ex and trading_days and trading_days[0] <= ex <= trading_days[-1]:
                out.append({"src": "M", "date": ex, "kind": "market fact", "title": "",
                            "text": f"ex-date of a corporate action on {ex}: {kind.replace('_', ' ')}"
                                    + (f", ratio {ratio}" if ratio else "") + (f", price factor {factor}" if factor else "")})
        # one copy of the same text (a notice reprinted in the CMF bulletin and as a filing)
        uniq, keys, shingles = [], set(), set()
        for x in out:
            if PERSONAL_LINE.search(x["title"]):
                x["title"] = ""
        for x in sorted(out, key=lambda x: (x["date"], "MNCFJI".index(x["src"]))):
            k = fold((x["title"] + " " + x["text"])[:300])
            w = re.findall(r"[a-z]{3,}", fold(x["text"][:1500]))
            sh = {" ".join(w[i:i + 6]) for i in range(max(0, len(w) - 5))}
            if k in keys or (len(sh) >= 15 and len(sh & shingles) / len(sh) >= 0.8):
                continue                                  # same text printed again (CMF reprint, filing + notice)
            keys.add(k)
            shingles |= sh
            uniq.append(x)
        return uniq


def listing_page(page: str) -> bool:
    """Table of contents or a list of companies with addresses / page numbers: names it, says nothing about it.
    A contents line ends with a page number after a word ("CIMENT DE BIZERTE   22"); a figure row ends with a number
    after a number ("14%   5 336"), so it does not count."""
    head = fold(page[:4000])
    lines = [x for x in page.splitlines() if x.strip()]
    toc = sum(bool(re.search(r"[^\W\d_][\)»\-–]?\s{2,}\d{1,3}(?:\s*-\s*\d{1,3})?\s*$", x)) for x in lines)
    caps = sum(bool(re.match(r"\s*[-–•]\s+[^a-z]{6,}$", x)) for x in lines)    # "-   SMART TUNISIE" (contents list)
    return (caps >= 3 or "sommaire" in head or "liste indicative des societes" in head or head.count("annexe") >= 2
            or toc >= 4 or (len(lines) >= 10 and toc / len(lines) >= 0.25)
            or len(re.findall(r"(?i)\b(?:avenue|rue|boulevard|bp)\b", page)) >= 8)


def stale_filing(title: str, d0: str) -> bool:
    """A filing about a period long before the shock (old statements uploaded later: "au 31/12/2001" dated 2007)."""
    years = [int(y) for y in re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", title)]
    return bool(years) and max(years) < int(d0[:4]) - 1


GENERIC = {"societe", "tunisienne", "tunisie", "compagnie", "banque", "internationale", "generale", "les", "des", "and",
           "ago", "age", "sa", "s.a"}


def item_text(shock: dict, name: str, docs: list[dict]) -> tuple[str, list[dict]]:
    move = shock["move"]
    head = (f"[shock] {name} ({shock['security_id']}): share price {'DOWN' if move < 0 else 'UP'} on {shock['date']}, "
            f"{move:+.1%} beyond the market that day"
            + (f", {shock['move3']:+.1%} over three days" if shock.get("move3") == shock.get("move3") else "") + ".")
    parts, used, n = [head, "[documents] (day = calendar days from the move's first day; negative = before)"], [], 0
    budget = MAX_CHARS
    # closest documents first when the budget is short; shown by date
    order = sorted(range(len(docs)), key=lambda i: (abs(day_diff(docs[i]["date"], shock["date"])), "MCNFIJ".index(docs[i]["src"])))
    keep = []
    for i in order:
        d = docs[i]
        size = len(d["title"]) + len(d["text"]) + 80
        if size > budget:
            if budget > 300 and d["text"]:
                d = dict(d, text=d["text"][:budget - 200 - len(d["title"])])
                size = budget
            else:
                continue
        budget -= size
        keep.append(i)
    for i in sorted(keep, key=lambda i: (docs[i]["date"], "MNCFJI".index(docs[i]["src"]))):
        d = docs[i]
        n += 1
        did = f"D{n}"
        dd = day_diff(d["date"], shock["date"])
        parts.append(f"=== {did} | {d['date']} (day {dd:+d}) | {d['kind']}" + (f" | {d['title']}" if d["title"] else ""))
        if d["text"]:
            parts.append(d["text"])
        used.append(dict(d, id=did, day=dd))
    return "\n".join(parts), used


def build(out: Path) -> None:
    from ownership.engine.contagion.panel import Panel
    S = Sources(out)
    P = Panel(out)
    shocks = load_shocks(out)
    dest = out / "contagion" / "news"
    dest.mkdir(parents=True, exist_ok=True)
    items, queue = [], []
    for s in shocks.to_dict("records"):
        t = int(s["row"])
        tdays = list(P.dates[t:t + 3])
        docs = S.docs(s["security_id"], s["date"], tdays)
        name = S.name.get(s["security_id"]) or s["security_id"]
        text, used = item_text(s, name, docs)
        rec = {"id": s["shock_id"], "security_id": s["security_id"], "name": name, "date": s["date"], "kind": s["kind"],
               "move": s["move"], "move3": s["move3"], "n_docs": len(used),
               "n_text_docs": sum(d["src"] != "M" for d in used), "srcs": "".join(sorted({d["src"] for d in used})),
               "docs": used, "text": text}
        items.append(rec)
        if rec["n_text_docs"] or any(d["src"] == "M" for d in used):
            queue.append(rec)
    # newest first (better coverage), parts balanced by text length
    queue.sort(key=lambda r: r["date"], reverse=True)
    tot = [0, 0]
    for r in queue:
        k = 0 if tot[0] <= tot[1] else 1
        r["part"] = k
        tot[k] += len(r["text"])
    with gzip.open(dest / "shock_items.jsonl.gz", "wt", encoding="utf-8") as fh:
        for r in items:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with gzip.open(dest / "shock_queue.jsonl.gz", "wt", encoding="utf-8") as fh:
        for r in queue:
            fh.write(json.dumps({k: r[k] for k in ("id", "security_id", "name", "date", "kind", "move", "part", "text")},
                                ensure_ascii=False) + "\n")
    gs = Path("contagion/gold/shock_sample.jsonl")          # answer keys: development folder (cwd)
    if gs.exists():
        qt = {r["id"]: r["text"] for r in queue}
        diff = [g["id"] for g in map(json.loads, gs.read_text(encoding="utf-8").splitlines()) if qt.get(g["id"]) != g["text"]]
        if diff:
            print(f"WARNING: {len(diff)} hand-labelled shocks have another text now ({diff[:3]}...): check their labels "
                  f"(document numbers) and copy the new texts into contagion/gold/shock_sample.jsonl")
    it = pd.DataFrame([{k: r[k] for k in ("id", "date", "kind", "n_docs", "n_text_docs", "srcs")} for r in items])
    it["year"] = it.date.str[:4]
    lines = [f"{len(items)} shocks; with at least one document {int((it.n_docs > 0).sum())}, with a text document "
             f"{int((it.n_text_docs > 0).sum())}; queue {len(queue)} items, {sum(len(r['text']) for r in queue) / 1e6:.2f} M chars "
             f"(parts {tot[0] / 1e6:.2f} / {tot[1] / 1e6:.2f})",
             "documents by source: " + str({s: int(it.srcs.str.contains(s).sum()) for s in "NCFIJM"}),
             "share with a text document by year: " + str((it.n_text_docs > 0).groupby(it.year).mean().round(2).to_dict()),
             f"documents per shock (with any): median {it[it.n_docs > 0].n_docs.median():.0f}, max {it.n_docs.max()}"]
    (dest / "build_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ---------------------------------------------------------------- checks + import
QUOTE_MARKS = "\"'“”‘’«»„ "
ELLIPSIS = re.compile(r"\s*(?:\[\s*(?:\.\.\.|…)\s*\]|\(\s*(?:\.\.\.|…)\s*\)|\.\.\.+|…)\s*")


def quote_found(q: str, hay: str) -> bool:
    """Quote in the folded document text: as a whole, else (the model shortened it) every piece between "..." / "…" of
    at least 4 words, else every line of a quote copied from a table (each line of 3+ characters)."""
    from ownership.collector.extract.run import found
    q = q.strip().strip(QUOTE_MARKS).strip()
    if not q:
        return False
    if found(q, hay):
        return True
    parts = [x.strip().strip(QUOTE_MARKS).strip() for x in ELLIPSIS.split(q)]
    parts = [x for x in parts if len(x.split()) >= 4]
    if len(parts) >= 1 and ELLIPSIS.search(q) and all(found(x, hay) for x in parts):
        return True
    lines = [x.strip() for x in q.splitlines() if len(x.strip()) >= 3]
    return len(lines) >= 2 and all(found(x, hay) for x in lines)


def check_answer(ans: dict, item: dict) -> dict:
    """Deterministic checks on one answer: known cause, cited document exists, quote found in that document (fuzzy, folded);
    a cause other than none without a found quote is kept but flagged (verified = 0)."""
    a = dict(ans) if isinstance(ans, dict) else {}
    flags = []
    if a.get("cause") not in CAUSES:
        flags.append("bad_cause")
        a["cause"] = "none"
    docs = {d["id"]: d for d in item.get("docs", [])}
    m = re.match(r"\s*(D\d+)\b", str(a.get("doc") or ""))       # "D1 | 2024-10-07 (day -1) | ..." = D1
    a["doc"] = m.group(1) if m else a.get("doc")
    doc = docs.get(str(a.get("doc") or "").strip())
    if a["cause"] == "none":
        a["doc"], a["quote"] = None, None
    elif doc is None:
        flags.append("doc_unknown")
    else:
        q = str(a.get("quote") or "").strip()
        # an answer whose quote swallowed the rest of the JSON ('…par action.", "news_direction":"positive", …'): cut there
        glued = re.split(r'"\s*,\s*"(?:news_direction|summary|confidence|cause|doc|quote)"\s*:', q)
        if len(glued) > 1:
            q = glued[0].strip().strip('"').strip()
            a["quote"] = q
            flags.append("quote_cut_at_json")
        hay = fold(doc["title"] + "\n" + doc["text"])
        if not q:
            flags.append("no_quote")
        elif not quote_found(q, hay):
            flags.append("quote_not_found")
    if doc is not None and a["cause"] != "none":
        a["doc_src"], a["doc_date"], a["doc_day"], a["doc_kind"] = doc["src"], doc["date"], doc["day"], doc["kind"]
        if doc["day"] > AFTER:
            flags.append("doc_after_window")
    a["verified"] = int(a["cause"] == "none" or not [f for f in flags if f != "quote_cut_at_json"])
    a["flags"] = flags
    return a


DOC_HEAD = re.compile(r"^=== (D\d+) \| (\d{4}-\d{2}-\d{2}) \(day ([+-]\d+)\) \| ([^|\n]+?)(?: \| (.*))?$", re.M)


def parse_docs(text: str) -> list[dict]:
    """The documents of an item, read back from its text (queue items carry the text only)."""
    heads = list(DOC_HEAD.finditer(text))
    out = []
    for k, m in enumerate(heads):
        end = heads[k + 1].start() if k + 1 < len(heads) else len(text)
        kind = m.group(4).strip()
        src = "M" if kind == "market fact" else "I" if kind.startswith("ilboursa") else "J" if kind.startswith("JORT") else \
            "C" if kind.startswith("CMF") else "F" if kind.startswith("exchange filing") else "N"
        out.append({"id": m.group(1), "date": m.group(2), "day": int(m.group(3)), "kind": kind, "src": src,
                    "title": (m.group(5) or "").strip(), "text": text[m.end():end].strip()})
    return out


def score(gold: Path, sample: Path, runs: list[Path]) -> list[str]:
    """Answers on the hand-labelled shocks: cause (strict = the label, lenient = label or a defensible alternative),
    news found vs none, cited document, news direction, quote found in the cited document."""
    g = {r["id"]: r for r in map(json.loads, gold.read_text(encoding="utf-8").splitlines())}
    items = {r["id"]: r for r in map(json.loads, sample.read_text(encoding="utf-8").splitlines())}
    ans = read_runs(runs)
    n = strict = lenient = news_ok = 0
    doc_n = doc_ok = dir_n = dir_ok = q_n = q_ok = 0
    errs = []
    for i, gl in g.items():
        if i not in ans:
            continue
        a = check_answer(ans[i].get("answer") or {}, {"docs": parse_docs(items[i]["text"])})
        n += 1
        strict += a["cause"] == gl["cause"]
        lenient += a["cause"] in [gl["cause"]] + gl["alt"]
        news_ok += (a["cause"] == "none") == (gl["cause"] == "none")
        if gl["cause"] != "none" and a["cause"] not in ("none",):
            doc_n += 1
            doc_ok += a.get("doc") in gl["docs"]
        if gl["direction"] in ("positive", "negative") and a["cause"] != "none":
            dir_n += 1
            dir_ok += a.get("news_direction") == gl["direction"]
        if a["cause"] != "none":
            q_n += 1
            q_ok += a["verified"]
        if a["cause"] not in [gl["cause"]] + gl["alt"]:
            errs.append(f"  {i}: gold {gl['cause']} / model {a['cause']} ({a.get('doc')}: {str(a.get('summary'))[:90]})")
    pct = lambda a, b: f"{a}/{b} = {a / b:.0%}" if b else "-"
    return [f"hand-labelled shocks answered: {n} of {len(g)}",
            f"cause strict {pct(strict, n)}, lenient {pct(lenient, n)}; news vs none {pct(news_ok, n)}",
            f"cited document right (both found a cause) {pct(doc_ok, doc_n)}; news direction {pct(dir_ok, dir_n)}; "
            f"quote found in the document {pct(q_ok, q_n)}", "disagreements:"] + errs


def read_runs(paths: list[Path]) -> dict:
    """Answers per shock id from cause runs (folders with runs/part*/causes.jsonl or zips); the newest run wins."""
    import zipfile
    recs = {}
    for p in paths:
        lines = []
        if p.suffix == ".zip":
            with zipfile.ZipFile(p) as z:
                for n in z.namelist():
                    if n.endswith("causes.jsonl"):
                        lines += z.read(n).decode("utf-8").splitlines()
        else:
            for f in sorted(p.rglob("causes.jsonl")):
                lines += f.read_text(encoding="utf-8").splitlines()
        for line in lines:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not r.get("error"):
                recs[r["id"]] = r
    return recs


def import_causes(out: Path, runs: list[Path]) -> pd.DataFrame:
    dest = out / "contagion" / "news"
    items = [json.loads(line) for line in gzip.open(dest / "shock_items.jsonl.gz", "rt", encoding="utf-8")]
    ans = read_runs(runs)
    rows = []
    for it in items:
        base = {"shock_id": it["id"], "security_id": it["security_id"], "name": it["name"], "date": it["date"],
                "kind": it["kind"], "move": it["move"], "n_docs": it["n_docs"], "srcs": it["srcs"]}
        r = ans.get(it["id"])
        if r is None:
            src = "no_document" if not it["n_docs"] else "not_read"
            rows.append({**base, "cause": "none" if src == "no_document" else "", "source": src, "verified": int(src == "no_document")})
            continue
        a = check_answer(r.get("answer") or {}, it)
        rows.append({**base, "cause": a["cause"], "news_direction": a.get("news_direction"), "confidence": a.get("confidence"),
                     "doc": a.get("doc"), "doc_src": a.get("doc_src"), "doc_date": a.get("doc_date"),
                     "doc_day": a.get("doc_day"), "doc_kind": a.get("doc_kind"), "quote": a.get("quote"),
                     "summary": a.get("summary"), "source": "llm", "model": r.get("model"), "verified": a["verified"],
                     "flags": ";".join(a["flags"])})
    d = pd.DataFrame(rows)
    sign = d.kind.map({"price_down": "negative", "price_up": "positive"})
    d["consistent"] = (d.news_direction == sign).astype(int).where(d.news_direction.isin(["positive", "negative"]))
    d.to_csv(out / "contagion" / "shock_causes.csv", index=False)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "import", "score"])
    ap.add_argument("--out", default="test4")
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--gold", default="contagion/gold/shock_gold.jsonl")
    ap.add_argument("--sample", default="contagion/gold/shock_sample.jsonl")
    a = ap.parse_args()
    out = Path(a.out)
    if a.cmd == "score":
        lines = score(Path(a.gold), Path(a.sample), [Path(x) for x in a.runs])
        print("\n".join(lines))
        return
    if a.cmd == "build":
        build(out)
    else:
        d = import_causes(out, [Path(x) for x in a.runs])
        print(f"{len(d)} shocks -> {out / 'contagion' / 'shock_causes.csv'}")
        print(d.source.value_counts().to_dict())
        print(d[d.source == "llm"].cause.value_counts().to_dict())
        print("verified", d[d.source == "llm"].verified.mean().round(3) if (d.source == "llm").any() else "-")


if __name__ == "__main__":
    main()
