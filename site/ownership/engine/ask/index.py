"""Full-text index of the documents behind the graph -> <out>/ask/docs.sqlite (SQLite FTS5: free, built into Python,
no server). Keyword search (BM25 ranking, accents ignored) with filters on company names, years and source.

Indexed (the texts the extraction and the shock causes used, not every raw file: the disk is small):
  JORT notices about the companies of the data (jort/selected.jsonl, personal details redacted as in the LLM tables),
  annual-report / statement pages sent to the LLM (llm_reports/report_queue.jsonl.gz), exchange bulletin notices
  (bvmt/bulletin_notices.jsonl.gz), exchange notices (bvmt/notices.csv), ilboursa headlines (ilboursa/news.csv),
  CMF bulletin pages and filing first pages gathered around price shocks (contagion/news/shock_items.jsonl.gz).

    python -m ownership.engine.ask index --out test4
"""
from __future__ import annotations

import ast
import csv
import gzip
import hashlib
import json
import re
import sqlite3
import sys
from pathlib import Path

from ownership.engine.ask.store import fold

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))      # Windows : un long C fait 32 bits
STOP = set("""a au aux avec ce ces dans de des du en et est il la le les leur mais ou par pas pour qui que quoi
sa se ses son sur un une the of and or to in on for by with is are was were what who which when how why did does do
from at as it its this that be has have had about all any qui quel quelle quels quelles est-ce lui elle""".split())


def _open(p: Path):
    return gzip.open(p, "rt", encoding="utf-8") if p.suffix == ".gz" else open(p, encoding="utf-8")


def _list(v):
    if isinstance(v, list):
        return v
    try:
        return ast.literal_eval(v) if v else []
    except (ValueError, SyntaxError):
        return []


def documents(out: Path):
    """(doc_id, source, date, title, company, text, link, label) for every indexed document."""
    from ownership.engine.ask.provisional import redact_contacts as redact_personal     # + phone / fax / e-mail
    from ownership.collector.extract.build_queue import DORMANT
    p = out / "jort" / "selected.jsonl"
    if p.exists():
        with _open(p) as f:
            for line in f:
                d = json.loads(line)
                if "dormant_accounts" in (d.get("events") or []) or DORMANT.search(d.get("text", "")):
                    continue                     # lists of dormant-account holders (private persons): never indexed
                comp = " | ".join({m.get("entity_name", "") for m in _list(d.get("matches")) if isinstance(m, dict)})
                yield (d["id"], "Official Gazette (JORT) notice", d.get("published", ""), d.get("title", ""), comp,
                       redact_personal(d.get("text", "")), d.get("pdf_page_url") or d.get("notice_url", ""),
                       f"JORT issue {d.get('year')}-{d.get('issue')}, notice {d.get('ref')}")
    p = out / "llm_reports" / "report_queue.jsonl.gz"
    if p.exists():
        from ownership.engine.guide import evidence
        with _open(p) as f:
            for line in f:
                d = json.loads(line)
                label, _ = evidence("", d["doc"], out)
                yield (d["id"], "annual report / financial statements page", str(d.get("period", "")),
                       f"{d.get('company_hint', '')} {d.get('kind', '')} {', '.join(d.get('topics', []))}",
                       d.get("company_hint", ""), redact_personal(d.get("text", "")), "",
                       f"{label}, page {'-'.join(map(str, d.get('pages', [])[:1] + d.get('pages', [])[-1:]))}")
    p = out / "bvmt" / "bulletin_notices.jsonl.gz"
    if p.exists():
        with _open(p) as f:
            for line in f:
                d = json.loads(line)
                yield ("BN:" + d["id"], "exchange daily bulletin notice", d.get("first_date", ""), d.get("title", ""),
                       " | ".join(filter(None, [str(d.get("companies") or ""), str(d.get("mnemonics") or "")])),
                       redact_personal(d.get("text", "")), d.get("first_file", ""),
                       f"exchange bulletin of {d.get('first_date', '')} ({d.get('type', '')})")
    p = out / "bvmt" / "notices.csv"
    if p.exists():
        for d in csv.DictReader(open(p, encoding="utf-8")):
            text = "\n".join(filter(None, [d.get("description", ""), d.get("text", ""), d.get("body", "")]))
            yield ("EN:" + hashlib.sha1((d["node_url"] + d["title"]).encode()).hexdigest()[:12], "exchange notice",
                   d.get("date", ""), d.get("title", ""), d.get("company", ""), redact_personal(text), d.get("node_url", ""),
                   f"exchange notice of {d.get('date', '')}")
    p = out / "ilboursa" / "news.csv"
    if p.exists():
        for d in csv.DictReader(open(p, encoding="utf-8")):
            yield ("IL:" + hashlib.sha1(d["url"].encode()).hexdigest()[:12], "news headline (ilboursa)",
                   (d.get("published") or "")[:10], d.get("title", ""), d.get("ticker", ""), d.get("title", ""),
                   d.get("url", ""), f"ilboursa headline of {(d.get('published') or '')[:10]}")
    p = out / "contagion" / "news" / "shock_items.jsonl.gz"
    if p.exists():
        seen = set()
        kind = {"C": "CMF bulletin page", "F": "company filing (first pages)"}
        with _open(p) as f:
            for line in f:
                d = json.loads(line)
                for x in d.get("docs", []):
                    if x.get("src") not in kind or not x.get("text"):
                        continue
                    h = hashlib.sha1((x.get("title", "") + x["text"][:300]).encode()).hexdigest()[:16]
                    if h in seen:
                        continue
                    seen.add(h)
                    yield ("SD:" + h, kind[x["src"]], x.get("date", ""), x.get("title", "") or x.get("kind", ""),
                           d.get("name", ""), x["text"], "", f"{kind[x['src']]} of {x.get('date', '')}: {x.get('title', '')}"[:160])


def build(out: Path) -> Path:
    dest = out / "ask" / "docs.sqlite"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    con.execute("""create virtual table docs using fts5(title, company, text, doc_id UNINDEXED, source UNINDEXED,
                   date UNINDEXED, link UNINDEXED, label UNINDEXED, tokenize="unicode61 remove_diacritics 2")""")
    n, batch = {}, []
    for doc_id, source, date, title, comp, text, link, label in documents(out):
        batch.append((title, comp, text, doc_id, source, date, link, label))
        n[source] = n.get(source, 0) + 1
        if len(batch) >= 2000:
            con.executemany("insert into docs values (?,?,?,?,?,?,?,?)", batch)
            batch = []
    con.executemany("insert into docs values (?,?,?,?,?,?,?,?)", batch)
    con.execute("insert into docs(docs) values ('optimize')")
    con.commit()
    con.close()
    tmp.replace(dest)
    for s, k in n.items():
        print(f"{k:8,} {s}")
    print(f"-> {dest} ({dest.stat().st_size / 1e6:.0f} MB)")
    return dest


def _terms(q: str) -> list[str]:
    return [w for w in fold(q).split() if w not in STOP and len(w) > 1]


def _phrase(s: str) -> str:
    return '"' + fold(s).replace('"', "") + '"'


def search(db: Path, query: str = "", names: list[str] | None = None, year_from: int | None = None,
           year_to: int | None = None, source: str | None = None, k: int = 8) -> list[dict]:
    """Best passages: every query word (then any word if nothing matches), only documents naming the company when
    `names` is given; BM25 ranking (title and company columns weigh more)."""
    if not Path(db).exists():
        return []
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    words = _terms(query)
    comp = "{title company text} : (" + " OR ".join(_phrase(n) for n in names if fold(n)) + ")" if names else ""
    where, args = [], []
    if year_from:
        where.append("date >= ?")
        args.append(str(year_from))
    if year_to:
        where.append("date < ?")
        args.append(str(int(year_to) + 1))
    if source:
        where.append("source like ?")
        args.append(f"%{source}%")
    rows = []
    for joiner in (" AND ", " OR "):
        q = joiner.join(f'"{w}"*' if len(w) >= 5 else f'"{w}"' for w in words)
        m = " AND ".join(x for x in (comp, f"({q})" if q else "") if x)
        if not m:
            break
        sql = ("select doc_id, source, date, label, link, title, snippet(docs, 2, '[', ']', ' … ', 40), text, "
               "bm25(docs, 3.0, 2.0, 1.0) from docs where docs match ? " + "".join(" and " + w for w in where) +
               " order by bm25(docs, 3.0, 2.0, 1.0) limit ?")
        try:
            rows = con.execute(sql, [m, *args, k]).fetchall()
        except sqlite3.OperationalError:
            rows = []
        if rows or len(words) < 2:
            break
    con.close()
    seen, keep = set(), []
    for r in rows:                                     # the same page gathered twice (shock documents) -> once
        key = (r[2], re.sub(r"\W+", "", r[6])[:200])
        if key not in seen:
            seen.add(key)
            keep.append(r)
    rows = keep
    return [{"doc_id": r[0], "source": r[1], "date": r[2], "doc": r[3], "link": r[4], "title": r[5],
             "snippet": re.sub(r"\s+", " ", r[6]), "text": r[7]} for r in rows]
