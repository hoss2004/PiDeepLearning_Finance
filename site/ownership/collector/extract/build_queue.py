"""The work list for the full LLM run over the JORT notices about BVMT-related companies (test4/jort/selected.jsonl).

    python -m ownership.collector.extract.build_queue --selected test4/jort/selected.jsonl --out test4/llm_full/jort_queue.jsonl.gz

Kept fields: id, year, ref, published, text (what ownership.collector.extract.schema.notice_prompt uses) + priority, events, part.
Dropped:
  - lists of dormant bank accounts (private persons; Finance Act 2025 art. 43): tag `dormant_accounts` or the wording
    ("comptes inactifs / dormants", "titulaires des comptes", "avoirs non réclamés")
  - "Bilans et comptes financiers" (reference ending BCFA<n>): balance sheets printed in the JORT, numbers not links
    (a later financial-data step can read them)
Long notices: text over --chunk characters is cut into overlapping pieces (`<id>#k`), each read on its own (the model
sees 12,000 characters at most); pieces 2.. start with the notice's first 600 characters (who the notice is about).
Order = value for the graph first (a Kaggle session stops after ~11 h, the run resumes where it stopped): share transfers,
mergers, capital increases / reductions, incorporations, business sales, insolvency, dissolution, then appointments /
auditors, then the rest (mostly meeting notices); within a level, notices about LISTED companies first, then newest first.
`part` = 0 / 1 (alternating in that order) -> one Ollama server per T4, each takes one part.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import re
from pathlib import Path

DORMANT = re.compile(r"comptes?\s+(?:inactifs?|dormants?|en\s+d[ée]sh[ée]rence)|avoirs?\s+(?:non\s+r[ée]clam|en\s+d[ée]sh)"
                     r"|titulaires\s+des\s+comptes", re.I)
BALANCE = re.compile(r"BILANS?\s+ET\s+COMPTES\s+FINANCIERS|ACTIF\s+DU\s+BILAN", re.I)
LEVELS = [
    {"share_transfer", "merger", "capital_increase", "capital_reduction", "constitution", "business_sale", "insolvency",
     "transformation"},
    {"dissolution", "appointment", "auditor", "name_change"},
]


def priority(events: list) -> int:
    ev = set(events or [])
    for i, s in enumerate(LEVELS):
        if ev & s:
            return i
    return len(LEVELS)


def chunks(text: str, size: int, overlap: int = 1000) -> list[str]:
    if len(text) <= size:
        return [text]
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):                      # cut at a paragraph / line end when one is near
            cut = max(text.rfind("\n\n", start + size // 2, end), text.rfind("\n", start + size // 2, end))
            end = cut if cut > 0 else end
        out.append(text[start:end])
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return out


def listed(rec: dict) -> bool:
    return any(isinstance(m, dict) and m.get("entity_kind") == "listed" for m in rec.get("matches") or [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selected", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=12000)
    a = ap.parse_args()
    rows, dropped, n_id = [], collections.Counter(), collections.Counter()
    for line in open(a.selected, encoding="utf-8"):
        d = json.loads(line)
        n_id[d["id"]] += 1                 # 8 pairs of different notices share one JORT reference (split of the issue):
        if n_id[d["id"]] > 1:              # the run keeps one result per id -> the second one gets "~2"
            d["id"] = f"{d['id']}~{n_id[d['id']]}"
        ref = d.get("ref") or d["id"]
        if "dormant_accounts" in (d.get("events") or []) or DORMANT.search(d["text"]):
            dropped["dormant_accounts"] += 1
            continue
        if re.search(r"BCFA\d?$", ref) or re.search(r"BCFA\d?$", d["id"]) or BALANCE.search(d["text"][:400]):
            dropped["balance_sheets"] += 1
            continue
        pieces = chunks(d["text"], a.chunk)
        if len(pieces) > 1:            # later pieces start with the notice head (company name, capital, registry numbers)
            head = d["text"][:600].rsplit("\n", 1)[0]
            pieces = [pieces[0]] + [f"[début de la notice]\n{head}\n[...]\n{p}" for p in pieces[1:]]
        for k, t in enumerate(pieces):
            rows.append({"id": d["id"] if len(pieces) == 1 else f"{d['id']}#{k + 1}", "year": d.get("year"), "ref": ref,
                         "published": d.get("published"), "text": t, "events": d.get("events") or [],
                         "priority": priority(d.get("events")), "listed": listed(d)})
    rows.sort(key=lambda r: (r["priority"], not r["listed"], -(int(str(r["published"] or "0")[:4] or 0)), r["id"]))
    for i, r in enumerate(rows):
        r["part"] = i % 2
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(a.out, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_long = sum("#" in r["id"] for r in rows)
    print(f"{len(rows):,} items ({n_long} pieces of long notices), dropped {dict(dropped)}; by priority "
          f"{dict(sorted(collections.Counter(r['priority'] for r in rows).items()))}; listed "
          f"{sum(r['listed'] for r in rows):,}; {sum(len(r['text']) for r in rows) / 1e6:.1f} M characters -> {a.out}")


if __name__ == "__main__":
    main()
