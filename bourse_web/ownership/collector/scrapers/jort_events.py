"""Dated company life events from the JORT notices, keyed by the company's unique identifier (IU = RNE
`identifiantUnique`, also the root of the tax number "1295292/V/A/M" -> 1295292V), joined to the user's RNE list.

    python -m ownership.collector.scrapers.jort_events --out test4 [--rne-csv ...] [--rne-db ...]

Reads <out>/jort/notices.jsonl (after `jort split`). Writes in <out>/jort/:
  company_events.csv   one row per (notice, event): unique_id, company, event, stage, published, year, section,
                       capital_tnd, in_rne (IU found in the RNE list), rne_name, rne_creation_year, notice id / url
                       Closure stages (event = closure): dissolution (decision to dissolve, liquidator appointed) ->
                       liquidation_closed (clôture de liquidation) -> deregistration (radiation); insolvency events:
                       bankruptcy (faillite), restructuring (redressement / règlement judiciaire / sauvegarde),
                       business_transfer (cession d'entreprise, court-ordered).
  company_status_jort.csv  per IU: first / last notice, first closure date and stage reached, insolvency date,
                       n notices, events seen -> a dated "closed / in difficulty" signal for the companies that published
Key: the IU printed in the notice (key_method = iu), else the notice's company name folded (legal-form words dropped)
= the name of exactly ONE company of the RNE list (key_method = rne_name; 2+ words or 8+ letters). Others stay in notices.csv.
JORT carries the company notices only until 2018: from 2019 (law 2018-52) they are published by the RNE; 2019+ JORT
has ~650 incorporations / year instead of ~12,000.
Not a full status: companies that stop without a notice are not here (RNE status needed for those).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

STAGES = [   # (event, stage, pattern) - checked on the title + first 2,000 characters, in this order
    ("closure", "deregistration", r"\bradiation\b|radi[ée]e?\s+du\s+registre"),
    ("closure", "liquidation_closed", r"cl[ôo]ture\s+(?:de\s+(?:la\s+)?|des\s+op[ée]rations\s+de\s+)liquidation|"
                                      r"cl[ôo]turer?\s+la\s+liquidation|liquidation\s+(?:est\s+)?cl[ôo]tur[ée]e"),
    ("closure", "dissolution", r"dissolution|mise\s+en\s+liquidation|liquidation\s+amiable|nomm[ée]e?\s+liquidateur|"
                               r"d[ée]signation\s+d.un\s+liquidateur|liquidateur"),
    ("insolvency", "bankruptcy", r"\bfaillite"),
    ("insolvency", "business_transfer", r"cession\s+(?:de\s+l.|d.une\s+)entreprise|plan\s+de\s+cession"),
    ("insolvency", "restructuring", r"redressement\s+judiciaire|r[èe]glement\s+judiciaire|sauvegarde|"
                                    r"entreprises?\s+en\s+difficult[ée]s?|administrateur\s+judiciaire|r[èe]glement\s+amiable"),
]
STAGE_RX = [(e, s, re.compile(p, re.I)) for e, s, p in STAGES]
OTHER = ["constitution", "capital_increase", "capital_reduction", "share_transfer", "appointment", "merger",
         "name_change", "transformation", "registered_office", "business_sale", "general_meeting", "auditor"]
CLOSURE_ORDER = {"dissolution": 1, "liquidation_closed": 2, "deregistration": 3}


def norm_iu(s: str) -> str:
    s = re.sub(r"[^0-9A-Z]", "", (s or "").upper())
    m = re.match(r"^0*(\d+)([A-Z])$", s)
    return f"{m.group(1)}{m.group(2)}" if m else ""


LEGAL_WORDS = {"STE", "SOCIETE", "SA", "SARL", "SUARL", "SAS", "SNC", "S", "A", "R", "L", "U", "LA", "LE", "LES", "DE", "DES",
               "DU", "D", "ET", "CIE", "COMPAGNIE", "ETS", "ETABLISSEMENTS", "STES"}


def name_key(s: str) -> str:
    from ownership.collector.scrapers.bvmt_pricehist import key
    return " ".join(t for t in key(s).split() if t not in LEGAL_WORDS)


def name_index(rne: dict[str, dict]) -> dict[str, str]:
    """folded name -> IU, only for names carried by exactly one company (and 2+ distinctive words or 8+ letters)."""
    seen: dict[str, set] = defaultdict(set)
    for iu, r in rne.items():
        k = name_key(r["rne_name"])
        if k and (len(k.split()) >= 2 or len(k) >= 8):
            seen[k].add(iu)
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}


USER_RNE_CSV = Path.home() / "Downloads" / "New Folder" / "rne_companies_api.csv"     # the owner's machine
USER_RNE_DB = Path.home() / "Downloads" / "rne" / "rne.sqlite3"


def rne_paths(out: Path, csv_path: str | None = None, db_path: str | None = None) -> tuple[Path | None, Path | None]:
    """The RNE company list (csv from the registry's API) and the RNE scraper's database: given paths, else
    OWNERSHIP_RNE_CSV / OWNERSHIP_RNE_DB, else <out>/rne/rne_companies_api.csv / rne.sqlite3, else the owner's
    Downloads folder. Without the list, closures and names are matched on registry ids only (fewer companies)."""
    def first(given, env, *cands):
        for c in ([given] if given else []) + ([os.environ[env]] if os.environ.get(env) else []) + list(cands):
            if c and Path(c).exists():
                return Path(c)
        return None
    c = first(csv_path, "OWNERSHIP_RNE_CSV", Path(out) / "rne" / "rne_companies_api.csv", USER_RNE_CSV)
    d = first(db_path, "OWNERSHIP_RNE_DB", Path(out) / "rne" / "rne.sqlite3", USER_RNE_DB)
    if c is None:
        print("!!! RNE company list not found (OWNERSHIP_RNE_CSV or <out>/rne/rne_companies_api.csv): "
              "companies are matched on registry ids only")
    return c, d


def load_rne(csv_path: Path | None, db_path: Path | None) -> dict[str, dict]:
    rne = {}
    if csv_path and csv_path.exists():
        with csv_path.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                k = norm_iu(r.get("identifiantUnique", ""))
                if k:
                    rne[k] = {"rne_id": r["identifiantUnique"], "rne_name": r.get("denominationLatin") or r.get("denomination", ""),
                              "rne_creation_year": r.get("anneeDeCreation", "")}
    if db_path and db_path.exists():
        c = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        for cid, year, lj in c.execute("select id, year, list_json from companies"):
            k = norm_iu(cid)
            if k and k not in rne:
                j = json.loads(lj)
                rne[k] = {"rne_id": cid, "rne_name": j.get("denominationLatin") or j.get("denomination") or "",
                          "rne_creation_year": year}
    return rne


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="raw")
    ap.add_argument("--rne-csv", default=None, help="default: see rne_paths()")
    ap.add_argument("--rne-db", default=None)
    a = ap.parse_args()
    jo = Path(a.out) / "jort"
    rne = load_rne(*rne_paths(Path(a.out), a.rne_csv, a.rne_db))
    by_name = name_index(rne)
    rows = []
    n_all = n_iu = n_name = 0
    with (jo / "notices.jsonl").open(encoding="utf-8") as f:
        for line in f:
            n = json.loads(line)
            n_all += 1
            iu, method = norm_iu(n.get("unique_id", "")), "iu"
            if not iu and n.get("company"):
                iu, method = by_name.get(name_key(n["company"]), ""), "rne_name"
            if not iu:
                continue
            n_iu += method == "iu"
            n_name += method == "rne_name"
            head = (n.get("title", "") + "\n" + n["text"][:2000])
            evs = []
            for e, stage, rx in STAGE_RX:
                if rx.search(head) and not (e == "closure" and any(x[0] == "closure" for x in evs)):
                    evs.append((e, stage))
            evs += [(e, "") for e in (n.get("events") or []) if e in OTHER]
            info = rne.get(iu, {})
            for e, stage in evs or [("other", "")]:
                rows.append({"unique_id": iu, "key_method": method, "company": n.get("company", ""), "event": e, "stage": stage,
                             "published": n.get("published", ""), "year": n["year"], "section": n.get("section", ""),
                             "capital_tnd": n.get("capital_tnd"), "in_rne": int(bool(info)), "rne_id": info.get("rne_id", ""),
                             "rne_name": info.get("rne_name", ""), "rne_creation_year": info.get("rne_creation_year", ""),
                             "notice_id": n["id"], "notice_url": n.get("notice_url", "")})
    cols = list(rows[0]) if rows else []
    with (jo / "company_events.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)

    per = defaultdict(list)
    for r in rows:
        per[r["unique_id"]].append(r)
    st = []
    for iu, rs in per.items():
        rs.sort(key=lambda r: (r["published"] or f"{r['year']}-99"))
        clo = [r for r in rs if r["event"] == "closure"]
        ins = [r for r in rs if r["event"] == "insolvency"]
        top = max(clo, key=lambda r: CLOSURE_ORDER[r["stage"]]) if clo else None
        st.append({"unique_id": iu, "company": next((r["company"] for r in rs if r["company"]), ""),
                   "rne_name": rs[0]["rne_name"], "in_rne": rs[0]["in_rne"], "rne_creation_year": rs[0]["rne_creation_year"],
                   "first_notice": rs[0]["published"] or rs[0]["year"], "last_notice": rs[-1]["published"] or rs[-1]["year"],
                   "n_notices": len({r["notice_id"] for r in rs}),
                   "closure_first_date": clo[0]["published"] if clo else "", "closure_stage": top["stage"] if top else "",
                   "closure_stage_date": top["published"] if top else "",
                   "insolvency_first_date": ins[0]["published"] if ins else "",
                   "insolvency_stages": ";".join(dict.fromkeys(r["stage"] for r in ins)),
                   "events": ";".join(f"{k}:{v}" for k, v in Counter(r["stage"] or r["event"] for r in rs).most_common())})
    with (jo / "company_status_jort.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(st[0]) if st else ["unique_id"])
        w.writeheader()
        w.writerows(st)
    c = Counter(s["closure_stage"] for s in st if s["closure_stage"])
    by_year = Counter(s["closure_first_date"][:4] for s in st if s["closure_first_date"])
    print(f"{n_all} notices, {n_iu} with an IU / tax number, {n_name} keyed by a unique RNE name -> {len(rows)} events of {len(st)} companies "
          f"({sum(s['in_rne'] for s in st)} found in the RNE list of {len(rne)})")
    print(f"  companies with a closure notice: {sum(c.values())} {dict(c)}; with insolvency: "
          f"{sum(1 for s in st if s['insolvency_first_date'])}")
    print("  first closure notice per year:", dict(sorted(by_year.items())))


if __name__ == "__main__":
    main()
