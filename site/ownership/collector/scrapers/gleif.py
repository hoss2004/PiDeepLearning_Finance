"""GLEIF (Legal Entity Identifier register, free public API, no key): Tunisian legal entities and their declared parents.

    python -m ownership.collector.scrapers.gleif --out test4

Every LEI record carries the official register id (`registeredAs`: for Tunisia the RNE identifiant unique, e.g.
BTK BANK 0012357S) and, since 2017, "who owns whom" data declared by the entity and checked by the issuer:
direct and ultimate accounting-consolidating parent (relationship record with start date and status), or a
reporting exception explaining why none is given (NATURAL_PERSONS = owned by persons, NON_CONSOLIDATING, NO_KNOWN_PERSON,
NON_PUBLIC...). Children of Tunisian entities abroad are read too (direct-children).
API: https://api.gleif.org/api/v1 (JSON:API; ~60 requests / minute allowed; we wait 1.1 s).

Outputs (<out>/gleif/): entities.csv (Tunisian entities + every parent / child entity met), relationships.csv
(child_lei, parent_lei, level direct / ultimate, status, start, period dates, validation), exceptions.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from ownership.collector.scrapers.common import PoliteClient  # noqa: E402

API = "https://api.gleif.org/api/v1"
UA = "ownership-graph-research/0.1 (personal research on Tunisian companies)"


def get(c: PoliteClient, url: str):
    r = c.get(url, headers={"Accept": "application/vnd.api+json"})
    if r is None or r.status_code == 404:
        return None
    if r.status_code != 200:
        print(f"  http {r.status_code} {url}")
        return None
    return r.json()


def entity_row(rec: dict) -> dict:
    a = rec["attributes"]
    e = a["entity"]
    la = e.get("legalAddress") or {}
    return {"lei": a["lei"], "name": e["legalName"]["name"],
            "other_names": " | ".join(n["name"] for n in e.get("otherNames") or []),
            "registered_as": e.get("registeredAs"), "register_id": (e.get("registeredAt") or {}).get("id"),
            "jurisdiction": e.get("jurisdiction"), "legal_form": (e.get("legalForm") or {}).get("id"),
            "legal_form_other": (e.get("legalForm") or {}).get("other"), "category": e.get("category"),
            "status": e.get("status"), "creation_date": (e.get("creationDate") or "")[:10],
            "city": la.get("city"), "country": la.get("country"),
            "successor": " | ".join(s.get("name") or s.get("lei") or "" for s in e.get("successorEntities") or []),
            "registration_status": a["registration"]["status"],
            "initial_registration": (a["registration"].get("initialRegistrationDate") or "")[:10],
            "last_update": (a["registration"].get("lastUpdateDate") or "")[:10],
            "corroboration": a["registration"].get("corroborationLevel")}


def rel_row(rr: dict, level: str) -> dict:
    a = rr["attributes"]["relationship"]
    per = {p.get("type"): (p.get("startDate") or "")[:10] + ".." + (p.get("endDate") or "")[:10]
           for p in a.get("periods") or []}
    reg = rr["attributes"].get("registration") or {}
    return {"child_lei": a["startNode"]["id"], "parent_lei": a["endNode"]["id"], "level": level,
            "type": a.get("type"), "status": a.get("status"),
            "relationship_period": per.get("RELATIONSHIP_PERIOD", ""), "accounting_period": per.get("ACCOUNTING_PERIOD", ""),
            "qualifiers": json.dumps(a.get("qualifiers") or [], ensure_ascii=False),
            "quantifiers": json.dumps(a.get("quantifiers") or [], ensure_ascii=False),
            "validation": reg.get("corroborationLevel"), "last_update": (reg.get("lastUpdateDate") or "")[:10]}


def run(out: Path, country: str = "TN") -> None:
    d = out / "gleif"
    d.mkdir(parents=True, exist_ok=True)
    c = PoliteClient(delay=1.1, user_agent=UA)
    recs = {}
    for field in ("legalAddress",):            # headquartersAddress.country is not a valid filter (http 400)
        page = 1
        while True:
            j = get(c, f"{API}/lei-records?filter[entity.{field}.country]={country}&page[size]=200&page[number]={page}")
            if not j:
                break
            for r in j["data"]:
                recs[r["id"]] = r
            if page >= j["meta"]["pagination"]["lastPage"]:
                break
            page += 1
    print(f"{len(recs)} entities with a {country} address")
    (d / "raw_records.json").write_text(json.dumps(list(recs.values()), ensure_ascii=False))
    ents = {k: {**entity_row(r), "tunisian": True} for k, r in recs.items()}
    rels, exc = [], []
    for i, (lei, r) in enumerate(list(recs.items()), 1):
        links = r["relationships"]
        for level in ("direct", "ultimate"):
            lk = (links.get(f"{level}-parent") or {}).get("links") or {}
            if "relationship-record" in lk:
                rr = get(c, lk["relationship-record"])
                if rr:
                    rels.append(rel_row(rr["data"], level))
                if "lei-record" in lk:
                    pr = get(c, lk["lei-record"])
                    if pr and pr["data"]["id"] not in ents:
                        ents[pr["data"]["id"]] = {**entity_row(pr["data"]), "tunisian": False}
            elif "reporting-exception" in lk:
                ex = get(c, lk["reporting-exception"])
                if ex:
                    a = ex["data"]["attributes"]
                    exc.append({"lei": lei, "level": level, "category": a.get("category"), "reason": a.get("reason"),
                                "reference": a.get("reference")})
        ch = (links.get("direct-children") or {}).get("links") or {}
        if "related" in ch:
            j = get(c, ch["related"] + "?page[size]=200")
            for kid in (j or {}).get("data", []):
                if kid["id"] not in ents:
                    ents[kid["id"]] = {**entity_row(kid), "tunisian": False}
                rels.append({"child_lei": kid["id"], "parent_lei": lei, "level": "direct", "type": "IS_DIRECTLY_CONSOLIDATED_BY",
                             "status": "from_children_list"})
        if i % 25 == 0:
            print(f"  {i}/{len(recs)}", flush=True)
    E = pd.DataFrame(ents.values())
    R = pd.DataFrame(rels).drop_duplicates(["child_lei", "parent_lei", "level"]) if rels else pd.DataFrame()
    if len(R):
        nm = E.set_index("lei").name
        R.insert(1, "child_name", R.child_lei.map(nm))
        R.insert(3, "parent_name", R.parent_lei.map(nm))
        R["parent_country"] = R.parent_lei.map(E.set_index("lei").country)
    E.to_csv(d / "entities.csv", index=False)
    R.to_csv(d / "relationships.csv", index=False)
    pd.DataFrame(exc).to_csv(d / "exceptions.csv", index=False)
    print(f"entities {len(E)} ({E.tunisian.sum()} Tunisian), relationships {len(R)}, reporting exceptions {len(exc)} -> {d}")
    if len(R):
        print(R[["child_name", "level", "parent_name", "parent_country", "status"]].to_string()[:4000])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--country", default="TN")
    a = ap.parse_args()
    run(Path(a.out), a.country)


if __name__ == "__main__":
    main()
