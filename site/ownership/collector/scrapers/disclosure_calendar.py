"""When each company publishes its official numbers (quarterly indicators, annual / half-year statements), no LLM.

    python -m ownership.collector.scrapers.disclosure_calendar --out test4      -> <out>/bvmt/disclosure_calendar.csv (+ summary printed)

From bvmt/filings_index.csv (listing date = publication on the exchange site). Row: company, security_id (bvmt_link
resolver), doc_type (quarterly_indicators | annual_fs | half_year_fs | interim_fs | management_report), scope
(individual | consolidated | ''), period_end (from the title: "du 30/09/2026", "au titre de l'année 2025", "de 30/06/2026";
else derived from the publication date), published, lag_days, date_reliable (1 = lag 1..120 days for indicators,
..250 half-year, ..400 annual: some cards are dated with the period end itself, documents before 2007 with the 2007
upload date), cmf_bulletin_date (first CMF Official Bulletin printing that company's indicators / statements for the
period, cmf/bulletin_index.csv), best_published / best_lag_days (earliest reliable of the two), first (1 = first publication for that company / type /
scope / period; later ones = corrections, republications), url, path.
The engine's target: predict the effect of a shock on a company BEFORE its next row here.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

TYPES = {"indicateurs_trimestriels": "quarterly_indicators", "etats_financiers_annuels": "annual_fs",
         "etats_financiers_semestriels": "half_year_fs", "etats_financiers": "fs", "rapport_annuel_gestion": "management_report"}
DATE = re.compile(r"(\d{1,2})\s*[/.-]\s*(\d{1,2})\s*[/.-]\s*(\d{4})")
YEAR = re.compile(r"(?:ann[ée]e|exercice)\s+(\d{4})|\b(\d{4})\b")
QUARTER = re.compile(r"(?i)(\d)\s*(?:er|[èe]me|e)?\s*trimestre\s*(?:de\s+l.ann[ée]e\s+)?(\d{4})")


def period_end(title: str, doc: str, published: str) -> str:
    t = title or ""
    m = DATE.search(t)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    m = QUARTER.search(t)
    if m:
        q, y = int(m.group(1)), int(m.group(2))
        return {1: f"{y}-03-31", 2: f"{y}-06-30", 3: f"{y}-09-30", 4: f"{y}-12-31"}.get(q, "")
    if doc in ("annual_fs", "management_report"):
        ys = [int(a or b) for a, b in YEAR.findall(t) if 1990 <= int(a or b) <= 2030]
        if ys:
            return f"{ys[0]}-12-31"
    # fall back on the publication date: last period end before it
    try:
        p = pd.Timestamp(published)
    except ValueError:
        return ""
    if doc == "quarterly_indicators":
        q = (p - pd.Timedelta(days=10)).to_period("Q") - 1
        return str(q.end_time.date())
    if doc in ("annual_fs", "management_report"):
        return f"{p.year - 1}-12-31"
    if doc == "half_year_fs":
        return f"{p.year}-06-30" if p.month >= 7 else f"{p.year - 1}-12-31"
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="raw")
    a = ap.parse_args()
    out = Path(a.out)
    f = pd.read_csv(out / "bvmt" / "filings_index.csv", dtype=str, keep_default_na=False)
    f = f[f.category.isin(TYPES)].copy()
    f["doc_type"] = f.category.map(TYPES)
    t = f.title.str.lower()
    f.loc[(f.doc_type == "fs") & t.str.contains("semestriel"), "doc_type"] = "half_year_fs"
    f.loc[(f.doc_type == "fs") & t.str.contains("annuel"), "doc_type"] = "annual_fs"
    f.loc[(f.doc_type == "fs") & t.str.contains("intermédiaire|intermediaire|trimestriel"), "doc_type"] = "interim_fs"
    f["scope"] = t.str.extract(r"(consolid|individuel)")[0].map({"consolid": "consolidated", "individuel": "individual"}).fillna("")
    f["period_end"] = [period_end(ti, d, p) for ti, d, p in zip(f.title, f.doc_type, f.date)]
    f["published"] = f.date
    f["lag_days"] = (pd.to_datetime(f.published, errors="coerce") - pd.to_datetime(f.period_end, errors="coerce")).dt.days
    # the "1524 financial statements" category repeats annual / half-year cards: keep one per url
    f = f.sort_values(["published"]).drop_duplicates(["url", "doc_type"]) if "url" in f else f
    from ownership.collector.scrapers.bvmt_link import Resolver
    res = Resolver(out)
    comp = f.company.str.replace(r"\s*\((?:Hors Cote|Hors-Cote)\)\s*", "", regex=True)
    link = {c: res.resolve(c) for c in comp.unique()}
    f["security_id"] = comp.map(lambda c: link[c][1])
    f["hors_cote"] = f.company.str.contains("Hors Cote", case=False).astype(int)
    mx = {"quarterly_indicators": 120, "half_year_fs": 250, "interim_fs": 250, "annual_fs": 400, "fs": 400, "management_report": 500}
    f["date_reliable"] = ((f.lag_days >= 1) & (f.lag_days <= f.doc_type.map(mx))).astype(int)
    f = f.sort_values(["company", "doc_type", "scope", "period_end", "published"])
    f["first"] = (~f.duplicated(["company", "doc_type", "scope", "period_end"])).astype(int)
    # CMF bulletin: first bulletin that prints the company's indicators / statements for that period
    bi = out / "cmf" / "bulletin_index.csv"
    f["cmf_bulletin_date"] = ""
    if bi.exists():
        c = pd.read_csv(bi, dtype=str, keep_default_na=False)
        c = c[(c.security_id != "") & c.event.isin(["quarterly_indicators", "financial_statements"])].copy()
        bd = pd.to_datetime(c.bulletin_date, errors="coerce")
        qend = (bd - pd.Timedelta(days=5)).dt.to_period("Q") - 1
        c["period"] = c.period_end.where(c.period_end != "", qend.dt.end_time.dt.strftime("%Y-%m-%d").where(c.event == "quarterly_indicators", ""))
        c["kind"] = c.event.map({"quarterly_indicators": "quarterly_indicators", "financial_statements": "fs"})
        first = c[c.period != ""].groupby(["security_id", "kind", "period"]).bulletin_date.min().to_dict()
        kind = f.doc_type.where(f.doc_type == "quarterly_indicators", "fs")
        f["cmf_bulletin_date"] = [first.get((sid, k, pe), "") for sid, k, pe in zip(f.security_id, kind, f.period_end)]
    cl = (pd.to_datetime(f.cmf_bulletin_date, errors="coerce") - pd.to_datetime(f.period_end, errors="coerce")).dt.days
    f.loc[~((cl >= 1) & (cl <= f.doc_type.map(mx))), "cmf_bulletin_date"] = ""      # outside the plausible window
    pub = f.published.where(f.date_reliable == 1, "")
    both = pd.DataFrame({"a": pub, "b": f.cmf_bulletin_date}).replace("", pd.NA)
    f["best_published"] = both.min(axis=1).fillna("")
    f["best_lag_days"] = (pd.to_datetime(f.best_published, errors="coerce") - pd.to_datetime(f.period_end, errors="coerce")).dt.days
    cols = ["company", "security_id", "hors_cote", "doc_type", "scope", "period_end", "published", "lag_days", "date_reliable",
            "cmf_bulletin_date", "best_published", "best_lag_days", "first", "title",
            "url", "path"]
    f[cols].to_csv(out / "bvmt" / "disclosure_calendar.csv", index=False)
    g = f[(f["first"] == 1) & (f.date_reliable == 1)]
    print("  publication date reliable:", round(f.date_reliable.mean(), 3), "(site cards dated = period end, or bulk-loaded in 2007)")
    print(f"{len(f)} publications ({int(f['first'].sum())} first publications) -> {out / 'bvmt' / 'disclosure_calendar.csv'}")
    print("  lag after period end, median days (first publications):",
          g.groupby("doc_type").lag_days.median().to_dict())
    print("  CMF bulletin date found:", round((f.cmf_bulletin_date != "").mean(), 3), "| best date known:",
          round((f.best_published != "").mean(), 3))
    print("  linked to a security:", round((f.security_id != "").mean(), 3), "| no period:", int((f.period_end == "").sum()))


if __name__ == "__main__":
    main()
