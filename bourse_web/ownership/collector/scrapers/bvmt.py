"""Bourse de Tunis (official site: tunis-stockexchange.com, formerly bvmt.com.tn).

Commands
  issuers     every listed company's page, parsed into tables: main shareholders (shares, %),
              board (member, quality, represented by, term), auditors, capital history,
              company info (ISIN, ticker, RNE id, sector...). Each run is saved as a dated snapshot.
  diff        compare two issuer snapshots -> board / shareholder changes (events with dates)
  filings     company disclosures: financial statements (incl. auditors' reports), AGO notices,
              press releases, capital operations, quarterly indicators  -> PDFs
              (--per-company: walk each company's own listing for its complete history)
  bulletins   daily Official Bulletin PDFs (prices of every listed security)
  notices     exchange notices & decisions, parsed (date, title, event type, company) -> notices.csv + PDFs
  indices     index composition: constituents, admissible shares, FREE FLOAT %, cap factor, sector indices
  calendar    financial calendar: OGM / EGM / ex-dividend dates per company
  news        market news, financial disclosures, press releases; exchange publications
  editions    all statistical editions (daily bulletin, daily overview, weekly, monthly letters)
  esg         listed companies' ESG reports
  devises     TUNINDEX / TUNINDEX20 daily history (from 2005 / 2006) in TND, USD, EUR -> index_history_devises.csv
  mirror      whole public site: every linked page + file, with site_inventory.csv (coverage check)
  prices      parse downloaded bulletins -> prices.csv (date, ISIN, ticker, OHLC, ref)
              + hors_cote_auctions.csv (auctions / offers of UNLISTED companies' shares, % of capital offered)
              + prices_legacy.csv for older bulletins without ISINs (2004..2025 layout: ref, open, close, high, low)
              + prices_history.csv: both layouts, old names linked to ISINs (legacy_names.csv)

Examples
  python -m ownership.collector.scrapers.bvmt issuers  --out raw
  python -m ownership.collector.scrapers.bvmt diff     --out raw            # latest two snapshots
  python -m ownership.collector.scrapers.bvmt filings  --out raw --per-company --types ef,ago
  python -m ownership.collector.scrapers.bvmt filings  --out raw --max-pages 50 --types ef,ago,communique,capital
  python -m ownership.collector.scrapers.bvmt bulletins --out raw --since 2024-01-01
  python -m ownership.collector.scrapers.bvmt prices   --out raw
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import functools
import os
import re
from pathlib import Path
from urllib.parse import urljoin

from .common import Catalog, PoliteClient, download, find_date, links

BASE = "https://tunis-stockexchange.com"   # English pages = /en/... (labels the parsers know best)

# filename / title keywords -> document type (BVMT file names are fairly consistent: ef_..., ind_..., ago...)
DOC_TYPES = [
    ("ef", re.compile(r"\bef[_\-]|etats?[_\- ]financ|états? financ|financial statement|rapport[_\- ]annuel", re.I)),
    ("indicators", re.compile(r"\bind[_\-]|indic|indicateurs|activity indicator", re.I)),
    ("ago", re.compile(r"\bago\b|\bage\b|assembl|general meeting|_ag_|resolution", re.I)),
    ("capital", re.compile(r"augmentation|capital|increase|souscription|attribution", re.I)),
    ("dividend", re.compile(r"dividend", re.I)),
    ("esg", re.compile(r"\besg\b|rse|durabilit", re.I)),
    ("communique", re.compile(r"communiqu|press|communication|avis", re.I)),
]


def classify(url: str, context: str) -> str:
    text = f"{url.rsplit('/', 1)[-1]} {context}"
    for name, rx in DOC_TYPES:
        if rx.search(text):
            return name
    return "other"


def paginate(client, url_tpl: str, start: int, max_pages: int, pattern: str, stop_after_empty: int = 2):
    """Yield (page_no, [(url, context)]) for ?page=N listings until pages stop yielding new links."""
    seen, empty = set(), 0
    for n in range(start, start + max_pages):
        soup = client.soup(url_tpl.format(page=n))
        if soup is None:
            print(f"  page {n}: no response, stopping")
            return
        found = [(u, c) for u, c in links(soup, BASE, pattern) if u not in seen]
        seen.update(u for u, _ in found)
        print(f"  page {n}: {len(found)} new links")
        if not found:
            empty += 1
            if empty >= stop_after_empty:
                return
            continue
        empty = 0
        yield n, found


def cmd_issuers(a, client, cat):
    import json
    from datetime import date
    from .bvmt_issuer import debug_tables, parse_issuer_page

    out = Path(a.out) / "bvmt"
    snap = out / "issuer_snapshots" / (a.snapshot or date.today().isoformat())
    (snap / "html").mkdir(parents=True, exist_ok=True)
    urls = []
    for _, found in paginate(client, f"{BASE}{a.lang}/emetteurs?page={{page}}", 0, a.max_pages, r"-information/?$"):
        urls += [(u, c) for u, c in found if (u, c) not in urls]
    if a.only:
        urls = [(u, c) for u, c in urls if re.search(a.only, u, re.I)]
    print(f"{len(urls)} issuer pages")

    TABLES = ("shareholders", "board", "auditors", "capital_history", "committees", "key_figures", "indicators",
              "securities", "instruments")
    tables = {k: [] for k in ("issuers",) + TABLES}
    for i, (url, ctx) in enumerate(urls, 1):
        slug = url.rstrip("/").rsplit("/", 1)[-1].removesuffix("-information")
        r = client.get(url)
        if r is None or r.status_code != 200:
            print(f"  ! {slug}: no page")
            tables["issuers"].append({"slug": slug, "url": url, "listing_text": ctx, "status": "fetch_failed",
                                      "http_status": r.status_code if r is not None else 0})
            continue
        (snap / "html" / f"{slug}.html").write_bytes(r.content)      # raw evidence, dated
        if a.debug:
            debug_tables(r.text)
        p = parse_issuer_page(r.text, url)
        pct = [x["pct"] for x in p["shareholders"] if x["pct"] is not None]
        info = {"slug": slug, "listing_text": ctx, **p["info"], "status": "ok", "http_status": 200,
                "n_shareholders": len(p["shareholders"]), "n_board": len(p["board"]), "n_auditors": len(p["auditors"]),
                "n_capital_history": len(p["capital_history"]), "shareholders_pct_sum": round(sum(pct), 2) if pct else "",
                "unrecognised_tables": p["unrecognised_tables"]}
        tables["issuers"].append(info)
        for k in TABLES:
            tables[k] += [{"slug": slug, "isin": info.get("isin", ""), **row} for row in p[k]]
        print(f"  [{i}/{len(urls)}] {slug}: {len(p['shareholders'])} shareholders, {len(p['board'])} board, "
              f"{len(p['auditors'])} auditors, {len(p['committees'])} committees, {len(p['key_figures'])} key figures, "
              f"{len(p['instruments'])} instruments"
              f"{', ' + str(p['unrecognised_tables']) + ' UNRECOGNISED tables' if p['unrecognised_tables'] else ''}")

    for k, rows in tables.items():
        if rows:
            pd_write(snap / f"{k}.csv", rows)
            pd_write(out / f"{k}.csv", rows)             # latest copy at a stable path
    (snap / "meta.json").write_text(json.dumps({"date": snap.name, "issuers": len(tables["issuers"])}), encoding="utf-8")
    print(f"snapshot -> {snap}  (re-run monthly; then: python -m ownership.collector.scrapers.bvmt diff)")


def pd_write(path: Path, rows: list[dict]):
    import pandas as pd
    pd.DataFrame(rows).to_csv(path, index=False)


def cmd_diff(a, client, cat):
    """Changes between two snapshots: new/left board members, role changes, shareholder % moves."""
    import pandas as pd
    snaps = sorted(p for p in (Path(a.out) / "bvmt" / "issuer_snapshots").iterdir() if p.is_dir())
    if a.old and a.new:
        old, new = Path(a.out) / "bvmt" / "issuer_snapshots" / a.old, Path(a.out) / "bvmt" / "issuer_snapshots" / a.new
    elif len(snaps) >= 2:
        old, new = snaps[-2], snaps[-1]
    else:
        raise SystemExit("need two snapshots (run `issuers` on two different dates, or pass --old/--new)")
    events = []
    b0, b1 = (pd.read_csv(p / "board.csv").fillna("") if (p / "board.csv").exists() else pd.DataFrame() for p in (old, new))
    if len(b0) or len(b1):
        k0 = {(r.slug, r.member.upper()): r for r in b0.itertuples()}
        k1 = {(r.slug, r.member.upper()): r for r in b1.itertuples()}
        for k in k1.keys() - k0.keys():
            events.append({"slug": k[0], "event": "board_joined", "who": k1[k].member, "detail": k1[k].role})
        for k in k0.keys() - k1.keys():
            events.append({"slug": k[0], "event": "board_left", "who": k0[k].member, "detail": k0[k].role})
        for k in k0.keys() & k1.keys():
            g = lambda r, f: getattr(r, f, "")
            before = (g(k0[k], "role"), g(k0[k], "represented_by"), g(k0[k], "on_behalf_of"))
            after = (g(k1[k], "role"), g(k1[k], "represented_by"), g(k1[k], "on_behalf_of"))
            if before != after:
                events.append({"slug": k[0], "event": "board_changed", "who": k1[k].member,
                               "detail": f"{'/'.join(before)} -> {'/'.join(after)}"})
    s0, s1 = (pd.read_csv(p / "shareholders.csv").fillna("") if (p / "shareholders.csv").exists() else pd.DataFrame() for p in (old, new))
    if len(s0) or len(s1):
        k0 = {(r.slug, r.shareholder.upper()): r for r in s0.itertuples()}
        k1 = {(r.slug, r.shareholder.upper()): r for r in s1.itertuples()}
        for k in k0.keys() | k1.keys():
            p0 = float(k0[k].pct) if k in k0 and k0[k].pct != "" else 0.0
            p1 = float(k1[k].pct) if k in k1 and k1[k].pct != "" else 0.0
            if abs(p1 - p0) >= a.min_change:
                events.append({"slug": k[0], "event": "stake_change", "who": (k1.get(k) or k0.get(k)).shareholder,
                               "detail": f"{p0:.2f}% -> {p1:.2f}%"})
    df = pd.DataFrame(events, columns=["slug", "event", "who", "detail"])
    df.insert(0, "between", f"{old.name}..{new.name}")
    dest = Path(a.out) / "bvmt" / f"changes_{old.name}_{new.name}.csv"
    df.to_csv(dest, index=False)
    print(f"{len(df)} changes between {old.name} and {new.name} -> {dest}")
    print("  note: a change is dated by the snapshot window; the OGM date column in board/shareholders tells when it happened")


CATEGORIES = [
    "Individual Annual Financial Statements", "Consolidated Annual Financial Statements",
    "Individual half-yearly Financial Statements", "Consolidated half-yearly Financial Statements",
    "Annual Financial Statements", "Financial Statements", "Quarterly Activity Indicators",
    "Ordinary General Meeting", "Extraordinary General Meeting", "Special General Meeting", "General Meeting",
    "Financial Communication", "Press Release", "Capital Increase", "Dividend Payment", "Notices and Announcements",
    "ESG Reporting",
    "Etats financiers annuels individuels", "Etats financiers annuels consolidés", "Etats financiers semestriels",
    "Etats financiers", "Indicateurs d'activité trimestriels", "Assemblée Générale Ordinaire",
    "Assemblée Générale Extraordinaire", "Assemblée Générale", "Communication financière", "Communiqué de presse",
    "Augmentation de capital", "Paiement de dividendes", "Avis et annonces",
]


TYPE_LABELS = r"Listed Companies|Soci[ée]t[ée]s cot[ée]es|OTC Stocks|Hors cote|Download|T[ée]l[ée]charger"


def parse_row(ctx: str) -> dict:
    """'19/10/2026 Quarterly Activity Indicators Listed Companies ATTIJARI BANK ATTIJARI BANK - Quarterly …'"""
    cat = next((c for c in sorted(CATEGORIES, key=len, reverse=True) if c.lower() in ctx.lower()), "")
    left, sep, right = ctx.partition(" - ")
    # the part before ' - ' holds: date, category, type label, company (sometimes twice)
    left = re.sub(r"\b\d{1,2}/\d{1,2}/\d{4}\b", " ", left)
    if cat:
        left = re.sub(re.escape(cat), " ", left, flags=re.I)
    left = " ".join(re.sub(TYPE_LABELS, " ", left, flags=re.I).split())
    right = " ".join(re.sub(rf"\s*(?:{TYPE_LABELS})\s*$", "", right, flags=re.I).split())
    words = left.split()
    half = len(words) // 2
    if len(words) % 2 == 0 and half and words[:half] == words[half:]:    # "ATB ATB" -> "ATB"
        words = words[:half]
    company = " ".join(words) if sep else guess_company(left)
    title = f"{company} - {right}" if sep else left
    return {"date": find_date(ctx), "category": cat, "company": company, "title": title[:200]}


def cmd_filings(a, client, cat):
    import pandas as pd
    if a.categories:
        return cmd_filings_by_category(a, client, cat)
    wanted = set(a.types.split(",")) if a.types else None
    out = Path(a.out) / "bvmt" / "filings"
    listings = [("all", f"{BASE}{a.lang}/publications-societes?page={{page}}")]
    if a.per_company:
        issuers = Path(a.out) / "bvmt" / "issuers.csv"
        if not issuers.exists():
            raise SystemExit("run `issuers` first (it records each company's type_societe id)")
        df = pd.read_csv(issuers, dtype=str).fillna("")
        listings = [(r.slug, f"{BASE}{a.lang}/publications-societes?type_societe={r.type_societe}&page={{page}}")
                    for r in df.itertuples() if r.type_societe]
        # unlisted (hors-cote / OTC) issuers have no page in the listed-companies directory:
        # finish with the global listing so their publications are not missed (already-downloaded files are skipped)
        listings.append(("all (incl. hors-cote)", f"{BASE}{a.lang}/publications-societes?page={{page}}"))
    index_rows, n_dl = [], 0
    for who, tpl in listings:
        print(f"[{who}]")
        for _, found in paginate(client, tpl, a.start, a.max_pages, r"\.pdf($|\?)"):
            for url, ctx in found:
                row = parse_row(ctx)
                dtype = classify(url, f"{row['category']} {ctx}")
                index_rows.append({**row, "doc_type": dtype, "url": url, "company_slug": "" if who.startswith("all") else who})
                if wanted and dtype not in wanted:
                    continue
                if a.since and row["date"] and row["date"] < a.since:
                    continue
                p = download(client, cat, url, out / (row["date"][:7] or "undated"), source="bvmt", doc_type=dtype,
                             title=row["title"], doc_date=row["date"], company=row["company"])
                n_dl += p is not None
    if index_rows:
        seen_urls, unique = set(), []
        for r in index_rows:                 # per-company rows come first and keep their company slug
            if r["url"] not in seen_urls:
                seen_urls.add(r["url"])
                unique.append(r)
        index_rows = unique
        pd_write(Path(a.out) / "bvmt" / "filings_index.csv", index_rows)
    print(f"filings: {len(index_rows)} listed, {n_dl} in catalogue under {out}; index -> bvmt/filings_index.csv")


# ---------------------------------------------------------------------------
# filings by category (French listing: the English one lists only ~630 of ~2,880 pages).
# Card = div.custom-event-card: date, label spans (category, market), h5 "COMPANY - title", description, PDF link.
# Category ids come from the listing's <select name="categorie"> (2026-11-02).
# ---------------------------------------------------------------------------
FILING_CATEGORIES = {
    # tier 1: ownership / control events
    "3320": "pactes_actionnaires", "3329": "franchissement_seuil", "3328": "operations_significatives",
    "1529": "opa", "1528": "opr", "1527": "fusion_absorption", "3326": "augmentation_capital_annoncee",
    "3327": "augmentation_capital_realisee", "3323": "paiement_dividendes", "1530": "rapport_annuel_gestion",
    "3322": "communique_cmf", "1532": "visa_cmf", "1526": "intermediaire_mandate", "1531": "reporting_esg",
    "3324": "prescription_dividendes", "3325": "cloture_emprunt", "3321": "communication_financiere",
    # tier 2: general meetings
    "1523": "post_assemblee", "1522": "assemblee_generale",
    # tier 3: financial statements
    "3312": "etats_financiers_annuels", "3313": "etats_financiers_semestriels", "1524": "etats_financiers",
    # later (large, less about ownership)
    "1519": "indicateurs_trimestriels", "1525": "avis_communiques", "1521": "communique_presse",
    "1520": "appel_candidature",
}
TIERS = {"1": "3320,3329,3328,1529,1528,1527,3326,3327,3323,1530,3322,1532,1526,1531,3324,3325,3321",
         "2": "1523,1522", "3": "3312",
         # tier 4: the rest (1524 = parent of annual + half-year statements: cards already downloaded under
         # 3312 / 3313 reuse that file). Sub-filters 3304..3317, 3330, 3331 are subsets -> not collected.
         "4": "1525,3313,1524,1521,1519,3325,1520"}
FILING_FIELDS = ["category_id", "category", "date", "labels", "market", "company", "title", "description",
                 "url", "url_extra", "path", "page"]


def _clean_href(h: str) -> str:
    """Strip whitespace, also an ENCODED leading space: ~1,440 quarterly-indicator cards link
    "%20/sites/default/files/..." (404 even in a browser; the same path without "%20" is the PDF)."""
    return re.sub(r"^(?:%20|%C2%A0|\s)+", "", h.strip())


def _clean_url(u: str) -> str:
    return re.sub(r"(tunis-stockexchange\.com)/(?:%20|%C2%A0)+/", r"\1/", u)


def filing_cards(soup) -> list[dict]:
    rows = []
    for card in soup.select("div.custom-event-card"):
        a = card.select_one('a[href$=".pdf"], a[href*=".pdf?"], a.download-link')
        date = card.select_one("span.color-orange")
        title = " ".join((card.select_one("h5") or card).get_text(" ").split())
        labels = [" ".join(s.get_text(" ").split()) for s in card.select("div > span[class*=bg-]")]
        desc = card.select_one(".description-card")
        company = title.split(" - ", 1)[0].strip() if " - " in title else ""
        hrefs = [_clean_href(h) for h in (a.get("href") or "").split(",") if _clean_href(h)] if a else []
        rows.append({"date": find_date(date.get_text(" ") if date else ""), "labels": " | ".join(labels),
                     "market": next((x for x in labels if re.search(r"cot[ée]|hors", x, re.I)), ""),
                     "company": company, "title": title[:300],
                     "description": " ".join(desc.get_text(" ").split())[:1000] if desc else "",
                     # a few hrefs hold two files joined by ", " (Drupal multi-file field): keep the first,
                     # the others go to url_extra
                     "url": urljoin(BASE, hrefs[0]) if hrefs else "",
                     "url_extra": " ".join(urljoin(BASE, h) for h in hrefs[1:])})
    return rows


def cmd_filings_by_category(a, client, cat):
    import shutil
    ids = ",".join(TIERS.get(x, x) for x in a.categories.split(","))
    ids = [i for i in dict.fromkeys(ids.split(",")) if i]
    root = Path(a.out) / "bvmt"
    index_path = root / "filings_index.csv"
    old = {}
    if index_path.exists():
        with index_path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["url"] = _clean_url(r["url"])           # rows indexed before the "%20/" fix
                r["url_extra"] = " ".join(_clean_url(u) for u in r.get("url_extra", "").split())
                old[(r["category_id"], r["url"] or r["title"])] = r
    known_before = set(old)                  # "up to date" = a page whose cards were ALL indexed before this run
    have_url = {r["url"]: r["path"] for r in old.values() if r.get("url") and r.get("path")}   # same PDF, other category
    n_new = n_dl = 0
    if a.retry_missing and a.files:              # cards indexed earlier whose file failed (404, timeout, bad link)
        todo = [r for r in old.values() if r["category_id"] in ids and r["url"] and not r["path"]]
        print(f"retrying {len(todo)} indexed cards without a file", flush=True)
        for r in todo:
            if shutil.disk_usage(root).free / 2**30 < a.min_free_gb:
                print("  ! disk low: stopping retries")
                break
            if r["url"] in have_url:
                r["path"] = have_url[r["url"]]
                continue
            p = download(client, cat, r["url"], root / "filings" / r["category"] / (r["date"][:7] or "undated"),
                         source="bvmt", doc_type=r["category"], title=r["title"], doc_date=r["date"],
                         company=r["company"])
            if p:
                r["path"] = have_url[r["url"]] = str(p)
                n_dl += 1
        _write_index(index_path, old)
        print(f"  retried: {n_dl} files downloaded", flush=True)
    for cid in ids:
        name = FILING_CATEGORIES.get(cid, f"cat_{cid}")
        print(f"[{cid} {name}]", flush=True)
        empty = 0
        for page in range(a.start, a.start + a.max_pages):
            free_gb = shutil.disk_usage(root).free / 2**30
            if free_gb < a.min_free_gb:
                print(f"  ! only {free_gb:.1f} GB free: stopping downloads (index so far is saved)")
                _write_index(index_path, old)
                return
            soup = client.soup(f"{BASE}/publications-societes?categorie={cid}&page={page}")
            if soup is None:
                print(f"  page {page}: no response, stopping this category")
                break
            cards = filing_cards(soup)
            fresh = [c for c in cards if (cid, c["url"] or c["title"]) not in old]
            print(f"  page {page}: {len(cards)} cards, {len(fresh)} new", flush=True)
            if not cards:
                empty += 1
                if empty >= 2:
                    break
                continue
            empty = 0
            for c in fresh:
                path = ""
                if c["url"] in have_url:            # already downloaded under another category: no new copy
                    path = have_url[c["url"]]
                elif c["url"] and a.files:
                    p = download(client, cat, c["url"], root / "filings" / name / (c["date"][:7] or "undated"),
                                 source="bvmt", doc_type=name, title=c["title"], doc_date=c["date"],
                                 company=c["company"])
                    path = str(p) if p else ""
                    n_dl += p is not None
                    if path:
                        have_url[c["url"]] = path
                old[(cid, c["url"] or c["title"])] = {"category_id": cid, "category": name, **c, "path": path,
                                                     "page": page}
                n_new += 1
            if not a.full and all((cid, c["url"] or c["title"]) in known_before for c in cards):
                print("  page already indexed: category up to date (use --full to walk every page)")
                break
            if page % 20 == 0:
                _write_index(index_path, old)
    _write_index(index_path, old)
    print(f"filings: {n_new} new cards indexed, {n_dl} files downloaded -> {index_path}")


def _write_index(path: Path, rows: dict):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FILING_FIELDS)
        w.writeheader()
        w.writerows(sorted(rows.values(), key=lambda r: (r["category_id"], r["date"]), reverse=True))


def guess_company(ctx: str) -> str:
    # listing rows usually read "<date> <COMPANY> - <title>" or "<title> <COMPANY>"
    m = re.search(r"\b([A-Z][A-Z0-9&'\.\- ]{2,60})\b", ctx)
    return m.group(1).strip(" -.'") if m else ""


def cmd_bulletins(a, client, cat):
    out = Path(a.out) / "bvmt" / "bulletins"
    for _, found in paginate(client, f"{BASE}{a.lang}/editions-statistique?page={{page}}", a.start, a.max_pages,
                             r"Bull(\d{8})[^/]*\.pdf$"):
        stop = False
        for url, _ in found:
            ymd = re.search(r"Bull(\d{8})", url, re.I).group(1)   # old files: bull20150327.pdf
            date = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
            if a.since and date < a.since:
                stop = True
                continue
            download(client, cat, url, out / ymd[:4], source="bvmt", doc_type="bulletin", doc_date=date)
        if stop:
            print("  reached --since date, stopping")
            return


def _sections(name):
    from . import bvmt_sections as S
    return lambda a, client, cat: getattr(S, f"cmd_{name}")(a, client, cat, BASE)


# ---------------------------------------------------------------------------
# prices from the daily bulletin
# Row as extracted by PyMuPDF (one security per line), e.g.
#   "1 TN0003400058 AB 5,000 3,600 29/05/2026 AMEN BANK Groupe 11 - Continu 90,280 90,380 90,000 90,380 89,900 90,000"
# The trailing numbers are the price columns, stored as c1..c6 (printed order below); `infer_columns`
# re-checks the meaning from the data itself (ref(t+1) == close(t), high >= all, low <= all).
# ---------------------------------------------------------------------------
NUM = r"\d{1,3}(?:[  ]\d{3})*,\d{2,3}"
DASHES = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2212": "-"})   # 2016: "15‐07‐2016"
# Printed header (read from word positions, Bull20260625 p.2):
#   Cours de Référence | Ouverture | Dernier Cours | Plus Haut | Plus Bas | Clôture | Réservation
# - the leading row number only exists from 2026-08-10 on (older bulletins start with the ISIN);
# - untraded securities print only 2 numbers: reference and close (x-position = Clôture column);
# - Réservation is an optional flag after the numbers (H / B / S).
PRICE_ROW = re.compile(
    rf"^\s*(?:\d+\s+)?(?P<isin>TN[A-Z0-9]{{10}})\s+(?P<ticker>\S+)\s+(?P<rest>.*?)\s+"
    rf"Groupe\s+(?P<group>\d+)\s*-\s*(?P<mode>\w+)\s+"
    rf"(?P<nums>{NUM}(?:\s+{NUM})*)(?:\s+(?P<resa>[A-Z]))?\s*$")
# 'HORS COTE' section (SITEX, STS): "<ISIN> <ticker> <nominal> <NAME> <prices>", no Groupe/mode. This shape
# is only trusted inside that section (rights lines and bonds elsewhere look alike).
HC_ROW = re.compile(
    rf"^\s*(?:\d+\s+)?(?P<isin>TN[A-Z0-9]{{10}})\s+(?P<ticker>\S+)\s+{NUM}\s+(?P<rest>.*?)\s+"
    rf"(?P<nums>{NUM}(?:\s+{NUM})*)(?:\s+(?P<resa>[A-Z]))?\s*$")
COLS = ["c1", "c2", "c3", "c4", "c5", "c6"]   # = reference, open, last, high, low, close (see header above)


def fr_num(s: str) -> float:
    return float(s.replace(" ", "").replace(" ", "").replace(",", "."))


@functools.lru_cache(maxsize=2)
def _page_texts(path: str, mtime: float) -> tuple[str, ...]:
    import pymupdf
    with pymupdf.open(path) as doc:
        return tuple(page.get_text("text", sort=True) for page in doc)


class _TextPage:
    """Stands in for a pymupdf page: the three bulletin parsers share one text extraction per PDF."""
    __slots__ = ("_text",)

    def __init__(self, text):
        self._text = text

    def get_text(self, *_a, **_k):
        return self._text


@contextlib.contextmanager
def _open_text(path: Path):
    yield [_TextPage(t) for t in _page_texts(str(path), path.stat().st_mtime)]


def parse_bulletin(path: Path) -> list[dict]:
    import pymupdf
    date = re.search(r"Bull(\d{8})", path.name, re.I).group(1)
    date = f"{date[:4]}-{date[4:6]}-{date[6:]}"
    rows = []
    with _open_text(path) as doc:
        for page in doc:
            in_hc = False
            for line in page.get_text("text", sort=True).splitlines():
                line = " ".join(line.translate(DASHES).split())
                if line.upper() == "HORS COTE":
                    in_hc = True
                    continue
                if in_hc and re.match(r"(MARCHE|COTE DE LA BOURSE|DECISIONS)", line, re.I):
                    in_hc = False
                m = PRICE_ROW.match(line)
                market = "Cote"
                if not m and in_hc:
                    m, market = HC_ROW.match(line), "Hors Cote"
                if not m:
                    continue
                nums = [fr_num(x) for x in re.findall(NUM, m.group("nums"))]
                if len(nums) == 6:
                    vals = nums
                elif len(nums) == 2:                       # no trade: reference + close only
                    vals = [nums[0], None, None, None, None, nums[1]]
                elif len(nums) == 3:                       # suspended after trading (CC 2022-06-09):
                    vals = [nums[0], None, nums[1], None, None, nums[2]]   # reference, last, close (x-pos)
                else:
                    print(f"  {path.name}: unexpected {len(nums)} prices: {line.strip()[:120]}")
                    continue
                rest = m.group("rest")
                # rest = "<nominal> [<dividend> <dd/mm/yyyy>] <NAME>"
                rest = re.sub(rf"^(?:{NUM}|\d+)\s+(?:{NUM}\s+\d{{2}}/\d{{2}}/\d{{4}}\s+)?", "", rest)   # nominal "2" (2021)
                row = {"date": date, "isin": m.group("isin"), "ticker": m.group("ticker"), "name": rest.strip(),
                       "market": market, "group": m.groupdict().get("group") or "",
                       "mode": m.groupdict().get("mode") or ""}
                row.update(dict(zip(COLS, vals)))
                row["reservation"] = m.group("resa") or ""
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Older bulletins (2004 .. 2021-08-27; ISIN layout from 2021-08-31 = new OPTIQ trading platform): no ISIN,
# no ticker column. Row (one security per line):
#   "<n°> <nominal> [<dividend> <dd-mm-yyyy | dd/mm/yyyy>] <NAME> [Groupe NN - Mode] <prices> [<H|B|S> [<thr>]]"
# (the group is a header line in 2004/2015, inline on each row in 2021)
# Columns from header x-positions (bull20150428, bull20040803):
#   continuous groups: reference, open, CLOSE, high, low   (close BEFORE high/low, unlike 2026)
#   fixing groups:     reference, open, close
#   untraded / suspended: reference only;  réservation: flag H/B/S + threshold price ("seuil")
# Only rows inside share sections are read (bond and rights-line pages share the row shape).
# ---------------------------------------------------------------------------
LEGACY_FIELDS = ["date", "no", "name", "name_prefix", "market", "group", "mode", "nominal", "last_dividend",
                 "last_dividend_date", "ref_price", "open", "close", "high", "low", "reservation",
                 "reservation_price", "raw"]
LEGACY_ROW = re.compile(
    rf"^(?P<no>\d{{1,3}})\s+(?P<nominal>\d+(?:[.,]\d{{1,3}})?)\s+"
    rf"(?:(?P<div>\d+[.,]\d{{1,4}})\s+(?:(?P<divdate>\d{{2}}[-/]\d{{2}}[-/]\d{{4}}|(?:19|20)\d{{2}}|\d{{2}}-\d{{2}}-(?=\s))\s+)?)?"  # year only (2009), missing (2008), on the next line (2005)
    rf"(?P<name>\D.*?)\s+(?:Groupe\s+(?P<igroup>\d+)\s*[-–]\s*(?P<imode>Continu|Fixing)\s+)?"
    rf"(?P<nums>{NUM}(?:\s+{NUM})*)(?:\s+(?P<flag>[A-Z])(?:\s+(?P<seuil>{NUM}))?)?\s*$")     # H B S, I (2018)
LEGACY_GROUP = re.compile(r"GROUPE\s+(\d+)\s*[-–]\s*(CONTINU|FIXING)", re.I)
LEGACY_SECTION = re.compile(r"COTE DE LA BOURSE\b.*|HORS\s*[-–]?\s*COTE.*|COTATION SUR PANNEAUX.*|"
                            r"MARCHE OBLIGATAIRE.*|LIGNES SECONDAIRES.*|DECISIONS ET AVIS.*", re.I)


def _legacy_share_section(heading: str) -> str | None:
    """'Cote' / 'Hors Cote' for share sections, None for bonds, rights lines, notices..."""
    h = heading.upper()
    if re.search(r"OBLIGATAIRE|LIGNES SECONDAIRES|EMPRUNT|FONDS COMMUNS|D[ÉE]CISIONS|PANNEAUX|ENCH[ÈE]RES", h):
        return None
    if "HORS" in h:
        return "Hors Cote"
    if "TITRES DE CAPITAL" in h or "GROUPE SP" in h or h.strip() == "COTE DE LA BOURSE":
        return "Cote"
    return None


def parse_bulletin_legacy(path: Path) -> tuple[list[dict], list[str]]:
    """-> (rows, share-section lines that look like rows but could not be read)"""
    import pymupdf
    ymd = re.search(r"Bull(\d{8})", path.name, re.I).group(1)
    date = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
    rows, bad = [], []
    market = group = mode = None
    seen_section = False                  # a readable share-section heading was found in this bulletin
    with _open_text(path) as doc:
        for pi, page in enumerate(doc):
            for line in page.get_text("text", sort=True).splitlines():
                line = " ".join(line.translate(DASHES).split())
                if not line or "ABONNEMENT" in line:                      # price-of-issue footer
                    continue
                line = re.sub(r"(\d),\s(\d{3})\b", r"\1,\2", line)            # "31, 020" (2004/2007 typos)
                line = re.sub(r"(\d{2}-\d{2}-)\s(\d{4})", r"\1\2", line)       # "15-07- 2004"
                line = re.sub(r"(?<![\d.,])(\d{1,3})\.(\d{3})(?![\d.,])", r"\1,\2", line)  # "161.800" = 161,800
                if LEGACY_SECTION.fullmatch(line):
                    market, group, mode = _legacy_share_section(line), None, None
                    seen_section |= market is not None
                    continue
                up = line.upper()
                if not seen_section and "NOMINA" in up and "OUVERTURE" in up:      # "NOMINA" (2007-10)
                    # 2007-03..2008-02: section / group headings in a scrambled font; the column header is readable
                    if "CHEANCE" in up:                                   # bonds
                        market = None
                    else:
                        market, group, mode = "?", "", "Continu" if "PLUS HAUT" in up else "Fixing"
                    continue
                g = LEGACY_GROUP.search(line)
                if g and "DIVIDENDE" in line.upper():
                    group, mode = g.group(1), g.group(2).capitalize()
                    continue
                if market is None or not re.match(r"\d{1,3}\s+\d", line):
                    continue
                m = LEGACY_ROW.match(line)
                if m and m.group("igroup"):                      # 2016..2021: "NAME Groupe 11 - Continu prices"
                    group, mode = m.group("igroup"), m.group("imode").capitalize()
                if group is None:
                    continue
                if not m:
                    if re.search(NUM, line) and market != "?":   # rows without any price are skipped; in fallback
                        bad.append(line)                         # mode rights / bond tables share the header
                    continue
                nums = [fr_num(x) for x in re.findall(NUM, m.group("nums"))]
                if len(nums) == 1:
                    ref, op, cl, hi, lo = nums[0], None, None, None, None
                elif mode == "Continu" and len(nums) == 5:
                    ref, op, cl, hi, lo = nums
                elif mode == "Fixing" and len(nums) == 3:
                    ref, op, cl, hi, lo = nums[0], nums[1], nums[2], None, None
                elif mode == "Fixing" and len(nums) == 5:                 # 2021: fixing rows print high/low too
                    ref, op, cl, hi, lo = nums
                elif mode == "Continu" and len(nums) == 7:                # 2014: numeric indicator + threshold
                    ref, op, cl, hi, lo = nums[:5]
                    m_seuil = nums[6]
                else:                                                     # blank cells: place by x-position
                    pos = _legacy_by_position(path, pi, int(m.group("no")), len(nums))
                    if pos is None and len(nums) == 2:
                        # 2021-08-30 (last session before OPTIQ): untraded rows print reference + close, as the
                        # ISIN layout does from 2021-08-31 (with H/B the close is the reserved threshold)
                        pos = (nums[0], None, nums[1], None, None)
                    if pos is None:
                        if market != "?":
                            bad.append(line)
                        continue
                    ref, op, cl, hi, lo = pos
                name = m.group("name").strip()
                if market == "?" and re.search(r"\bj\.?\s*\d{2}[-/]\d{2}[-/]\d{4}|\blib\.", name):
                    continue                          # fallback mode: secondary line (new shares, "j 01-01-2007")
                pre = re.match(r"([A-Z0-9][A-Z0-9 .&']{0,14}?)\s+[-–]\s+", name)
                rows.append({"date": date, "no": int(m.group("no")), "name": name,
                             "name_prefix": pre.group(1).strip() if pre else "", "market": market,
                             "group": group, "mode": mode, "nominal": fr_num(m.group("nominal")),
                             "last_dividend": fr_num(m.group("div")) if m.group("div") else "",
                             "last_dividend_date": (lambda d: d if len(d) == 4 else "" if len(d) < 10 else f"{d[6:]}-{d[3:5]}-{d[:2]}")(m.group("divdate"))
                             if m.group("divdate") else "",
                             "ref_price": ref, "open": op, "close": cl, "high": hi, "low": lo,
                             "reservation": m.group("flag") or "",
                             "reservation_price": fr_num(m.group("seuil")) if m.group("seuil") else
                             (m_seuil if len(nums) == 7 else ""),
                             "raw": line})
    return rows, bad


@functools.lru_cache(maxsize=4)
def _page_words(path: str, mtime: float, pi: int):
    import pymupdf
    with pymupdf.open(path) as doc:
        page = doc[pi]
        return page.rect.width, tuple(page.get_text("words"))


def _legacy_by_position(path: Path, pi: int, no: int, n_nums: int):
    """Old-layout row with blank cells (2014: SITS has no high, SIAME only reference/high/low): put each number
    under the column it is printed in. Column x-positions = medians over the complete 5-price rows of the page;
    numbers right of the 'low' column are reservation fields and are ignored. -> (ref, open, close, high, low)"""
    import statistics
    width, words = _page_words(str(path), path.stat().st_mtime, pi)
    lines: list[list] = []                                  # words grouped by baseline, 2 pt tolerance
    for w in sorted(words, key=lambda w: w[3]):
        if lines and abs(lines[-1][0][3] - w[3]) <= 2:
            lines[-1].append(w)
        else:
            lines.append([w])
    num_rx = re.compile(NUM)
    rows = []
    for ws in lines:
        ws.sort(key=lambda w: w[0])
        if not re.fullmatch(r"\d{1,3}", ws[0][4]):
            continue
        prices = []
        for w in ws:
            if w[0] < 0.5 * width:
                continue
            if re.fullmatch(r"[A-Z]", w[4]):                 # réservation flag: prices end here
                break
            if num_rx.fullmatch(w[4]):
                prices.append((w[2], fr_num(w[4])))         # right edge (numbers are right-aligned), value
        rows.append((int(ws[0][4]), prices))
    full = [p[:5] for _, p in rows if len(p) >= 5]          # 7-number rows (2014): first 5 are prices
    if len(full) < 3:
        return None
    cols = [statistics.median(p[k][0] for p in full) for k in range(5)]
    target = next((p for n, p in rows if n == no and len(p) == n_nums), None)
    if not target:
        return None
    tol = 0.03 * width
    out = [None] * 5
    for x, v in target:
        if x > cols[4] + tol:                               # indicator / threshold columns
            continue
        k = min(range(5), key=lambda c: abs(cols[c] - x))
        if abs(cols[k] - x) > tol or out[k] is not None:
            return None
        out[k] = v
    return tuple(out) if out[0] is not None else None


# ---------------------------------------------------------------------------
# 'MARCHE HORS-COTE : LES ENCHERES' page of the bulletin: auctions of UNLISTED companies' shares.
# Columns (header x-positions checked on Bull20260601 / Bull20260731):
#   Valeurs | Nominal | Dernière transaction: Cours, Date | Cours Proposé | Cours Pratiqué | Nombre de Titres |
#   Intermédiaire | Validité de l'offre | Date de Négociation (or "Retirée")
# Sections: TRANSACTIONS REALISEES (trades done) / TRANSACTIONS PROGRAMMEES > OFFRES AVEC CONTREPARTIE /
# OFFRES SANS CONTREPARTIE. Offers often say "(représente 45,15% du capital)" = size of the stake for sale.
# Standing offers are reprinted every day: one row per bulletin, dedupe downstream.
# ---------------------------------------------------------------------------
ANUM = rf"(?:{NUM}|\d{{1,3}}(?:[  ]\d{{3}})*\.\d{{3}})"   # auctions 2018 also write "10.000"
DATE = r"\d{2}[/-]\d{2}[/-]\d{4}"                       # 2021 uses 28-05-2021 too
HC_AUCTION = re.compile(
    rf"^(?P<name>.+?)\s+(?P<nominal>\d{{1,3}}[,.]\d{{1,3}}|\d{{1,3}}|-)\s+"   # nominal < 1000 ("3,5" in 2006)
    rf"(?P<prices>(?:{ANUM}|{DATE})(?:\s+(?:{ANUM}|{DATE}|-))*)\s+"                # "-" = no price (2021)
    rf"(?P<qty>\d+(?: \d{{3}})*)(?:\s+(?P<broker>[^\d]+?))?(?:\s+(?P<validity>{DATE}))?"  # 2013: no broker, 2006: no validity
    rf"(?:\s+(?P<neg>{DATE}|[^\W\d_]+|\d{{2}}-\d{{2}}-\d{{3}}))?\s*$")   # "30-09-216" typo (2016)
HC_SECTIONS = {"TRANSACTIONS REALISEES": "trade", "OFFRES AVEC CONTREPARTIE": "offer_with_counterparty",
               "OFFRES SANS CONTREPARTIE": "offer_without_counterparty"}
HC_FIELDS = ["date", "section", "company", "company_key", "stake_pct", "nominal", "last_price", "last_date", "proposed_price",
             "traded_price", "shares", "broker", "validity", "negotiation_date", "status", "raw"]


def company_key(name: str) -> str:
    """Spelling-insensitive key: 'Sté ... "MARHABA"' == 'SOCIETE ... -MARHABA'; drops a trailing S.A."""
    import unicodedata
    k = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().upper()
    k = re.sub(r"[^A-Z0-9]+", " ", k)
    k = re.sub(r"\bSTE\b", "SOCIETE", k)
    k = re.sub(r"(\s+S\s*A)+\s*$", "", " ".join(k.split()))
    return k.strip()


def _iso(d: str) -> str:
    return f"{d[6:]}-{d[3:5]}-{d[:2]}" if d else ""


def _hc_row(m, date: str, section: str, has_validity: bool = True) -> dict | None:
    toks = re.findall(rf"{DATE}|{ANUM}|(?<!\S)-(?!\S)", m.group("prices"))      # keep "1 000,000" whole
    last_price = last_date = ""
    if len(toks) >= 2 and re.fullmatch(DATE, toks[1]):
        last_price, last_date, toks = fr_num(toks[0]), _iso(toks[1]), toks[2:]
    if any(re.fullmatch(DATE, t) for t in toks) or not 1 <= len(toks) <= 2:
        return None
    nums = [None if t == "-" else fr_num(t) for t in toks]
    name = m.group("name")
    stake = re.search(r"\(\s*(?:repr[ée]sente\s+)?(\d+(?:,\d+)?)\s*%\s*du capital\s*\)", name, re.I)
    neg, validity = m.group("neg") or "", m.group("validity") or ""
    if not has_validity and validity and not neg:            # 2006: no validity column, the date = negotiation
        neg, validity = validity, ""
    company = re.sub(r"\s*\(\s*(?:repr[ée]sente\s+)?\d+(?:,\d+)?\s*%\s*du capital\s*\)", "", name, flags=re.I).strip()
    return {"date": date, "section": section, "company": company, "company_key": company_key(company),
            "stake_pct": float(stake.group(1).replace(",", ".")) if stake else "",
            "nominal": "" if m.group("nominal") == "-" else fr_num(m.group("nominal")),
            "last_price": last_price, "last_date": last_date,
            "proposed_price": "" if nums[0] is None else nums[0],
            "traded_price": nums[1] if len(nums) == 2 and nums[1] is not None else "",
            "shares": int(m.group("qty").replace(" ", "")), "broker": (m.group("broker") or "").strip(),
            "validity": _iso(validity),
            "negotiation_date": _iso(neg) if re.fullmatch(DATE, neg) else "",
            "status": "" if re.fullmatch(DATE, neg) or not neg else neg.lower(), "raw": m.string}


def _split_rows(text: str) -> tuple[list, str]:
    """Two auction rows extracted as one line (2016): cut after a date that is followed by a name, keep the cut
    only if the left part is a complete row. -> (matches, rest that is not a complete row)"""
    out = []
    while True:
        m = HC_AUCTION.match(text)
        if m:
            return out + [m], ""
        for cut in re.finditer(r"(?<=\d{2}-\d{2}-\d{3})\d?\s+(?=[^\W\d_])|(?<=\d{2}/\d{2}/\d{3})\d?\s+(?=[^\W\d_])", text):
            left = HC_AUCTION.match(text[:cut.end()].strip())
            if left:
                out.append(left)
                text = text[cut.end():].strip()
                break
        else:
            return out, text


def parse_hors_cote(path: Path) -> tuple[list[dict], list[str]]:
    """-> (rows, unparsed lines inside the auctions section)"""
    ymd = re.search(r"Bull(\d{8})", path.name, re.I).group(1)
    date = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
    rows, bad, section, inside, carry = [], [], None, False, ""
    has_validity = False
    with _open_text(path) as doc:
        for page in doc:
            for line in page.get_text("text", sort=True).splitlines():
                line = " ".join(line.translate(DASHES).split())
                if not line:
                    continue
                if inside and "VALIDIT" in line.upper():
                    has_validity = True                         # column header (absent in 2006)
                if "LES ENCHERES" in line:
                    inside = True
                    continue
                if not inside or re.search(r"\bPage \d+$", line, re.I):    # page header: "lundi 1er juin 2026 Page 13"
                    continue
                key = next((k for k in HC_SECTIONS if k in line.upper()), None)
                if key:
                    section, carry = HC_SECTIONS[key], ""
                    continue
                if line.upper() == "TRANSACTIONS PROGRAMMEES":
                    section, carry = "offer", ""                  # 2006: offers listed before any sub-heading
                    continue
                if section is None:
                    continue                                       # column headers before the first section
                if re.fullmatch(r"[A-ZÀ-Ý0-9 ’'«»:.,()/-]+", line) and not re.search(r"\d", line) and len(line) > 12:
                    inside = False                                 # next upper-case heading = end of the page
                    continue
                if line.startswith("*"):                          # footnote
                    continue
                line = re.sub(r"\s*_?[a-z^_]+=[a-z^_=]+=?\s*IMPRIMERIE.*$|^_?[a-z^_]+=[a-z^_=]+.*$", "", line)  # font-scrambled footer
                if not line or re.fullmatch(r"IMPRIMERIE(?: DE LA SAGEP.*)?", line):   # footer, not "IMPRIMERIE EL AMINE"
                    continue
                line = re.sub(r"\s+\*\s.*$", "", line)               # "... 31-08-2021 * Opération d'acquisition..."
                found, rest = _split_rows(f"{carry} {line}".strip())
                for m in found:
                    r = _hc_row(m, date, section, has_validity)
                    if r:
                        rows.append(r)
                    else:
                        bad.append(m.string)
                carry = rest                                       # long company names can wrap onto 2 lines
                if len(carry) > 400:
                    bad.append(carry)
                    carry = ""
    if carry:
        bad.append(carry)
    return rows, bad


PARSER_VERSION = 21          # bump when a bulletin parser changes: cached results are then re-computed


def parse_all(path: Path, cache_dir: Path) -> tuple[dict, bool]:
    """All tables of one bulletin, cached in <cache_dir>/<name>.json.gz (key: size, mtime, PARSER_VERSION)."""
    import gzip
    import json
    st = path.stat()
    stamp = [st.st_size, int(st.st_mtime), PARSER_VERSION]
    cache = cache_dir / (path.name.lower() + ".json.gz")
    if cache.exists():
        try:
            d = json.loads(gzip.decompress(cache.read_bytes()))
            if d.get("stamp") == stamp:
                return d, False
        except (OSError, ValueError):
            pass
    try:
        d = {"stamp": stamp, "isin": parse_bulletin(path), "legacy": [], "legacy_bad": []}
        if not d["isin"]:
            d["legacy"], d["legacy_bad"] = parse_bulletin_legacy(path)  # older layout: no ISIN column
        d["hc"], d["hc_bad"] = parse_hors_cote(path)
    except Exception as e:                                  # damaged / partly written PDF: retried next run
        print(f"  ! {path.name}: {type(e).__name__}: {e}")
        return {"isin": [], "legacy": [], "legacy_bad": [], "hc": [], "hc_bad": []}, False
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(gzip.compress(json.dumps(d, ensure_ascii=False).encode()))
    return d, True


def cmd_prices(a, client, cat):
    root = Path(a.out) / "bvmt"
    by_name = {}
    for f in root.rglob("*.pdf"):                              # bulletins/, editions/ or mirror/ folders
        if re.match(r"bull(\d{8})", f.name, re.I):            # Bull20261030.pdf, bull201504141.pdf
            by_name.setdefault(f.name.lower(), f)
    files = [by_name[k] for k in sorted(by_name)]
    cache_dir = root / "parsed_cache"
    out, legacy_out, hc_out = root / "prices.csv", root / "prices_legacy.csv", root / "hors_cote_auctions.csv"
    n = n_leg = n_leg_files = n_hc = n_parsed = 0
    bad, leg_bad, hc_bad = [], [], []
    with out.open("w", encoding="utf-8", newline="") as f, legacy_out.open("w", encoding="utf-8", newline="") as fl, \
            hc_out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(f, ["date", "isin", "ticker", "name", "market", "group", "mode", *COLS, "reservation"])
        wl = csv.DictWriter(fl, LEGACY_FIELDS)
        wh = csv.DictWriter(fh, HC_FIELDS)
        for x in (w, wl, wh):
            x.writeheader()
        from concurrent.futures import ProcessPoolExecutor
        workers = max(1, min(3, (os.cpu_count() or 2) - 1))
        with ProcessPoolExecutor(workers) as ex:                # 3 bulletins at a time; output order kept
            results = list(ex.map(parse_all, files, [cache_dir] * len(files), chunksize=8))
        for k, (p, (d, fresh)) in enumerate(zip(files, results), 1):
            n_parsed += fresh
            if d["isin"]:
                w.writerows(d["isin"])
                n += len(d["isin"])
            elif d["legacy"]:
                wl.writerows(d["legacy"])
                n_leg += len(d["legacy"])
                n_leg_files += 1
            else:
                bad.append(p.name)
            leg_bad += [f"{p.name}: {x}" for x in d["legacy_bad"]]
            wh.writerows(d["hc"])
            n_hc += len(d["hc"])
            hc_bad += [f"{p.name}: {x}" for x in d["hc_bad"]]
    print(f"{len(files)} bulletins ({n_parsed} newly parsed, others from {cache_dir.name}/)")
    print(f"{n} price rows from {len(files) - n_leg_files - len(bad)} bulletins (ISIN layout) -> {out}")
    if n_leg_files:
        print(f"{n_leg} price rows from {n_leg_files} bulletins (older layout, no ISIN) -> {legacy_out}")
    for label, lst in (("share lines of older bulletins", leg_bad), ("lines in the auctions section", hc_bad)):
        if lst:
            print(f"  {len(lst)} {label} not understood, e.g.:")
            for x in lst[:5]:
                print("   ", x[:160])
    if bad:
        print(f"  {len(bad)} bulletins gave no rows in either layout (check one): {bad[:5]}")
    print(f"{n_hc} unlisted-company auction rows -> {hc_out}")
    print("  note: bulletins carry prices but not volumes; get volumes from the 'historique' page (see probe.py)")
    if n:
        infer_columns(out)
    from .bvmt_pricehist import build as build_history     # both layouts -> prices_history.csv
    build_history(Path(a.out))


def infer_columns(prices_csv: Path):
    """Identify the meaning of c1..c6 from the data:
    reference(t+1) == close(t) for the same security; high >= every traded price; low <= every traded price."""
    import pandas as pd
    df = pd.read_csv(prices_csv).sort_values(["isin", "date"])
    if df.date.nunique() < 2:
        print("  need at least 2 bulletin dates to infer columns")
        return
    nxt = df.groupby("isin")[COLS].shift(-1)
    best, score = None, 0.0
    for ref in COLS:
        for close in COLS:
            if ref == close:
                continue
            ok = (nxt[ref] - df[close]).abs() < 1e-6
            frac = ok[nxt[ref].notna()].mean()
            if frac > score:
                best, score = (ref, close), frac
    ref, close = best
    others = [c for c in COLS if c != ref]
    high = max(others, key=lambda c: (df[c] >= df[others].max(axis=1) - 1e-9).mean())
    low = min(others, key=lambda c: -(df[c] <= df[others].min(axis=1) + 1e-9).mean())
    print(f"  inferred: reference={ref} (matches previous close in {score:.0%} of cases), close={close}, "
          f"high={high}, low={low}")
    print("  check this against one printed bulletin, then rename the columns in your analysis code")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["issuers", "diff", "filings", "bulletins", "prices", "notices", "indices",
                                        "calendar", "news", "editions", "esg", "devises", "mirror"])
    ap.add_argument("--out", default="raw")
    ap.add_argument("--start", type=int, default=0, help="first listing page (0 = newest)")
    ap.add_argument("--max-pages", type=int, default=1000)
    ap.add_argument("--since", default=None, help="YYYY-MM-DD: skip older documents")
    ap.add_argument("--types", default="ef,ago,communique,capital,dividend",
                    help="filings: comma list of ef,indicators,ago,capital,dividend,esg,communique,other ('' = all)")
    ap.add_argument("--snapshot", default=None, help="issuers: snapshot name (default: today's date)")
    ap.add_argument("--only", default=None, help="issuers: regex on issuer URL (e.g. 'atb|biat')")
    ap.add_argument("--debug", action="store_true", help="issuers: print every table found on each page")
    ap.add_argument("--old", default=None, help="diff: old snapshot name")
    ap.add_argument("--new", default=None, help="diff: new snapshot name")
    ap.add_argument("--min-change", type=float, default=0.5, help="diff: min stake change in points")
    ap.add_argument("--per-company", action="store_true", help="filings: walk each company's own listing")
    ap.add_argument("--categories", default=None,
                    help="filings: category ids or tiers from the French listing, e.g. '1' (ownership events), "
                         "'1,2' (+ general meetings), '1,2,3' (+ annual financial statements), '4' (the rest: "
                         "communiqués, half-year statements, press releases, quarterly indicators...), or '3329,3320'")
    ap.add_argument("--full", action="store_true", help="filings --categories: walk every page even if indexed")
    ap.add_argument("--retry-missing", action="store_true",
                    help="filings --categories: first re-try indexed cards that have no file yet")
    ap.add_argument("--min-free-gb", type=float, default=2.0, help="filings --categories: stop below this free disk")
    ap.add_argument("--no-files", dest="files", action="store_false", help="listing commands: don't download PDFs")
    ap.add_argument("--series", default=None, help="editions: bulletin,market_overview,weekly,monthly")
    ap.add_argument("--from-index", action="store_true",
                    help="editions: download the files of bvmt/editions_index.csv (made with --no-files)")
    ap.add_argument("--depth", type=int, default=6, help="mirror: link depth from the section seeds")
    ap.add_argument("--max-pages-total", type=int, default=20000, help="mirror: page budget")
    ap.add_argument("--max-listing-pages", type=int, default=1000, help="mirror: highest ?page=N followed")
    ap.add_argument("--nodes", action="store_true", help="mirror: also fetch /node/<id> detail pages")
    ap.add_argument("--lang", default="/en", help="'/en' (default, parsers know these labels), '' French, '/ar'")
    ap.add_argument("--delay", type=float, default=1.5)
    ap.add_argument("--base", default=None, help="override site root (testing)")
    a = ap.parse_args()
    global BASE
    if a.base:
        BASE = a.base.rstrip("/")
    client = PoliteClient(delay=a.delay)
    cat = Catalog(Path(a.out) / "catalog.csv")
    cmds = {"issuers": cmd_issuers, "diff": cmd_diff, "filings": cmd_filings, "bulletins": cmd_bulletins,
            "prices": cmd_prices}
    cmds.update({n: _sections(n) for n in ("notices", "indices", "calendar", "news", "editions", "esg", "devises", "mirror")})
    cmds[a.command](a, client, cat)


if __name__ == "__main__":
    main()
