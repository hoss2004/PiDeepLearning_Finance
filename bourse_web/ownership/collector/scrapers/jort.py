"""JORT legal notices (Annonces légales) via jort.tn: the corporate life of every Tunisian company,
listed or not: incorporations (with shareholders), capital changes, share transfers, appointments of
managers / directors / auditors, mergers, dissolutions. This is how unlisted subsidiaries and
holding companies enter the graph, with dates.

jort.tn is an independent archive of the official gazette (source: Imprimerie Officielle, iort.tn).
It exposes, per its docs (docs.jort.tn):
  PDFs        https://lake.jort.tn/{collection}/{lang}/{year}/{NNN}.pdf
  OCR text    https://ocr.jort.tn/{collection}/{lang}/{year}/{NNN}.md   ('<!-- page:N -->' markers)
  search API  https://api.jort.tn/search?q=...&collection=annonces-legales&year_from=&year_to=&limit=&offset=
  catalog     https://index.jort.tn/catalog
  issue pages https://jort.tn/view/annonces-legales/fr/{year}/{NNN}/  (one link per notice, with title)
Only French text is OCR'd/indexed so far; the Arabic text is the authoritative version.
It is run by one person: keep the delay, fetch each file once, and for a full bulk copy
ask the maintainer first (jort.tn/contact).

Commands
  issues   list issues for years                 -> raw/jort/issues.csv
  fetch    download OCR text (+ issue pages)     -> raw/jort/ocr/..., raw/jort/view/...
  search   find notices mentioning names (API)   -> raw/jort/search_hits.csv (+ --fetch those issues)
  split    cut issues into individual notices, classify events, extract identifiers
                                                 -> raw/jort/notices.jsonl, notices.csv
  select   keep notices for the extraction LLM   -> raw/jort/selected.jsonl (+ manifest entry)

Examples
  python -m ownership.collector.scrapers.jort issues --years 2015-2026
  python -m ownership.collector.scrapers.jort issues --years 2004-2026 --from-catalog      (one request: the catalog lists every issue)
  python -m ownership.collector.scrapers.jort fetch  --years 2024-2026
  python -m ownership.collector.scrapers.jort search --names-file names.txt --years 2010-2026 --fetch
  python -m ownership.collector.scrapers.jort split
  python -m ownership.collector.scrapers.jort select --events constitution,share_transfer,capital_increase,appointment,merger
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from .common import PoliteClient, links

SITE, API, OCR, LAKE, INDEX = ("https://jort.tn", "https://api.jort.tn", "https://ocr.jort.tn",
                               "https://lake.jort.tn", "https://index.jort.tn")
COLLECTION = "annonces-legales"

# ---------------------------------------------------------------------------
# notice anatomy
# ---------------------------------------------------------------------------
# IORT reference printed with each notice, e.g. 2025R03732SANB2 (year, letter, number, category code)
# IORT reference that ends (or starts) every notice: "2025R00772SANB3", "2014 G 03686 SRLB1"; from 2011 also with a DIGIT in
# the 5th place, written without spaces ("2025400837VEPA2"): missed before 2026-11-15, so up to 15 % of the notices of an
# issue carried the next notice(s) with them (a bankruptcy notice printed after Banque Zitouna's board notice was read as
# Banque Zitouna's)
REF = re.compile(r"\b((?:19|20)\d{2})(?:\s?([A-Z])\s?|(\d)(?=\d{4,6}[A-Z]))(\d{4,6})\s?([A-Z]{2,6}\s?\d)\b")
PAGE = re.compile(r"<!--\s*page:\s*(\d+)\s*-->")
SECTIONS = [
    ("Sociétés anonymes", r"soci[ée]t[ée]s?\s+anonymes"),
    ("Autres sociétés", r"autres\s+soci[ée]t[ée]s"),
    ("Gestion de sociétés", r"gestion\s+de\s+soci[ée]t[ée]s"),
    ("Constitution de sociétés", r"constitutions?\s+de\s+soci[ée]t[ée]s"),
    ("Fonds de commerce", r"fonds\s+de\s+commerce"),
    ("Actes judiciaires", r"actes\s+judiciaires"),
    ("Avis aux créanciers", r"avis\s+aux\s+cr[ée]anciers"),
    ("Convocations", r"convocations?"),
    ("Associations", r"associations"),
    ("Avis au public", r"avis\s+au\s+public"),
    ("Divers", r"^\W*divers\W*$"),
]
EVENTS = {
    "constitution": r"\bconstitution\b|avis de constitution|cr[ée]ation d.une soci[ée]t[ée]",
    "capital_increase": r"augmentation\s+(?:du|de)\s+(?:son\s+)?capital",
    "capital_reduction": r"r[ée]duction\s+(?:du|de)\s+(?:son\s+)?capital",
    "share_transfer": r"cession\s+(?:de|des|d.)\s*(?:\d[\d .]*\s+)?(?:parts|actions)|transferts?\s+(?:de|des)\s+(?:parts|actions)|"
                      r"c[èe]de\s+(?:et\s+transporte\s+)?.{0,40}(?:parts|actions)",
    "appointment": r"\bnomination|d[ée]signation|renouvellement\s+(?:du|des)\s+mandats?|d[ée]mission|r[ée]vocation|cooptation|"
                   r"nouveau\s+g[ée]rant|composition\s+du\s+conseil|pr[ée]sident\s+directeur\s+g[ée]n[ée]ral|"
                   r"directeur\s+g[ée]n[ée]ral|direction\s+g[ée]n[ée]rale|int[ée]rim",
    "auditor": r"commissaires?\s+aux\s+comptes",
    "registered_office": r"transfert\s+(?:du|de)\s+(?:son\s+)?si[èe]ge",
    "merger": r"\bfusion|absorption|scission|apport\s+partiel",
    "dissolution": r"dissolution|liquidat|cl[ôo]ture\s+de\s+(?:la\s+)?liquidation|radiation",
    "transformation": r"transformation\s+(?:de\s+la\s+soci[ée]t[ée]|en\s+soci[ée]t[ée])",
    "name_change": r"changement\s+de\s+(?:la\s+)?d[ée]nomination|modification\s+de\s+la\s+d[ée]nomination",
    "bylaws_change": r"modification\s+des\s+statuts|mise\s+en\s+harmonie",
    "business_sale": r"vente\s+(?:d.un|du)\s+fonds|location[- ]g[ée]rance|cession\s+d.une\s+unit[ée]",
    "general_meeting": r"assembl[ée]e\s+g[ée]n[ée]rale|(?-i:\bA\.?\s?G\.?\s?[OE]\b)|homologation\s+de\s+r[ée]solutions",
    # banks / insurers listing customers with dormant accounts (Finance Act 2025, art. 43): lists of private persons
    "dormant_accounts": r"(?:article|art\.?|fasl|فصل)\s*43\b.{0,200}(?:loi\s+de\s+finances|finances)|comptes?\s+(?:inactifs|dormants)|"
                        r"n.ont\s+(?:enregistr[ée]|fait\s+l.objet\s+d).{0,40}(?:aucune\s+op[ée]ration|aucun\s+mouvement)",
    "insolvency": r"faillite|redressement|r[èe]glement\s+judiciaire|sauvegarde",
}
EVENT_RX = {k: re.compile(v, re.I) for k, v in EVENTS.items()}
LEGAL_FORMS = r"S\.?\s?A\.?\s?R\.?\s?L|S\.?\s?U\.?\s?A\.?\s?R\.?\s?L|S\.?\s?A\.?\s?S|S\.?\s?A|SNC|SCS|SCA|soci[ée]t[ée]\s+anonyme|" \
              r"soci[ée]t[ée]\s+[àa]\s+responsabilit[ée]\s+limit[ée]e|soci[ée]t[ée]\s+civile"
MF = re.compile(r"\b(\d{7}\s?[A-Z])(?:\s*/\s*([A-Z])\s*/\s*([A-Z])\s*/\s*(\d{3}))?\b")
UNIQUE_ID = re.compile(r"identifiant\s+unique\s*(?:n°|:)?\s*:?\s*(\d{7}\s?[A-Z])", re.I)
# labelled IU / tax number, also the old 6-digit ones and "1403552/B", "633369 B", "1118507DAM000", "0024515/C"
LABELLED_ID = re.compile(r"(?i:\bidentifiant\s+unique(?:\s*\(?R\.?\s?N\.?\s?E\.?\)?)?|\bI\.\s?U\b\.?|\bIU\b|\bR\.N\.E\b|"
                         r"\bmatricule\s+fiscale?|\bM\.\s?F\b\.?|\bMF\b|\bcode\s+T\.?\s?V\.?\s?A\b\.?|\bidentifiant\s+fiscal)"
                         r"[^0-9A-Za-z]{0,12}(?i:n°|no)?[^0-9A-Za-z]{0,6}(\d{6,7})\s?[/.\- ]?\s?([A-Z])(?![a-z])")
CAPITAL = re.compile(r"au\s+capital\s+(?:social\s+)?(?:de\s+)?([\d][\d ., ]*)\s*(dinars|DT|TND|D\b)", re.I)
COMPANY = re.compile(rf"(?:soci[ée]t[ée]|st[ée])\s+[«\"“]?\s*([A-Z0-9][A-Z0-9 &'’\.\-]{{2,80}}?)\s*[»\"”]?\s*(?:,|\(|{LEGAL_FORMS}|au\s+capital)", re.I)
FR_MONTHS = {m: i for i, m in enumerate(["janvier", "fevrier", "mars", "avril", "mai", "juin", "juillet", "aout",
                                         "septembre", "octobre", "novembre", "decembre"], 1)}
FR_DATE = re.compile(r"\b(\d{1,2})(?:er)?\s+(janvier|f[ée]vrier|mars|avril|mai|juin|juillet|ao[uû]t|septembre|octobre|novembre|d[ée]cembre)\s+((?:19|20)\d{2})\b", re.I)


def fr_date(text: str) -> str:
    m = FR_DATE.search(text or "")
    if not m:
        return ""
    month = m.group(2).lower().replace("é", "e").replace("û", "u")
    return f"{m.group(3)}-{FR_MONTHS[month]:02d}-{int(m.group(1)):02d}"


def parse_amount(s: str) -> float | None:
    """'150.000.000' / '34 513 514' / '1.000.000,000' (millimes after a comma) / '150․000' (odd dot chars) -> float."""
    s = (s or "").strip()
    m = re.match(r"^(.*?),(\d{1,3})\s*$", s)       # last comma + 1-3 digits = decimals (millimes)
    whole, dec = (m.group(1), m.group(2)) if m else (s, "")
    digits = re.sub(r"\D", "", whole)
    return float(digits + ("." + dec if dec else "")) if digits else None


def norm_ref(*parts) -> str:
    return re.sub(r"\s+", "", "".join(p or "" for p in parts)).upper()


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def years_arg(s: str) -> list[int]:
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def cmd_issues(a, client):
    rows = []
    for y in ([] if a.from_catalog else years_arg(a.years)):
        soup = client.soup(f"{SITE}/browse/{COLLECTION}/{y}/")
        found = set()
        if soup is not None:
            for href, _ in links(soup, SITE, rf"/view/{COLLECTION}/{a.lang}/{y}/(\d{{3}})/?$"):
                found.add(int(re.search(r"/(\d{3})/?$", href).group(1)))
        print(f"  {y}: {len(found)} issues ({a.lang})")
        rows += [{"collection": COLLECTION, "lang": a.lang, "year": y, "issue": f"{n:03d}"} for n in sorted(found)]
    if not rows and (a.catalog or a.from_catalog):
        print("  issues from the catalog (index.jort.tn/catalog, one request)")
        r = client.get(f"{INDEX}/catalog")
        if r is not None and r.status_code == 200:
            (Path(a.out) / "jort").mkdir(parents=True, exist_ok=True)
            (Path(a.out) / "jort" / "catalog.json").write_bytes(r.content)
            for m in re.finditer(rf"/{COLLECTION}/{a.lang}/(\d{{4}})/(\d{{3}})\.pdf", r.text):
                if int(m.group(1)) in years_arg(a.years):
                    rows.append({"collection": COLLECTION, "lang": a.lang, "year": int(m.group(1)), "issue": m.group(2)})
    out = Path(a.out) / "jort"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "issues.csv", rows, ["collection", "lang", "year", "issue"], append=True)
    print(f"{len(rows)} issues -> {out / 'issues.csv'}")


def fetch_issue(client, out: Path, lang: str, year: int | str, issue: str, view: bool, pdf: bool) -> bool:
    rel = Path(COLLECTION) / lang / str(year)
    md = out / "ocr" / rel / f"{issue}.md"
    ok = md.exists()
    if not ok:
        r = client.get(f"{OCR}/{COLLECTION}/{lang}/{year}/{issue}.md")
        if r is not None and r.status_code == 200 and r.text.strip():
            md.parent.mkdir(parents=True, exist_ok=True)
            md.write_text(r.text, encoding="utf-8")
            ok = True
    if view:
        vh = out / "view" / rel / f"{issue}.html"
        if not vh.exists():
            r = client.get(f"{SITE}/view/{COLLECTION}/{lang}/{year}/{issue}/")
            if r is not None and r.status_code == 200:
                vh.parent.mkdir(parents=True, exist_ok=True)
                vh.write_bytes(r.content)
    if pdf:
        p = out / "pdf" / rel / f"{issue}.pdf"
        if not p.exists():
            r = client.get(f"{LAKE}/{COLLECTION}/{lang}/{year}/{issue}.pdf")
            if r is not None and r.status_code == 200 and r.content.startswith(b"%PDF"):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(r.content)
    return ok


def cmd_fetch(a, client):
    out = Path(a.out) / "jort"
    issues = read_csv(out / "issues.csv")
    wanted = set(years_arg(a.years)) if a.years else None
    todo = [r for r in issues if (not wanted or int(r["year"]) in wanted) and r["lang"] == a.lang]
    if a.max_issues:
        todo = todo[:a.max_issues]
    print(f"{len(todo)} issues to fetch")
    n_ok = 0
    for i, r in enumerate(todo, 1):
        n_ok += fetch_issue(client, out, r["lang"], r["year"], r["issue"], not a.no_view, a.pdf)
        if i % 25 == 0:
            print(f"  {i}/{len(todo)}")
    print(f"OCR text available for {n_ok}/{len(todo)} issues under {out / 'ocr'}")


def cmd_search(a, client):
    names = list(a.name or [])
    if a.names_file:
        names += [l.strip() for l in Path(a.names_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    ys = years_arg(a.years) if a.years else None
    out = Path(a.out) / "jort"
    out.mkdir(parents=True, exist_ok=True)
    hits, refused = [], False
    for name in names:
        if refused:
            break
        offset, got = 0, 0
        while True:
            params = {"q": f'"{name}"', "collection": COLLECTION, "lang": a.lang, "limit": 100, "offset": offset,
                      "sort": "oldest"}
            if ys:
                params.update(year_from=ys[0], year_to=ys[-1])
            r = client.get(f"{API}/search", params=params, headers={"Accept": "application/json"})
            if r is None or r.status_code != 200:
                code = r.status_code if r is not None else "no response"
                print(f"  ! search failed for {name!r}: {code}")
                if code in (401, 403, 429):
                    refused = True
                break
            data = r.json()
            results = data.get("results") or data.get("hits") or data.get("items") or (data if isinstance(data, list) else [])
            for h in results:
                hits.append({"query": name, "year": h.get("year"), "issue": str(h.get("issue", "")).zfill(3),
                             "page": h.get("page"), "lang": h.get("lang") or h.get("language") or a.lang,
                             "pdf_url": h.get("pdf_url", ""), "md_url": h.get("md_url", ""),
                             "snippet": re.sub(r"</?mark>", "", h.get("snippet", ""))[:300]})
            got += len(results)
            total = data.get("total") if isinstance(data, dict) else None
            if not results or len(results) < 100 or (total is not None and got >= total) or got >= a.max_hits:
                break
            offset += 100
        print(f"  {name!r}: {got} hits")
    if refused:
        print("  the search API (api.jort.tn) refused the request. It may be reserved for the website itself.")
        if a.fallback_full:
            print("  fallback: listing and downloading every issue of the years, then searching the text locally")
            if not a.years:
                raise SystemExit("--years is required for the fallback")
            cmd_issues(a, client)
            cmd_fetch(a, client)
            return cmd_find(a, client)
        print("  options: re-run with --fallback-full (downloads all issues of --years, ~2 requests per issue), "
              "or ask the maintainer (jort.tn/contact) about API access")
        raise SystemExit(2)
    write_csv(out / "search_hits.csv", hits, ["query", "year", "issue", "page", "lang", "pdf_url", "md_url", "snippet"])
    print(f"{len(hits)} hits -> {out / 'search_hits.csv'}")
    if a.fetch:
        issues = {(h["lang"], str(h["year"]), h["issue"]) for h in hits if h["year"]}
        print(f"fetching {len(issues)} issues referenced by the hits")
        for lang, y, n in sorted(issues):
            fetch_issue(client, out, lang, y, n, not a.no_view, a.pdf)
        write_csv(out / "issues.csv", [{"collection": COLLECTION, "lang": l, "year": y, "issue": n} for l, y, n in issues],
                  ["collection", "lang", "year", "issue"], append=True)


def cmd_find(a, client):
    """Search the downloaded issue texts locally (no API): same output as `search`."""
    names = list(a.name or [])
    if a.names_file:
        names += [l.strip() for l in Path(a.names_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    out = Path(a.out) / "jort"
    files = sorted((out / "ocr" / COLLECTION).rglob("*.md"))
    ys = set(years_arg(a.years)) if a.years else None
    pats = [(n, re.compile(r"\b" + re.escape(n).replace(r"\ ", r"\s+") + r"\b", re.I)) for n in names]
    hits = []
    for f in files:
        lang, year, issue = f.parts[-3], f.parts[-2], f.stem
        if ys and int(year) not in ys:
            continue
        page = 1
        for line in f.read_text(encoding="utf-8").splitlines():
            pm = PAGE.search(line)
            if pm:
                page = int(pm.group(1))
                continue
            for n, rx in pats:
                if rx.search(line):
                    hits.append({"query": n, "year": year, "issue": issue, "page": page, "lang": lang,
                                 "pdf_url": f"{LAKE}/{COLLECTION}/{lang}/{year}/{issue}.pdf",
                                 "md_url": f"{OCR}/{COLLECTION}/{lang}/{year}/{issue}.md", "snippet": line.strip()[:300]})
    write_csv(out / "search_hits.csv", hits, ["query", "year", "issue", "page", "lang", "pdf_url", "md_url", "snippet"])
    per = Counter(h["query"] for h in hits)
    print(f"searched {len(files)} downloaded issues: {len(hits)} hits for {len(per)}/{len(names)} names -> {out / 'search_hits.csv'}")


# ---------------------------------------------------------------------------
# split issues into notices
# ---------------------------------------------------------------------------
def view_metadata(html_path: Path, lang: str, year: str, issue: str) -> dict[str, dict]:
    """Per-notice links on the issue page: /view/annonces-legales/fr/2026/001/2025r03732sanb2/ + row text."""
    if not html_path.exists():
        return {}
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html_path.read_bytes(), "lxml")
    meta = {}
    rx = rf"/view/{COLLECTION}/{lang}/{year}/{issue}/([a-z0-9]+)/?$"
    for href, ctx in links(soup, SITE, rx):
        slug = re.search(rx, href).group(1)
        m = REF.search(slug.upper())
        key = norm_ref(*m.groups()) if m else slug.upper()
        meta[key] = {"url": href, "listing_text": ctx}
    return meta


def _is_title(line: str) -> bool:
    t = line.strip("#*_ \t").strip()
    if not t or PAGE.search(line):
        return False
    letters = [c for c in t if c.isalpha()]
    return line.lstrip().startswith("#") or (len(letters) >= 6 and sum(c.isupper() for c in letters) >= 0.8 * len(letters))


def ref_position(lines: list[str]) -> str:
    """Is the IORT reference printed at the END of each notice (next line = new title)
    or at the START (previous line = title)? Majority vote over the issue."""
    end = start = 0
    idx = [i for i, l in enumerate(lines) if REF.search(l)]
    for i in idx:
        nxt = next((l for l in lines[i + 1:i + 4] if l.strip() and not PAGE.search(l)), "")
        prv = next((l for l in reversed(lines[max(0, i - 3):i]) if l.strip() and not PAGE.search(l)), "")
        end += _is_title(nxt)
        start += _is_title(prv)
    return "start" if start > end else "end"


def split_markdown(md: str, position: str = "auto") -> list[dict]:
    lines = md.splitlines()
    position = ref_position(lines) if position == "auto" else position
    notices, buf, page, section, start_page, cur_ref = [], [], 1, "", 1, None

    def flush(ref):
        text = "\n".join(buf).strip()
        if len(text) > 40 and (ref or not all(_is_boilerplate(l) for l in buf)):
            notices.append({"ref": ref or "", "page": start_page, "section": section, "text": text})

    for i, line in enumerate(lines):
        pm = PAGE.search(line)
        if pm:
            page = int(pm.group(1))
            continue
        bare = line.strip("#*_ \t").strip()
        if bare and len(bare) < 60 and not REF.search(line):
            for name, rx in SECTIONS:
                if re.search(rx, bare, re.I) and (line.lstrip().startswith("#") or bare.isupper() or len(bare) < 30):
                    section = name
                    break
        m = REF.search(line)
        if m and position == "start":
            # the title usually sits just above the reference: move it into the new notice
            carry = []
            while buf and (not buf[-1].strip() or _is_title(buf[-1])) and len(carry) < 3:
                carry.insert(0, buf.pop())
            flush(cur_ref)
            buf, cur_ref, start_page = carry, norm_ref(*m.groups()), page
            buf.append(line)
            continue
        if not "".join(buf).strip():
            start_page = page
        buf.append(line)
        if m and position == "end":
            flush(norm_ref(*m.groups()))
            buf = []
    flush(cur_ref if position == "start" else None)
    return notices


GAZETTE_HEADER = re.compile(r"journal officiel|annonces l[ée]gales\s*[—–-]|^\W*N°\s*\d+\W*$", re.I)


def _is_boilerplate(line: str) -> bool:
    bare = line.strip("#*_ \t").strip()
    return (not bare or PAGE.search(line) is not None or REF.search(bare) is not None or GAZETTE_HEADER.search(bare) is not None
            or any(re.fullmatch(rf"\W*(?:{rx})\W*", bare, re.I) for _, rx in SECTIONS))


def enrich(n: dict) -> dict:
    text = n["text"]
    head = "\n".join(text.splitlines()[:8])
    title = next((l.strip("#*_ ").strip() for l in text.splitlines() if not _is_boilerplate(l)), "")
    n["title"] = title[:200]
    n["events"] = [k for k, rx in EVENT_RX.items() if rx.search(title) or rx.search(text[:1500])]
    cm = COMPANY.search(head) or COMPANY.search(text[:800])
    n["company"] = " ".join(cm.group(1).split()).strip(" -.") if cm else ""
    if not n["company"]:
        m = re.search(r"[—–-]\s*([A-Z0-9][A-Z0-9 &'\.\-]{2,80})$", title)
        n["company"] = m.group(1).strip() if m else ""
    um = UNIQUE_ID.search(text)
    mfm = MF.search(text)
    lm = LABELLED_ID.search(text)
    n["unique_id"] = (um.group(1) if um else f"{lm.group(1).zfill(7)}{lm.group(2)}" if lm else
                      (mfm.group(1) if mfm else "")).replace(" ", "")
    capm = CAPITAL.search(text)
    n["capital_tnd"] = parse_amount(capm.group(1)) if capm else None
    n["dates_mentioned"] = sorted({fr_date(m.group(0)) for m in FR_DATE.finditer(text)} - {""})[:10]
    return n


def cmd_split(a, client):
    out = Path(a.out) / "jort"
    files = sorted((out / "ocr" / COLLECTION).rglob("*.md"))
    all_rows, counts = [], Counter()
    for md_path in files:
        lang, year, issue = md_path.parts[-3], md_path.parts[-2], md_path.stem
        md = md_path.read_text(encoding="utf-8")
        pub_date = fr_date(md[:3000])
        meta = view_metadata(out / "view" / COLLECTION / lang / year / f"{issue}.html", lang, year, issue)
        for k, n in enumerate(split_markdown(md), 1):
            n = enrich(n)
            m = meta.get(n["ref"], {})
            row = {"id": f"{year}-{issue}-{lang}-{n['ref'] or k}", "year": int(year), "issue": issue, "lang": lang,
                   "published": pub_date, **n,
                   "notice_url": m.get("url") or f"{SITE}/view/{COLLECTION}/{lang}/{year}/{issue}/",
                   "pdf_page_url": f"{SITE}/pdf/{COLLECTION}/{lang}/{year}/{issue}/?page={n['page']}",
                   "listing_text": m.get("listing_text", "")}
            all_rows.append(row)
            counts.update(n["events"] or ["unclassified"])
    with (out / "notices.jsonl").open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cols = ["id", "published", "year", "issue", "page", "ref", "section", "company", "unique_id", "capital_tnd",
            "events", "title", "notice_url"]
    write_csv(out / "notices.csv", [{**{k: r.get(k) for k in cols}, "events": ";".join(r["events"])} for r in all_rows], cols)
    with_ref = sum(1 for r in all_rows if r["ref"])
    print(f"{len(files)} issues -> {len(all_rows)} notices ({with_ref} with an IORT reference) -> {out / 'notices.jsonl'}")
    print("  events:", dict(counts.most_common()))


def cmd_select(a, client):
    out = Path(a.out) / "jort"
    events = set(a.events.split(",")) if a.events else None
    names = [n.strip().upper() for n in (Path(a.names_file).read_text(encoding="utf-8").splitlines() if a.names_file else []) if n.strip()]
    kept = []
    with (out / "notices.jsonl").open(encoding="utf-8") as f:
        for line in f:
            n = json.loads(line)
            if events and not events & set(n["events"]):
                continue
            if names and not any(x in n["text"].upper() for x in names):
                continue
            kept.append(n)
    with (out / "selected.jsonl").open("w", encoding="utf-8") as f:
        for n in kept:
            f.write(json.dumps(n, ensure_ascii=False) + "\n")
    print(f"{len(kept)} notices selected -> {out / 'selected.jsonl'}")
    print('  add to your manifest: {"file": "jort/selected.jsonl", "kind": "jort"}')


# ---------------------------------------------------------------------------
def read_csv(p: Path) -> list[dict]:
    if not p.exists():
        raise SystemExit(f"missing {p}: run the previous step first")
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(p: Path, rows: list[dict], cols: list[str], append: bool = False):
    p.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if append and p.exists():
        existing = read_csv(p)
    seen, merged = set(), []
    for r in existing + rows:
        key = tuple(str(r.get(c, "")) for c in cols)
        if key not in seen:
            seen.add(key)
            merged.append(r)
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(merged)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["issues", "fetch", "search", "find", "split", "select"])
    ap.add_argument("--out", default="raw")
    ap.add_argument("--years", default=None, help="e.g. 2015-2026 or 2019,2020")
    ap.add_argument("--lang", default="fr", help="fr (OCR'd) or ar")
    ap.add_argument("--catalog", action="store_true", help="issues: fall back to index.jort.tn/catalog")
    ap.add_argument("--from-catalog", action="store_true",
                    help="issues: list issues from index.jort.tn/catalog only (1 request, no browse pages)")
    ap.add_argument("--no-view", action="store_true", help="fetch: skip issue pages (loses per-notice links)")
    ap.add_argument("--pdf", action="store_true", help="fetch: also download PDFs (large)")
    ap.add_argument("--name", action="append", help="search: a company/person name (repeatable)")
    ap.add_argument("--names-file", default=None, help="search/select: one name per line")
    ap.add_argument("--max-hits", type=int, default=2000)
    ap.add_argument("--max-issues", type=int, default=None, help="fetch: stop after N issues (testing)")
    ap.add_argument("--fallback-full", action="store_true",
                    help="search: if the search API refuses, download all issues of --years and search them locally")
    ap.add_argument("--fetch", action="store_true", help="search: download the issues that matched")
    ap.add_argument("--events", default=None, help="select: comma list of event types")
    ap.add_argument("--delay", type=float, default=2.0)
    ap.add_argument("--base", default=None, help="testing: one root for site/api/ocr/lake/index")
    a = ap.parse_args()
    global SITE, API, OCR, LAKE, INDEX
    if a.base:
        b = a.base.rstrip("/")
        SITE, API, OCR, LAKE, INDEX = b, b + "/api", b + "/ocr", b + "/lake", b + "/index"
    if a.command in ("issues",) and not a.years:
        raise SystemExit("--years is required")
    client = PoliteClient(delay=a.delay)
    client.s.headers.update({"Referer": SITE + "/", "Origin": SITE, "Accept": "application/json, text/html;q=0.9, */*;q=0.8"})
    {"issues": cmd_issues, "fetch": cmd_fetch, "search": cmd_search, "split": cmd_split,
     "select": cmd_select, "find": cmd_find}[a.command](a, client)


if __name__ == "__main__":
    main()
