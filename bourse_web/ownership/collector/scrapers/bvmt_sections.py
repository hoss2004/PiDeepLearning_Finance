"""Remaining sections of tunis-stockexchange.com, plus a full-site mirror.

  indices    /composition          TUNINDEX / TUNINDEX20 constituents with admissible shares, FREE FLOAT %,
                                   cap factor; sector index membership (ICB)        -> index_composition.csv
  calendar   /assemblee-dividende  OGM / EGM / ex-dividend events per company       -> calendar.csv
  notices    /avis-decisions       exchange notices: suspensions, resumptions, capital increases,
                                   tender offers, listings / delistings (shock events) -> notices.csv
  news       /actualites-bourse    market news, financial disclosures, press releases -> news.csv
  editions   /editions-statistique all four series: daily bulletin, daily market overview,
                                   weekly and monthly letters                        -> PDFs
  esg        /reporting-esg-societes-cotees                                          -> PDFs
  devises    /historique-devises   TUNINDEX (2005-09..) and TUNINDEX20 (2006-12..) daily, in TND/USD/EUR
                                   (embedded chart data; ends ~2025-09, indices_recap continues) -> index_history_devises.csv
  mirror     the whole public site: every internal HTML page reachable by links + every linked file,
             with site_inventory.csv (url, kind, section, title, status). Use it to be sure nothing
             linked is missed, and to find sections the dedicated commands don't parse yet.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, deque
from io import StringIO
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlparse

from bs4 import BeautifulSoup

from .common import download, find_date

FILE_RX = re.compile(r"\.(pdf|xlsx?|csv|zip|docx?|pptx?)(\?|$)", re.I)
NODE_RX = re.compile(r"/node/\d+/?$")
ROW_SEL = ["div.views-view-responsive-grid__item", "div.boxcard-avis", "div.views-row", "tr", "li", "article",
           "div.card", "div.item"]   # first two: the site's real card layout (seen on /avis-decisions)

EVENT_TYPES = [   # classify notice titles into event types (EN + FR)
    ("suspension", r"suspension|suspendu"),
    ("resumption", r"resumption|reprise"),
    ("capital_increase", r"capital increase|augmentation de capital|after capital|following the capital|apr[èe]s (l.)?augmentation"),
    ("tender_offer", r"public (purchase|withdrawal|exchange) offer|\bOPA\b|\bOPR\b|\bOPE\b|offre publique"),
    ("bond", r"\bbond|emprunt|BTA\b|sukuk|treasury"),
    ("ipo_listing", r"\bIPO\b|introduction|first (quotation|listing)|admission|admitted|listing of|premi[èe]re cotation"),
    ("delisting", r"delist|radiation"),
    ("dividend", r"dividend"),
    ("split", r"split|division du nominal|regroupement"),
    ("trading_rules", r"trading hours|horaires|holiday|f[ée]ri[ée]|rules|r[èe]glement"),
    ("index", r"\bindex|indice"),
]


NOISE_BLOCK = re.compile(r"\btbm|mini-menu|desc-block-menu|boxfooter|cpoyright|copyright|"     # the site's mega-menu/footer
                         r"sidebar|aside|recent|r[ée]cent|related|menu|navbar|footer|header|breadcrumb|share|social|"
                         r"newsletter|cookie|block-views-block-.*-block-[2-9]", re.I)
DATE_IN = re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b|\b\d{1,2}\s+(janv|f[ée]v|mars|avr|mai|juin|juil|ao[uû]|sept|oct|nov|d[ée]c|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-zé]*\.?\s+\d{4}", re.I)


def _strip_noise(soup: BeautifulSoup) -> BeautifulSoup:
    """Remove menus, header/footer and side blocks such as 'Avis & décisions récents', which repeat on every page."""
    soup = BeautifulSoup(str(soup), "lxml")
    for tag in soup.find_all(["nav", "header", "footer", "aside", "script", "style", "form"]):
        tag.decompose()
    noisy = [t for t in soup.find_all(True)
             if NOISE_BLOCK.search(" ".join(t.get("class", []) or []) + " " + (t.get("id") or ""))]
    for t in noisy:
        if not any(p in noisy for p in t.parents):      # remove outermost noisy blocks only
            t.decompose()
    for h in soup.find_all(["h2", "h3", "h4", "h5", "div", "span", "p"], string=re.compile(r"r[ée]cent|recent", re.I)):
        block = h.find_parent(["section", "div"]) or h
        if len(block.find_all("a", href=True)) <= 12:     # a small 'recent items' box, not the main listing
            block.decompose()
    return soup


def _row_for(a, max_up: int = 8):
    """Smallest ancestor of a link that holds a date and no other detail-page link."""
    node, best = a, None
    for _ in range(max_up):
        node = node.parent
        if node is None or node.name in ("body", "html", "[document]"):
            break
        nodes = {x["href"] for x in node.find_all("a", href=True) if NODE_RX.search(urlparse(x["href"]).path)}
        if len(nodes) > 1:
            break
        best = node
        if DATE_IN.search(node.get_text(" ", strip=True)):
            return node
    return best


def _rows_from(elements, base) -> list[dict]:
    from urllib.parse import urljoin
    rows, seen = [], set()
    for el in elements:
        if el is None or id(el) in seen:
            continue
        seen.add(id(el))
        # an href can hold several files joined by ", " (Drupal multi-file field) or start with an encoded space
        hrefs = [urljoin(base, re.sub(r"^(?:%20|\s)+", "", h.strip())) for a in el.find_all("a", href=True)
                 for h in a["href"].split(",") if h.strip()]
        nodes = [h for h in hrefs if NODE_RX.search(urlparse(h).path)]
        files = [h for h in hrefs if FILE_RX.search(h)]
        if not nodes and not files:
            continue
        text = " ".join(el.get_text(" ", strip=True).split())
        desc_el = el.select_one(".description-card, .description, .field--name-body, .card-text")
        h = el.find(["h3", "h2", "h4"])
        title = " ".join(h.get_text(" ", strip=True).split()) if h else ""
        for a in ([] if title else el.find_all("a", href=True)):
            t = " ".join(a.get_text(" ", strip=True).split())
            if len(t) > len(title) and not re.fullmatch(r"(download( pdf)?|t[ée]l[ée]charger( pdf)?|pdf|more|lire la suite|read more|voir plus)", t, re.I):
                title = t
        if not title:     # title may be a heading next to the link
            h = el.find(["h2", "h3", "h4", "h5", "strong"])
            title = " ".join(h.get_text(" ", strip=True).split()) if h else text[:150]
        rows.append({"date": find_date(text), "title": title,
                     "description": " ".join(desc_el.get_text(" ", strip=True).split())[:1500] if desc_el else "",
                     "text": text[:600],
                     "node_url": nodes[0] if nodes else "", "file_urls": " ".join(dict.fromkeys(files))})
    # merge pieces of the same entry (the site nests a download link inside the card link, which the
    # HTML parser splits): same PDF or same detail page = same entry; keep the non-empty fields
    merged: dict[str, dict] = {}
    order = []
    for r in rows:
        key = r["file_urls"].split()[0] if r["file_urls"] else r["node_url"]
        if key in merged:
            m = merged[key]
            for f, v in r.items():
                if v and (not m.get(f) or (f == "title" and len(v) > len(m[f]) and not m.get("node_url"))):
                    m[f] = v
        else:
            merged[key] = dict(r)
            order.append(key)
    # a node-only row whose node already sits in a merged row is a duplicate
    out, nodes_seen = [], set()
    for k in order:
        r = merged[k]
        if not r["file_urls"] and r["node_url"] in nodes_seen:
            continue
        nodes_seen.add(r["node_url"])
        out.append(r)
    return out


def listing_rows(soup: BeautifulSoup, base: str) -> list[dict]:
    """One dict per entry of the MAIN listing: date, title, text, node_url, file_urls.
    Two strategies, best result kept: (1) classic row containers (div.views-row, tr, li, article…),
    (2) for each detail/file link, the smallest ancestor that carries a date. Side blocks are removed first."""
    main = _strip_noise(soup)
    candidates = []
    for sel in ROW_SEL:
        els = [el for el in main.select(sel) if not el.select(sel)]
        rows = _rows_from(els, base)
        if rows:
            candidates.append(rows)
    links_ = [a for a in main.find_all("a", href=True) if NODE_RX.search(urlparse(a["href"]).path) or FILE_RX.search(a["href"])]
    candidates.append(_rows_from([_row_for(a) for a in links_], base))
    score = lambda rows: (sum(1 for r in rows if r["date"]), len(rows))
    return max(candidates, key=score) if candidates else []


def last_page(soup: BeautifulSoup) -> int | None:
    nums = [int(m.group(1)) for a in soup.find_all("a", href=True) if (m := re.search(r"[?&]page=(\d+)", a["href"]))]
    return max(nums) if nums else None


def event_type(title: str) -> str:
    for name, rx in EVENT_TYPES:
        if re.search(rx, title, re.I):
            return name
    return "other"


def write_rows(path: Path, rows: list[dict]):
    if not rows:
        print(f"  (no rows for {path.name})")
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    print(f"  {len(rows)} rows -> {path}")


def node_body(client, url: str) -> str:
    """Main text of a /node/<id> detail page (some entries have no PDF: the text lives only here)."""
    soup = client.soup(url)
    if soup is None:
        return ""
    for tag in soup(["nav", "header", "footer", "script", "style", "form", "aside"]):
        tag.decompose()
    blocks = soup.select("article, main, .node__content, .field--name-body, .content") or [soup.body or soup]
    best = max(blocks, key=lambda b: len(b.get_text(" ", strip=True)))
    text = " ".join(best.get_text(" ", strip=True).split())
    return re.split(r"Recent Stock Market News|Actualit[ée]s r[ée]centes|Avis & d[ée]cisions r[ée]cents|Recent notices", text)[0][:5000]


def crawl_listing(client, cat, base, lang, path, out_dir: Path, name: str, max_pages: int, files: bool,
                  enrich=None, since: str | None = None, node_text: bool = True):
    rows, empty, expected_last = [], 0, None
    raw_dir = out_dir / "listing_pages" / name
    raw_dir.mkdir(parents=True, exist_ok=True)
    for n in range(max_pages):
        r_ = client.get(f"{base}{lang}/{path}{'&' if '?' in path else '?'}page={n}")
        if r_ is None or r_.status_code != 200:
            break
        (raw_dir / f"page_{n}.html").write_bytes(r_.content)         # evidence + debugging
        soup = BeautifulSoup(r_.content, "lxml")
        if n == 0:
            expected_last = last_page(soup)
        page_rows = [r for r in listing_rows(soup, base) if (r["node_url"], r["file_urls"]) not in
                     {(x["node_url"], x["file_urls"]) for x in rows}]
        print(f"  {name} page {n}: {len(page_rows)} rows")
        if not page_rows:
            empty += 1
            if empty >= 2:
                break
            continue
        empty = 0
        for r in page_rows:
            if enrich:
                r.update(enrich(r))
            if node_text and r["node_url"] and not r["file_urls"]:
                r["body"] = node_body(client, r["node_url"])     # no PDF: keep the detail-page text
            rows.append(r)
            if files and r["file_urls"] and not (since and r["date"] and r["date"] < since):
                for u in r["file_urls"].split():
                    download(client, cat, u, out_dir / name / (r["date"][:7] or "undated"), source="bvmt",
                             doc_type=name, title=r["title"][:200], doc_date=r["date"])
        if since and page_rows and all(r["date"] and r["date"] < since for r in page_rows):
            break
    write_rows(out_dir / f"{name}.csv", rows)
    pages_read = n + 1 if max_pages else 0
    if expected_last is not None and pages_read <= expected_last and max_pages > expected_last:
        print(f"  ! {name}: pager says last page is {expected_last} but only {pages_read} pages gave rows")
    (out_dir / "listing_pages" / name / "meta.json").write_text(
        json.dumps({"pager_last_page": expected_last, "pages_read": pages_read, "rows": len(rows)}), encoding="utf-8")
    return rows


# ---------------------------------------------------------------------------
def cmd_indices(a, client, cat, base):
    import pandas as pd
    out = Path(a.out) / "bvmt"
    r = client.get(f"{base}{a.lang}/composition")
    if r is None or r.status_code != 200:
        raise SystemExit("composition page not reachable")
    (out / "indices").mkdir(parents=True, exist_ok=True)
    (out / "indices" / "composition.html").write_bytes(r.content)
    soup = BeautifulSoup(r.content, "lxml")
    rows = []
    for t in soup.find_all("table"):
        try:
            df = pd.read_html(StringIO(str(t)), thousands=None)[0]
        except ValueError:
            continue
        cols = [" ".join(str(c).split()) for c in df.columns]
        low = " ".join(cols).lower()
        heading = t.find_previous(["h1", "h2", "h3", "h4", "h5", "button", "a"], string=re.compile(r"TUNINDEX|sector|sectoriel|ICB", re.I))
        index_name = " ".join(heading.get_text(" ", strip=True).split()) if heading else ""
        if "cap" in low or "float" in low or "flottant" in low:
            for rec in df.to_dict("records"):
                rec = {c: rec[k] for c, k in zip(cols, df.columns)}
                pick = lambda rx: next((rec[c] for c in cols if re.search(rx, c, re.I)), "")
                rows.append({"index": index_name or "TUNINDEX?", "isin": pick(r"isin"), "ticker": pick(r"mnemo"),
                             "company": pick(r"company|soci[ée]t[ée]|valeur"),
                             "admissible_shares": pick(r"admissible|nombre|nber"),
                             "free_float_pct": _pct(pick(r"float|flottant")), "cap_factor": _pct(pick(r"cap"))})
        elif "icb" in low:
            for rec in df.to_dict("records"):
                rec = {c: rec[k] for c, k in zip(cols, df.columns)}
                pick = lambda rx: next((rec[c] for c in cols if re.search(rx, c, re.I)), "")
                isins = [rec[c] for c in cols if re.search(r"isin", c, re.I)]
                rows.append({"index": pick(r"^indice$|^index$") or "sector", "icb": pick(r"icb"),
                             "index_isin": isins[0] if isins else "", "isin": isins[1] if len(isins) > 1 else "",
                             "company": pick(r"company|soci[ée]t[ée]"), "ticker": pick(r"mnemo")})
    write_rows(out / "index_composition.csv", rows)
    from .common import links
    for href in {u for u, _ in links(soup, base, FILE_RX)}:
        download(client, cat, href, out / "indices", source="bvmt", doc_type="index_composition")


# ---------------------------------------------------------------------------
# /historique-devises: TUNINDEX (from 2005-09-06) and TUNINDEX20 (from 2006-12-29) daily closes in
# dinar, dollar and euro. The whole series sits in the page's drupal-settings JSON
# (histIndicesDevises.<index>.chartData = {labels: ["29 déc. 2006", ...], datasets: [{label: "Dinar", data}]}),
# so one request is enough. Fetched without a language prefix: the labels are French dates.
_MONTHS = {"janv": 1, "jan": 1, "févr": 2, "fevr": 2, "fév": 2, "feb": 2, "mars": 3, "mar": 3, "avr": 4, "apr": 4,
           "mai": 5, "may": 5, "juin": 6, "jun": 6, "juil": 7, "jul": 7, "août": 8, "aout": 8, "aug": 8,
           "sept": 9, "sep": 9, "oct": 10, "nov": 11, "déc": 12, "dec": 12}
_CCY = {"dinar": "tnd", "dollar": "usd", "euro": "eur"}


def _label_date(s: str) -> str | None:
    m = re.fullmatch(r"(\d{1,2})\s+([^\W\d_]+)\.?\s+(\d{4})", s.strip())
    if not m or m.group(2).lower() not in _MONTHS:
        return None
    return f"{m.group(3)}-{_MONTHS[m.group(2).lower()]:02d}-{int(m.group(1)):02d}"


def parse_devises(html: bytes | str) -> list[dict]:
    soup = BeautifulSoup(html, "lxml")
    tag = soup.find("script", attrs={"data-drupal-selector": "drupal-settings-json"})
    if tag is None:
        raise ValueError("no drupal-settings-json on the page")
    data = json.loads(tag.string).get("histIndicesDevises")
    if not data:
        raise ValueError("drupal settings have no histIndicesDevises (page layout changed?)")
    rows = []
    for index, block in data.items():
        cd = block["chartData"]
        dates = [_label_date(x) for x in cd["labels"]]
        bad = [lab for lab, d in zip(cd["labels"], dates) if d is None]
        if bad:
            raise ValueError(f"{index}: {len(bad)} unparsed date labels, e.g. {bad[:3]}")
        series = {}
        for ds in cd["datasets"]:
            ccy = _CCY.get(str(ds.get("label", "")).strip().lower())
            if ccy is None:
                raise ValueError(f"{index}: unknown dataset label {ds.get('label')!r}")
            if len(ds["data"]) != len(dates):
                raise ValueError(f"{index}/{ccy}: {len(ds['data'])} values for {len(dates)} dates")
            series[ccy] = ds["data"]
        for i, d in enumerate(dates):
            rows.append({"date": d, "index": index.upper(),
                         **{f"value_{c}": series.get(c, [None] * len(dates))[i] for c in _CCY.values()}})
    return rows


def cmd_devises(a, client, cat, base):
    out = Path(a.out) / "bvmt"
    r = client.get(f"{base}/historique-devises")
    if r is None or r.status_code != 200:
        raise SystemExit("historique-devises page not reachable")
    (out / "index_history").mkdir(parents=True, exist_ok=True)
    (out / "index_history" / "historique-devises.html").write_bytes(r.content)   # provenance
    rows = parse_devises(r.content)
    keys = [(x["date"], x["index"]) for x in rows]
    if len(set(keys)) != len(keys):
        print(f"  warning: {len(keys) - len(set(keys))} duplicate (date, index) pairs")
    write_rows(out / "index_history_devises.csv", rows)
    for idx in sorted({x["index"] for x in rows}):
        d = [x["date"] for x in rows if x["index"] == idx]
        print(f"  {idx}: {len(d)} days {min(d)} .. {max(d)}")
    if any(sum(1 for x in rows if x["index"] == i) == 5000 for i in {x["index"] for x in rows}):
        print("  note: a series has exactly 5000 points - the page may cap the history; compare its first date over time")


def _pct(v) -> float | str:
    s = str(v).replace("%", "").replace(",", ".").strip()
    try:
        return float(s)
    except ValueError:
        return ""


CAL_COLS = {"isin code": "isin", "company": "company", "date of ex-dividend": "date", "date of meeting": "date",
            "amount per share (tnd)": "amount_tnd", "type of meeting": "meeting_type", "time": "time", "place": "place",
            # French labels (--lang '')
            "code isin": "isin", "société": "company", "date de détachement": "date", "date de l'assemblée": "date",
            "montant par action (dt)": "amount_tnd", "type d'assemblée": "meeting_type", "heure": "time", "lieu": "place"}


def calendar_tables(soup, base) -> list[dict]:
    """Rows of every calendar table on a page; kind = dividend (has an amount column) or meeting."""
    out = []
    for t in soup.select("table"):
        heads = [CAL_COLS.get(" ".join(th.get_text(" ").split()).lower(), "") for th in t.select("thead th")]
        if "isin" not in heads or "date" not in heads:
            continue
        kind = "dividend" if "amount_tnd" in heads else "meeting"
        for tr in t.select("tbody tr"):
            tds = tr.select("td")
            r = {"kind": kind}
            for h, td in zip(heads, tds):
                if h:
                    r[h] = " ".join(td.get_text(" ").split())
            if not r.get("isin"):
                continue
            r["isin"] = r["isin"].replace(" ", "")            # printed "TN000659 0012"
            r["date"] = find_date(r.get("date", "")) or r.get("date", "")
            if "amount_tnd" in r:
                r["amount_tnd"] = r["amount_tnd"].replace(" ", "").replace(",", ".")
            links_ = [a.get("href") for a in tr.select("a[href]")]
            r["detail_url"] = urljoin(base, links_[0]) if links_ else ""
            r["company_page"] = urljoin(base, links_[1]) if len(links_) > 1 else ""
            out.append(r)
    return out


def cmd_calendar(a, client, cat, base):
    """/assemblee-dividende: two tabs (dividendes, assemblees); each page shows the tables as plain HTML
    (dividends: ISIN, company, ex-date, amount; meetings: ISIN, company, date, OGM/EGM/SGM, time, place).
    Read the tables directly (no detail page per row). -> calendar_dividends.csv, calendar_meetings.csv"""
    out_dir = Path(a.out) / "bvmt"
    raw = out_dir / "listing_pages" / "calendar"
    raw.mkdir(parents=True, exist_ok=True)
    seen, rows = set(), {"dividend": [], "meeting": []}
    for tab in ("dividendes", "assemblees"):
        empty = 0
        for n in range(a.max_pages):
            r_ = client.get(f"{base}{a.lang}/assemblee-dividende?tab={tab}&page={n}")
            if r_ is None or r_.status_code != 200:
                print(f"  {tab} page {n}: no response, stopping this tab")
                break
            (raw / f"{tab}_{n}.html").write_bytes(r_.content)
            new = 0
            for r in calendar_tables(BeautifulSoup(r_.content, "lxml"), base):
                key = tuple(r.get(k, "") for k in ("kind", "isin", "date", "company", "meeting_type", "amount_tnd"))
                if key not in seen:
                    seen.add(key)
                    rows[r["kind"]].append({**r, "tab_page": f"{tab}:{n}"})
                    new += 1
            print(f"  {tab} page {n}: {new} new rows", flush=True)
            empty = empty + 1 if not new else 0
            if empty >= 2:
                break
    for kind, rs in rows.items():
        dest = out_dir / f"calendar_{kind}s.csv"
        if dest.exists() and len(rs) < sum(1 for _ in dest.open(encoding="utf-8")) - 1:
            dest = dest.with_name(dest.stem + "_partial.csv")    # incomplete walk (site down?): keep the old file
            print(f"  ! fewer {kind} rows than last time: written to {dest.name}")
        write_rows(dest, sorted(rs, key=lambda r: r["date"], reverse=True))


def cmd_notices(a, client, cat, base):
    def enrich(r):
        comp = (re.search(r"(?:company|soci[ée]t[ée])\s+[\"«]?([A-Z][A-Z0-9 &'\.\-]{1,60}?)[\"»]?(?:\s*\(|\s*$|\s+-|\s+after|\s+trading|\s+shares)", r["title"])
                or re.search(r"\b([A-Z][A-Z0-9&'\.\-]+(?:\s+[A-Z][A-Z0-9&'\.\-]+){0,5})\s+(?:shares|actions|\()", r["title"]))
        et = event_type(r["title"])
        if et == "other":
            et = event_type(r.get("description", ""))        # e.g. '... Shares Following the Capital increase'
        return {"event_type": et, "company": comp.group(1).strip() if comp else ""}
    crawl_listing(client, cat, base, a.lang, "avis-decisions", Path(a.out) / "bvmt", "notices",
                  a.max_pages, a.files, enrich, a.since)
    crawl_listing(client, cat, base, a.lang, "avis-decisions-cib", Path(a.out) / "bvmt", "index_committee_notices",
                  a.max_pages, a.files, lambda r: {"event_type": "index"}, a.since)


def cmd_news(a, client, cat, base):
    def enrich(r):
        m = re.match(r"\s*(?:\d{2}/\d{2}/\d{4}\s+)?(Market News|Financial Disclosure|Press Release|Studies & Analyses|Annual Report|Actualit[ée]s?|Communication financi[èe]re|Communiqu[ée] de presse)\s*-\s*", r["title"], re.I)
        return {"news_type": m.group(1) if m else ""}
    crawl_listing(client, cat, base, a.lang, "actualites-bourse", Path(a.out) / "bvmt", "news", a.max_pages, a.files, enrich, a.since)
    crawl_listing(client, cat, base, a.lang, "publications-bourse", Path(a.out) / "bvmt", "exchange_publications",
                  a.max_pages, a.files, enrich, a.since)


def cmd_editions(a, client, cat, base):
    out = Path(a.out) / "bvmt" / "editions"
    series = {"bulletin": r"Bull\d{8}", "market_overview": r"physionomie", "weekly": r"semaine[_-]boursiere|weekly",
              "monthly": r"lettre[_-]mensuelle|fichier-lettre-mensuelle|/(?:January|February|March|April|May|June|July|"
                         r"August|September|October|November|December|janvier|f[ée]vrier|mars|avril|mai|juin|"
                         r"juillet|ao[uû]t|septembre|octobre|novembre|d[ée]cembre)(?:%20|[ _-])+\d{4}"}
    from .common import links
    idx_path = Path(a.out) / "bvmt" / "editions_index.csv"
    if a.from_index:                         # download from an earlier --no-files listing, no new page walk
        with idx_path.open(encoding="utf-8") as f:
            todo = [r for r in csv.DictReader(f) if not a.series or r["series"] in a.series.split(",")]
        print(f"  {len(todo)} files from {idx_path.name}")
        got = Counter()
        for r in todo:
            p = download(client, cat, r["url"], out / r["series"] / (r["date"][:4] or "undated"), source="bvmt",
                         doc_type=r["series"], doc_date=r["date"])
            got[r["series"]] += p is not None
        print(f"editions downloaded / in catalogue: {dict(got)}")
        return
    counts, empty, index = Counter(), 0, {}
    for n in range(a.max_pages):
        soup = client.soup(f"{base}{a.lang}/editions-statistique?page={n}")
        if soup is None:
            break
        found = 0
        for url, ctx in links(soup, base, FILE_RX):
            kind = next((k for k, rx in series.items() if re.search(rx, url, re.I)), "other")
            if a.series and kind not in a.series.split(","):
                continue
            ymd = re.search(r"(\d{4})[-_]?(\d{2})[-_]?(\d{2})", url)
            date = f"{ymd.group(1)}-{ymd.group(2)}-{ymd.group(3)}" if ymd else find_date(ctx)
            if a.since and date and date < a.since:
                continue
            if url in index:
                continue
            index[url] = {"series": kind, "date": date, "url": url, "page": n}
            if not a.files:                  # --no-files: list only (sizes of the series before downloading)
                found += 1
                counts[kind] += 1
                continue
            if not cat.has(url):
                found += 1
            p = download(client, cat, url, out / kind / (date[:4] or "undated"), source="bvmt", doc_type=kind, doc_date=date)
            counts[kind] += p is not None
        print(f"  editions page {n}: {found} new {'links' if not a.files else 'files'}", flush=True)
        empty = empty + 1 if not found else 0
        if empty >= 3:
            break
    write_rows(Path(a.out) / "bvmt" / "editions_index.csv", list(index.values()))
    print(f"editions {'listed' if not a.files else 'in catalogue'}: {dict(counts)}")


def cmd_esg(a, client, cat, base):
    crawl_listing(client, cat, base, a.lang, "reporting-esg-societes-cotees", Path(a.out) / "bvmt", "esg_reports",
                  a.max_pages, True)


# ---------------------------------------------------------------------------
# full-site mirror
# ---------------------------------------------------------------------------
SKIP = re.compile(r"/grafana|/user|/search|/form/|/admin|/node/\d+/(edit|delete)|calendar\.google|/rss|/feed|"
                  r"\?(?!page=|tab=)|/print/|/sites/default/files/styles/|\.(png|jpe?g|gif|svg|webp|ico|css|js|woff2?)(\?|$)", re.I)
SECTION_OF = re.compile(r"^/(?:en/|ar/)?([^/?]+)")


def cmd_mirror(a, client, cat, base):
    out = Path(a.out) / "bvmt" / "mirror"
    host = urlparse(base).netloc
    lang = a.lang
    seeds = [f"{base}{lang}/"] + [f"{base}{lang}/{p}" for p in (
        "emetteurs", "publications-societes", "avis-decisions", "avis-decisions-cib", "actualites-bourse",
        "publications-bourse", "editions-statistique", "composition", "calendrier-financier", "assemblee-dividende",
        "reporting-esg-societes-cotees", "reporting-esg-bourse", "actualites-esg", "marche-principal",
        "marche-alternatif", "marche-obligataire", "marche-fonds", "marche-sukuk", "marches-encheres",
        "enregistrements", "declarations", "historique-devises", "gamme", "guide-indices", "reglementation",
        "acteurs-marches", "jours-feries", "horaires", "about", "service-market-data", "services-investisseurs",
        "protection_investisseur", "glossaire", "faq", "historique", "market-watch", "market-watch?tab=resume",
        "market-watch?tab=instruments", "market-watch?tab=indices", "assemblee-dividende?tab=dividendes",
        "reglement-interieur", "cotation-electronique", "cea", "investir-bourse", "bourse-academy",
        "commission-tarification-%C3%A9metteurs", "commission-tarification-investisseurs", "services-%C3%A9metteurs")]
    queue, seen = deque((s, 0) for s in seeds), set(seeds)
    inventory, pages, files = [], 0, 0
    while queue and pages < a.max_pages_total:
        url, depth = queue.popleft()
        r = client.get(url)
        pages += 1
        status = r.status_code if r is not None else 0
        ctype = r.headers.get("Content-Type", "") if r is not None else ""
        path = urlparse(url).path
        sec = (SECTION_OF.match(path).group(1) if SECTION_OF.match(path) else "home")
        if r is None or status != 200 or "html" not in ctype:
            inventory.append({"url": url, "kind": "page", "section": sec, "title": "", "status": status, "links": 0})
            continue
        local = out / "pages" / (re.sub(r"[^\w\-]+", "_", path.strip("/") + ("_" + urlparse(url).query if urlparse(url).query else "")) or "home")
        local = local.with_suffix(".html")
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(r.content)
        soup = BeautifulSoup(r.content, "lxml")
        title = " ".join((soup.title.get_text() if soup.title else "").split())[:150]
        n_links = 0
        from urllib.parse import urljoin
        for a_tag in soup.find_all("a", href=True):
            href = urldefrag(urljoin(url, a_tag["href"].strip()))[0]
            p = urlparse(href)
            if p.netloc != host or SKIP.search(href):
                continue
            if lang and not (p.path.startswith(lang + "/") or p.path.startswith("/sites/")):
                continue                                   # stay in one language
            if not lang and re.match(r"/(?:en|ar)(?:/|$)", p.path):
                continue                                   # French site: skip the /en and /ar copies
            if not a.nodes and NODE_RX.search(p.path):
                continue                                   # node pages repeat listing info; skip by default
            if re.search(r"[?&]tab=", href) and re.search(r"[?&](?!tab=|page=)\w+=", href):
                continue                                   # tab + other filters: combinatorial, skip
            m = re.search(r"[?&]page=(\d+)", href)
            if m and int(m.group(1)) > a.max_listing_pages:
                continue
            n_links += 1
            if FILE_RX.search(href):
                if href not in seen:
                    seen.add(href)
                    fstatus = "listed"
                    if a.files:
                        got = download(client, cat, href, out / "files" / sec, source="bvmt", doc_type=f"mirror:{sec}",
                                       title=" ".join(a_tag.get_text(" ", strip=True).split())[:150])
                        fstatus = "downloaded" if got else ("robots_disallowed" if not client.allowed(href) else "failed")
                        files += bool(got)
                    inventory.append({"url": href, "kind": "file", "section": sec, "title": a_tag.get_text(" ", strip=True)[:150],
                                      "status": fstatus, "links": 0})
            elif href not in seen and depth < a.depth:
                seen.add(href)
                queue.append((href, depth + 1))
        inventory.append({"url": url, "kind": "page", "section": sec, "title": title, "status": status, "links": n_links})
        if pages % 50 == 0:
            print(f"  {pages} pages, {files} files, queue {len(queue)}")
    write_rows(Path(a.out) / "bvmt" / "site_inventory.csv", inventory)
    by_sec = Counter(i["section"] for i in inventory if i["kind"] == "page")
    by_file = Counter(i["section"] for i in inventory if i["kind"] == "file")
    print(f"mirror: {pages} pages fetched, {files} files downloaded, {len(queue)} URLs left in queue")
    print("  pages per section:", dict(by_sec.most_common(25)))
    print("  files per section:", dict(by_file.most_common(25)))
    if queue:
        print("  queue not empty: raise --max-pages-total to finish")
