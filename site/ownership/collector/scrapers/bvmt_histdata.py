"""Bourse de Tunis — the data files behind Market Watch › Historique (no browser needed).

The Historique page does not query a server per day: it downloads public data files and filters
them in the browser. Seen on the real site (first test run, 2026-11-01):

  /sites/default/files/historique/data_json/<name>.ndjson     one JSON object per line
     market_resume, market_recap_global, market_recap_statistiques, market_recap_capital,
     market_recap_creance, market_recap_hc_elect, market_recap_hc_enchere,
     market_recap_enregistrement, market_recap_declaration, indices, indices_recap,
     participation_etr (foreign participation), type_emetteur, intermidaire_bourse (broker activity),
     elect_catavoirach / elect_catavoirven            purchases / sales by holder category
     elect_catavoirach_bloc / elect_catavoirven_bloc  same, block market
     hc_catavoirachat / hc_catavoirven                same, hors-cote
     panneaux_catavoirach / panneaux_catavoirven      same, 'panneaux' trading
     detail_etr                                       foreign holdings per listed share, per day
     referentiel_bourse                               security master (shares, rights, bonds, T-bills)
  /sites/default/files/bourse_composition_indices/bourse_composition_indices.json
  /api/mapping-emetteur                               issuer code mapping (JSON)

Some files are only requested when a tab is clicked (e.g. Instruments). So this script also reads
the page and its JavaScript files and collects every data-file name they mention, then downloads all.

    python -m ownership.collector.scrapers.bvmt_histdata --out raw              # discover + download + convert to CSV
    python -m ownership.collector.scrapers.bvmt_histdata --out raw --list-only  # just show what it would download
    python -m ownership.collector.scrapers.bvmt_histdata --out raw --derive     # rebuild derived/ only

Outputs (raw/bvmt/histdata/):
  latest/<file>                  the newest copy of each data file
  archive/<date>/<file>.gz       previous copy (gzip), kept whenever a file changed
  history/<table>/<date>.csv     one table per file AND per nested list inside it (e.g. the list of
                                 securities inside each day of market_resume), one CSV per trading day.
                                 The site keeps only the current year (+ 31/12 and, for some files,
                                 month-ends of the previous year): days already stored are kept, so
                                 re-run weekly and BEFORE 31 December to keep the whole year.
                                 A day published more than once keeps only its newest version
                                 (latest _meta.importedAt / updated_at), see TABLE_KEYS.
  merged/<table>.csv             all days of a table in one file (--merge)
  derived/                       clean typed tables, rebuilt after every run (or --derive):
     equity_daily.csv            listed shares (Titres de Capital, Ligne Mère) x day: prices, volumes,
                                 block trades, shares, free float, market cap, index weights, ratios
                                 + `source`: sessions missing from the data files are rebuilt from the
                                 daily bulletins (run `bvmt prices` first), see _with_bulletins
     foreign_holdings_daily.csv  share x day: shares held by foreigners, %, foreigners' buys/sells
                                 (week, year), position previous week and 31/12, day-to-day change
     securities_history.csv      every security (shares, rights, bonds, T-bills) x version: a new row
                                 only when a field really changes (not case/spacing, not a few blank
                                 days), valid_from..last_seen, changed_fields
     capital_events.csv          versions where nb_titres_emis / admis changed: old, new, change, %
     securities_latest.csv       latest version of each security
     issuers.csv                 issuer code -> ticker, French / legal / Arabic names, sector,
                                 issuer-page id, number and kinds of securities (JORT name search)
  structure.txt                  keys + example values of every table (small: send it for review)
  files.csv                      name, url, bytes, records, days, first/last date, tables, sha256, changed?
"""
from __future__ import annotations

import argparse
import gzip
import csv
import hashlib
import json
import re
import shutil
from datetime import date
from pathlib import Path
from urllib.parse import urljoin, urlparse

from .common import PoliteClient

BASE = "https://tunis-stockexchange.com"
DATA_DIR = "/sites/default/files/historique/data_json/"
KNOWN = ["market_resume", "market_recap_global", "market_recap_statistiques", "market_recap_capital",
         "market_recap_creance", "market_recap_hc_elect", "market_recap_hc_enchere", "market_recap_enregistrement",
         "market_recap_declaration", "indices", "indices_recap", "participation_etr", "type_emetteur",
         "intermidaire_bourse", "elect_catavoirach", "elect_catavoirven", "elect_catavoirach_bloc",
         "elect_catavoirven_bloc", "hc_catavoirachat", "hc_catavoirven", "panneaux_catavoirach", "panneaux_catavoirven",
         "detail_etr", "referentiel_bourse"]     # last two: found in the site scripts on the first real run
EXTRA = ["/sites/default/files/bourse_composition_indices/bourse_composition_indices.json", "/api/mapping-emetteur"]
FILE_RX = re.compile(r"""["'`(]?(/?(?:sites/default/files/)?[\w./-]*?(?:data_json/)?[\w-]+\.ndjson)""", re.I)
JSON_RX = re.compile(r"""["'`](/(?:sites/default/files|api)/[\w./-]+(?:\.json|\.ndjson)?)["'`]""", re.I)
DATE_KEYS = re.compile(r"date|seance|jour|day", re.I)

# ---- one row per business key ------------------------------------------------------------------
# The site republishes a day it has corrected (`_meta.mode = upsert`, `_meta.importedAt`,
# `updated_at`), so a file can hold the same day 2-3 times (real check 2026-11-02: 8,594 exact copies
# in market_resume__data, 72 revised (date, ISIN) keys in detail_etr__data, 1,723 in
# referentiel_bourse__data). We keep ONE row per key: the newest version (latest importedAt /
# updated_at; without a stamp, the later line in the file). The site's own `_mergeKey` is only on
# ~30% of rows, so it is not used.
CAT_COLS = ["categorieAvoirCode", "categoryName", "flagNature"]
TABLE_KEYS = {
    "market_resume__data": ["dateSeance", "codeISIN"],
    "detail_etr__data": ["dateSeance", "codeIsin"],
    "referentiel_bourse__data": ["date", "isincode"],     # date = the parent's seance
    "indices__data": ["time", "codeIsin"],
    "indices_recap__data": ["sessionDate", "isinCode"],
    "intermidaire_bourse__data": ["dateSeance", "brokerId", "type"],
    "type_emetteur__data": ["dateSeance", "typeEmetteur"],
    "bourse_composition_indices": ["isinCode"],
}
VERSION_COLS = ["parent._meta.importedAt", "_meta.importedAt", "parent.updated_at", "updated_at"]
NOT_CONTENT = ("parent.", "_meta", "_mergeKey", "hash", "updated_at")


def table_key(table: str, columns) -> list[str] | None:
    """Business key of a table, or None (then only exact copies are removed)."""
    cols = set(columns)
    if table in TABLE_KEYS:
        key = TABLE_KEYS[table]
    elif re.match(r"(elect|hc|panneaux)_cat", table) and table.endswith("__data"):
        key = ["dateSeance"] + CAT_COLS                        # one row per holder category per day
    elif re.match(r"(market_recap_|participation_etr)", table) and table.endswith("__data"):
        key = ["date"]                                         # one row per day
    elif "__" not in table and "seance" in cols:
        key = ["seance"]                                       # the day records themselves
    else:
        return None
    key = [k for k in key if k in cols]
    return key or None


def dedupe(table: str, df):
    """-> (df, rows dropped, keys whose content was revised). Rows as text; order kept."""
    import pandas as pd
    if df.empty:
        return df, 0, 0
    df = df.astype(object).fillna("").astype(str)      # object first: pandas 4 refuses "" in float columns
    stamp =pd.Series([""] * len(df), index=df.index)
    for c in VERSION_COLS:
        if c in df.columns:
            stamp = stamp.where(stamp != "", df[c])
    content = [c for c in df.columns if not c.startswith(NOT_CONTENT)]
    key = table_key(table, df.columns)
    order = df.assign(_v=stamp.values, _i=range(len(df))).sort_values(["_v", "_i"], kind="stable")
    kept = order.drop_duplicates(key or content, keep="last")
    revised = 0
    if key:
        distinct = order.drop_duplicates(content)
        revised = len(distinct[distinct.duplicated(key, keep=False)][key].drop_duplicates())
    kept = kept.sort_values("_i").drop(columns=["_v", "_i"])
    return kept, len(df) - len(kept), revised


def num(s) -> float | None:
    """Numbers as found in the data files: 5.97, '44 532 338,400' (space thousands, decimal comma),
    '0,04', '1.234,5', '1,637,504'. A single comma is a decimal comma (project rule)."""
    if s is None:
        return None
    s = str(s).strip().replace(" ", "").replace(" ", "").replace(" ", "")
    if s in ("", "None", "none", "null", "nan", "NaN", "-"):
        return None
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    elif s.count(",") == 1:
        s = s.replace(",", ".")
    elif s.count(",") > 1:
        s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def discover(client, base: str, pages: list[str]) -> dict[str, str]:
    """name -> url of every data file mentioned by the Historique / Market Watch pages and their scripts."""
    found = {n + ".ndjson": base + DATA_DIR + n + ".ndjson" for n in KNOWN}
    for e in EXTRA:
        found[Path(urlparse(e).path).name or e] = base + e
    scripts = set()
    for path in pages:
        r = client.get(base + path)
        if r is None or r.status_code != 200:
            print(f"  ! could not read {path} ({r.status_code if r is not None else 'no response'})")
            continue
        text = r.text
        scripts |= {urljoin(base + path, m) for m in re.findall(r"""<script[^>]+src=["']([^"']+)["']""", text, re.I)}
        _collect(text, base, found)
    own = [s for s in scripts if urlparse(s).netloc in ("", urlparse(base).netloc)]
    print(f"  reading {len(own)} site scripts for data-file names")
    for s in sorted(own):
        r = client.get(s)
        if r is not None and r.status_code == 200:
            _collect(r.text, base, found)
    return found


def _collect(text: str, base: str, found: dict):
    for m in FILE_RX.finditer(text):
        name = m.group(1).rsplit("/", 1)[-1]
        if name not in found:
            found[name] = base + DATA_DIR + name
    for m in JSON_RX.finditer(text):
        p = m.group(1)
        if "data_json" in p or "historique" in p or p.startswith("/api/") or "composition" in p:
            name = Path(urlparse(p).path).name
            if p.endswith("/") or (not Path(name).suffix and not p.startswith("/api/")):
                continue                     # a folder prefix in the JavaScript, not a file
            if "ws-token" in p or "/pdf-" in p:
                continue                     # live websocket token / PDF generation endpoints, not data
            found.setdefault(name, base + p)


def iter_records(src):
    """Yield dict records from NDJSON (one object per line, streamed from disk), a JSON array,
    or one JSON object. `src` is a file path (preferred: constant memory for big files) or bytes."""
    if isinstance(src, (str, Path)):
        with open(src, "rb") as fh:
            head = fh.read(1).lstrip(b"\xef\xbb\xbf") or b""
            while head in (b" ", b"\n", b"\r", b"\t"):
                head = fh.read(1)
        if head == b"{":
            with open(src, "r", encoding="utf-8-sig", errors="replace") as fh:
                first = fh.readline()
                second = fh.readline()
            if second.strip():                          # several lines -> NDJSON, stream it
                with open(src, "r", encoding="utf-8-sig", errors="replace") as fh:
                    for line in fh:
                        line = line.strip().rstrip(",")
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            yield {"_unparsed": line[:500]}
                            continue
                        yield obj if isinstance(obj, dict) else {"value": obj}
                return
        src = Path(src).read_bytes()                    # small single JSON document / array
    raw = src
    text = raw.decode("utf-8-sig", errors="replace").strip()
    if not text:
        return
    if text[0] == "[":
        for d in json.loads(text):
            yield d if isinstance(d, dict) else {"value": d}
        return
    if text[0] == "{" and "\n" not in text:
        obj = json.loads(text)
        lists = [k for k, v in obj.items() if isinstance(v, list) and v and isinstance(v[0], dict)]
        if len(lists) == 1 and len(obj) <= 3:          # {"data": [...]}
            yield from (d for d in obj[lists[0]])
        else:
            yield obj
        return
    for line in text.splitlines():
        line = line.strip().rstrip(",")
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            yield {"_unparsed": line[:500]}
            continue
        yield obj if isinstance(obj, dict) else {"value": obj}


def split_record(rec: dict, prefix: str = "") -> tuple[dict, dict[str, list]]:
    """Scalars (and small nested dicts, flattened with '.') vs lists to explode."""
    scalars, lists = {}, {}
    for k, v in rec.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            sub_s, sub_l = split_record(v, key + ".")
            scalars.update(sub_s)
            lists.update(sub_l)
        elif isinstance(v, list):
            if v and all(isinstance(x, dict) for x in v):
                lists[key] = v
            else:
                scalars[key] = json.dumps(v, ensure_ascii=False) if len(v) <= 50 else f"<list of {len(v)}>"
        else:
            scalars[key] = v
    return scalars, lists


def find_date(scalars: dict) -> str:
    for k, v in scalars.items():
        if DATE_KEYS.search(k) and v not in (None, ""):
            m = re.search(r"(\d{4})-(\d{2})-(\d{2})|(\d{2})/(\d{2})/(\d{4})", str(v))
            if m:
                return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m.group(1) else f"{m.group(6)}-{m.group(5)}-{m.group(4)}"
    return ""


def explode(stem: str, raw, hist_dir: Path, structure: dict) -> dict:
    """Write every record's scalars to <stem>.csv and every nested list to <stem>__<field>.csv,
    one file per date under history/<table>/<date>.csv so that history accumulates across runs
    (the site keeps only a rolling window). Returns stats."""
    import pandas as pd
    buffers: dict[tuple[str, str], list] = {}         # (table, date) -> rows not yet written
    written: dict[str, int] = {}
    dropped: dict[str, int] = {}
    revised: dict[str, int] = {}
    touched: set[tuple[str, str]] = set()             # (table, date) files already (re)written in this run
    n, dates = 0, set()

    def add(table, date_, row):
        buffers.setdefault((table, date_ or "undated"), []).append(row)

    def flush(keep_date=None):
        for key in [k for k in buffers if k[1] != keep_date]:
            table, d = key
            rows = buffers.pop(key)
            tdir = hist_dir / table
            tdir.mkdir(parents=True, exist_ok=True)
            f = tdir / f"{d}.csv"
            df = pd.DataFrame(rows)
            if key in touched and f.exists():            # same day seen again later in this file
                df = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False), df.fillna("").astype(str)],
                               ignore_index=True)
            df, n_drop, n_rev = dedupe(table, df)        # republished day -> newest version only
            df.to_csv(f, index=False)                    # first touch in this run: newest version replaces old
            touched.add(key)
            written[table] = written.get(table, 0) + len(rows) - n_drop
            dropped[table] = dropped.get(table, 0) + n_drop
            revised[table] = revised.get(table, 0) + n_rev

    def walk(table, rec, context, depth):
        scalars, lists = split_record(rec)
        st = structure.setdefault(table, {"records": 0, "fields": {}, "lists": {}})
        st["records"] += 1
        for k, v in scalars.items():
            if k not in st["fields"]:
                st["fields"][k] = str(v)[:60]
        row = {**context, **scalars}
        d = find_date(row)
        add(table, d, row)
        if depth < 3:
            ctx = {f"parent.{k}": v for k, v in scalars.items() if not isinstance(v, str) or len(v) < 80}
            if d:
                ctx["date"] = d
            for field, items in lists.items():
                st["lists"][field] = st["lists"].get(field, 0) + len(items)
                for it in items:
                    walk(f"{table}__{field}", it, ctx, depth + 1)
        return d

    for rec in iter_records(raw):
        n += 1
        d = walk(stem, rec, {}, 0)
        if d:
            dates.add(d)
        if sum(len(v) for v in buffers.values()) > 50_000:
            flush(keep_date=d or "undated")              # write finished days; keep the current one open
    flush()
    return {"records": n, "dates": sorted(dates), "tables": written, "dropped": dropped, "revised": revised}


# ---- derived tables (clean, typed, one row per key) ----------------------------------------------
EQUITY_COLS = {      # output column: market_resume__data column (text)
    "date": "dateSeance", "isin": "codeISIN", "ticker": "mnemo", "name": "valeur",
    "issuer_legal_name": "libelleEmetteur", "sector": "secteur", "market": "marcheBourse",
    "segment": "marchesNegociation", "compartment": "compartiment", "group": "groupe", "quotation": "modeCotation"}
EQUITY_NUM = {       # output column: market_resume__data column (number)
    "ref_price": "coursReference", "open": "coursOuvert", "high": "plusHaut", "low": "plusBas", "close": "cloture",
    "vwap": "vwap", "change_pct": "varJour", "trades": "echanges", "volume_shares": "quantites",
    "turnover_tnd": "capitaux", "block_trades": "echangeBloc", "block_shares": "quantiteBloc",
    "block_turnover_tnd": "capitauxBloc", "shares_issued": "titresEmis", "shares_listed": "titresAdmis",
    "free_float_pct": "flottantReel", "free_float_index_pct": "flottant10Pourcent",
    "market_cap_mtnd": "capitalisationBoursiereMD", "weight_tunindex_pct": "poidsDansTunindex",
    "weight_tunindex20_pct": "poidsDansTunindex20", "per": "per", "pbv": "pbv", "dividend_yield_pct": "dividendYield"}
FOREIGN_COLS = {"date": "dateSeance", "isin": "codeIsin", "ticker": "ticker"}
FOREIGN_NUM = {
    "shares_listed": "nbTitAdmis", "foreign_shares": "nbTitDetenuETRJ", "foreign_pct": "part_en_pourcent",
    "foreign_shares_prev_week": "nbTitDetenuETRPrecSemaine", "foreign_pct_prev_week": "partPrecSemaine_en_pourcent",
    "foreign_shares_31dec": "precNbTitDetenuETR3112", "foreign_pct_31dec": "part_en_pourcent_prec_31_12",
    "foreign_bought_week": "quantiteAchatSemaine", "foreign_sold_week": "quantiteVenteSemaine",
    "foreign_bought_year": "quantiteAchatTotA", "foreign_sold_year": "quantiteVenteTotA",
    "market_cap_tnd": "capi", "foreign_value_tnd": "capiETR"}


def load_table(hist: Path, table: str):
    """All days of one history table, duplicates removed (also cleans files from older runs)."""
    import pandas as pd
    files = sorted((hist / table).glob("*.csv")) if (hist / table).is_dir() else []
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files], ignore_index=True)
    return dedupe(table, df)[0]


def _pick(df, text: dict, numeric: dict):
    import pandas as pd
    out = pd.DataFrame(index=df.index)
    for k, c in text.items():
        out[k] = df[c].str.strip() if c in df.columns else ""
    for k, c in numeric.items():
        out[k] = pd.to_numeric(df[c].map(num), errors="coerce").round(6) if c in df.columns else float("nan")
    return out


SHARE_COUNT_COLS = ["nb_titres_emis", "nb_titres_admis", "nb_titres_admis_dans_indice"]


def _securities_history(ref):
    """referentiel_bourse__data (full copy every day) -> one row per security per version, with
    `changed_fields`. Noise seen on the real site (test4, 2026-11-02) is NOT a new version:
      - case / spacing only (`secteur` rewritten for ~580 securities on 2026-04-16)
      - a field blank for a few days, then back (`compartiment` empty 2026-07-06..07-13):
        a blank keeps the previous value."""
    import pandas as pd
    content = [c for c in ref.columns if not c.startswith(NOT_CONTENT) and c != "date"]
    s = ref.sort_values(["isincode", "date"], kind="stable").reset_index(drop=True)
    vals = s[content].apply(lambda col: col.str.split().str.join(" ")).replace("", pd.NA)
    vals = vals.groupby(s["isincode"]).ffill().fillna("")
    vals["isincode"] = s["isincode"]
    norm = vals[content].apply(lambda col: col.str.casefold())
    sig = norm.agg("\x1f".join, axis=1)
    s2 = vals.assign(date=s["date"], _v=sig.ne(sig.groupby(s["isincode"]).shift()).cumsum())
    g = s2.groupby("_v")
    hist = g[content].last()                       # latest wording of that version
    first_norm = norm.groupby(s2["_v"]).first()
    prev_norm = first_norm.groupby(hist["isincode"]).shift()
    hist["changed_fields"] = [
        "" if p.isna().all() else ";".join(c for c in content if c != "isincode" and cur[c] != p[c])
        for (_, cur), (_, p) in zip(first_norm.iterrows(), prev_norm.iterrows())]
    hist.insert(0, "valid_from", g["date"].min())
    hist.insert(1, "last_seen", g["date"].max())
    hist.insert(2, "days_seen", g.size())
    hist = hist.reset_index(drop=True)
    return hist[["isincode", "valid_from", "last_seen", "days_seen", "changed_fields"]
                + [c for c in content if c != "isincode"]]


def _capital_events(hist):
    """Versions where a share count changed: capital increases, splits, bond amortisation..."""
    import pandas as pd
    cols = [c for c in SHARE_COUNT_COLS if c in hist.columns]
    if not cols:
        return pd.DataFrame()
    h = hist.copy()
    rows = []
    for c in cols:
        h[c + "_n"] = pd.to_numeric(h[c].map(num), errors="coerce")
    prev = h.groupby("isincode")[[c + "_n" for c in cols]].shift()
    for i in h.index[h["changed_fields"].str.contains("|".join(cols), regex=True)]:
        r = h.loc[i]
        ev = {"isincode": r.isincode, "date": r.valid_from, "lib_valeur": r.get("lib_valeur", ""),
              "nature": r.get("nature", ""), "emetteur": r.get("emetteur", ""),
              "codeEmetteur": r.get("codeEmetteur", ""), "changed_fields": r.changed_fields}
        for c in cols:
            old, new = prev.at[i, c + "_n"], r[c + "_n"]
            ev[c + "_old"], ev[c + "_new"] = old, new
            if c == "nb_titres_emis":
                ev["change"] = new - old
                ev["change_pct"] = round(100 * (new - old) / old, 4) if old else None
        rows.append(ev)
    return pd.DataFrame(rows)


def _issuers(latest: Path, ref_latest, eq):
    """One row per issuer code: names (fr, ar, legal), sector, issuer-page id, its securities."""
    import pandas as pd
    rows = {}
    f = next((p for p in (latest / "mapping-emetteur.json", latest / "mapping-emetteur") if p.exists()), None)
    if f is not None:
        try:
            raw = json.loads(f.read_text(encoding="utf-8-sig"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            raw = {}
        items = (list(raw.items()) if isinstance(raw, dict)
                 else [(d.get("isin") or d.get("code"), d) for d in raw if isinstance(d, dict)])
        for code, v in items:
            if not code or not isinstance(v, dict):
                continue
            rows[code] = {"issuer_code": code, "page_nid": str(v.get("nid") or ""),
                          "ticker": str(v.get("mnemo") or v.get("code") or "").strip(),
                          "name_fr": str(v.get("fr") or v.get("libelle") or "").strip(),
                          "name_ar": str(v.get("ar") or "").strip(),
                          "sector_fr": str(v.get("sector_fr") or "").strip(),
                          "sector_en": str(v.get("sector_en") or "").strip(),
                          "sector_ar": str(v.get("sector_ar") or "").strip()}
    if len(ref_latest) and "codeEmetteur" in ref_latest.columns:
        for code, g in ref_latest.groupby("codeEmetteur"):
            code = code.strip()
            if not code:
                continue
            r = rows.setdefault(code, {"issuer_code": code})
            r["referentiel_name"] = g["emetteur"].str.strip().mode().iat[0] if "emetteur" in g else ""
            r["n_securities"] = len(g)
            r["natures"] = ";".join(sorted(set(g["nature"].str.strip()) - {""})) if "nature" in g else ""
    if len(eq):
        last = eq.sort_values("date").drop_duplicates("isin", keep="last")
        for x in last.itertuples():
            r = rows.setdefault(x.isin, {"issuer_code": x.isin})
            r["legal_name"] = x.issuer_legal_name
            r["listed_market"] = x.market
            r.setdefault("ticker", x.ticker)
    cols = ["issuer_code", "ticker", "name_fr", "legal_name", "referentiel_name", "name_ar", "sector_fr",
            "sector_en", "sector_ar", "listed_market", "page_nid", "n_securities", "natures"]
    iss = pd.DataFrame(list(rows.values())).reindex(columns=cols).sort_values("issuer_code")
    iss["n_securities"] = pd.to_numeric(iss["n_securities"], errors="coerce").astype("Int64")
    return iss


STATIC_COLS = ["ticker", "name", "issuer_legal_name", "sector", "market", "segment", "compartment", "group",
               "quotation"]


def _with_bulletins(eq, prices_csv: Path):
    """Complete equity_daily with the daily bulletins (bvmt prices -> prices.csv), adds `source`:
      histdata                 row as published in the data files
      bulletin                 session missing from the data files, rebuilt from the bulletin: reference, open,
                               high, low, close (c1, c2, c4, c5, c6); untraded rows get histdata's convention
                               (open/high/low/vwap/trades/volume/turnover = 0); traded rows have no volumes;
                               static fields from the previous histdata day; shares_issued carried forward only
                               when the same before and after the gap (no capital event); the rest blank
      histdata+bulletin_ref    data-file reference price differs from the bulletin (2026-08-03: it repeated the
                               07-30 close) -> bulletin reference, change_pct recomputed
    """
    import numpy as np
    import pandas as pd
    eq = eq.copy()
    eq["source"] = "histdata"
    if not prices_csv.exists():
        print(f"  (no {prices_csv}: equity_daily not completed from bulletins)")
        return eq
    b = pd.read_csv(prices_csv, dtype={"date": str, "isin": str})
    b = b[b["isin"].isin(set(eq["isin"]))].drop_duplicates(["date", "isin"], keep="last")
    pct = lambda close, ref: (100 * (close / ref - 1)).round(2)

    # 1. wrong reference prices in the data files
    m = eq.reset_index().merge(b[["date", "isin", "c1"]], on=["date", "isin"])
    bad = m[(m.c1 - m.ref_price).abs() > 1e-6]
    idx = bad["index"].values
    eq.loc[idx, "ref_price"] = bad.c1.values
    eq.loc[idx, "change_pct"] = pct(eq.loc[idx, "close"], eq.loc[idx, "ref_price"])
    eq.loc[idx, "source"] = "histdata+bulletin_ref"
    if len(bad):
        print(f"  reference price taken from the bulletin for {len(bad)} rows on {sorted(bad.date.unique())}")

    # 2. sessions missing from the data files
    have = set(eq.date)
    nb = b[~b.date.isin(have)].copy()
    if not len(nb):
        return eq
    new = pd.DataFrame({"date": nb.date, "isin": nb["isin"]})
    for col, c in (("ref_price", "c1"), ("open", "c2"), ("high", "c4"), ("low", "c5"), ("close", "c6")):
        new[col] = nb[c].values
    untraded = nb.c2.isna().values
    for col in ("open", "high", "low", "vwap", "trades", "volume_shares", "turnover_tnd"):
        new.loc[untraded, col] = 0.0
    new["change_pct"] = pct(new.close, new.ref_price)
    new["source"] = "bulletin"
    allr = pd.concat([eq, new], ignore_index=True).sort_values(["isin", "date"]).reset_index(drop=True)
    is_new = allr.source.eq("bulletin")
    g = allr.groupby("isin")
    for col in STATIC_COLS:
        allr[col] = allr[col].where(~is_new)
        allr[col] = g[col].ffill()
    prev = allr.shares_issued.where(~is_new).groupby(allr["isin"]).ffill()
    nxt = allr.shares_issued.where(~is_new).groupby(allr["isin"]).bfill()
    same = (prev == nxt) | (prev.notna() & nxt.isna())          # gap at the very end: nothing to contradict
    allr.loc[is_new, "shares_issued"] = np.where(same[is_new], prev[is_new], np.nan)
    kept_blank = int((is_new & ~same).sum())
    print(f"  {is_new.sum()} rows for {nb.date.nunique()} sessions added from bulletins"
          + (f" ({kept_blank} without shares_issued: count changed across the gap)" if kept_blank else ""))
    return allr


def derive(out: Path) -> dict:
    """history/ -> derived/: equity_daily, foreign_holdings_daily, securities_history,
    securities_latest, issuers. Returns {file: rows}."""
    import pandas as pd
    hist, latest, dst = out / "history", out / "latest", out / "derived"
    dst.mkdir(parents=True, exist_ok=True)
    done = {}

    mr = load_table(hist, "market_resume__data")
    eq = mr.iloc[0:0]
    if len(mr):
        keep = pd.Series(True, index=mr.index)
        for c, v in (("categorie", "Titres de Capital"), ("ligne", "Ligne Mère")):
            if c in mr.columns:
                keep &= mr[c].str.strip() == v
        eq = _pick(mr[keep], EQUITY_COLS, EQUITY_NUM).sort_values(["isin", "date"])
        eq = _with_bulletins(eq, out.parent / "prices.csv")     # <out>/bvmt/prices.csv from `bvmt prices`
        eq.to_csv(dst / "equity_daily.csv", index=False)
        done["equity_daily.csv"] = len(eq)
        del mr

    fe = load_table(hist, "detail_etr__data")
    if len(fe):
        fh = _pick(fe, FOREIGN_COLS, FOREIGN_NUM).sort_values(["isin", "date"]).reset_index(drop=True)
        fh["foreign_pct_exact"] = (100 * fh.foreign_shares / fh.shares_listed).round(4)
        g = fh.groupby("isin")
        fh["prev_date"] = g["date"].shift()
        fh["foreign_shares_change"] = fh.foreign_shares - g["foreign_shares"].shift()
        fh.to_csv(dst / "foreign_holdings_daily.csv", index=False)
        done["foreign_holdings_daily.csv"] = len(fh)

    ref = load_table(hist, "referentiel_bourse__data")
    ref_latest = ref.iloc[0:0]
    if len(ref) and "isincode" in ref.columns:
        sh = _securities_history(ref)
        sh.to_csv(dst / "securities_history.csv", index=False)
        ref_latest = sh.drop_duplicates("isincode", keep="last")       # sh is sorted by isin, then date
        ref_latest.to_csv(dst / "securities_latest.csv", index=False)
        done["securities_history.csv"] = len(sh)
        ce = _capital_events(sh)
        ce.to_csv(dst / "capital_events.csv", index=False)
        done["capital_events.csv"] = len(ce)
        done["securities_latest.csv"] = len(ref_latest)
        del ref

    iss = _issuers(latest, ref_latest, eq)
    if len(iss):
        iss.to_csv(dst / "issuers.csv", index=False)
        done["issuers.csv"] = len(iss)
    for k, v in done.items():
        print(f"  derived/{k}: {v:,} rows")
    return done


def to_rows(raw: bytes) -> list[dict]:
    text = raw.decode("utf-8-sig", errors="replace").strip()
    if not text:
        return []
    if text[0] == "[" or (text[0] == "{" and "\n" not in text.strip()):
        data = json.loads(text)
        if isinstance(data, dict):
            data = next((v for v in data.values() if isinstance(v, list)), [data])
        return [d if isinstance(d, dict) else {"value": d} for d in data]
    rows = []
    for line in text.splitlines():
        line = line.strip().rstrip(",")
        if line:
            try:
                obj = json.loads(line)
                rows.append(obj if isinstance(obj, dict) else {"value": obj})
            except json.JSONDecodeError:
                rows.append({"_unparsed": line[:500]})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="raw")
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--merge", action="store_true",
                    help="only merge history/<table>/*.csv into merged/<table>.csv (duplicates removed), then --derive")
    ap.add_argument("--derive", action="store_true", help="only rebuild derived/ from history/ (no download)")
    ap.add_argument("--delay", type=float, default=1.5)
    ap.add_argument("--lang", default="", help="'' French pages (default) or /en")
    ap.add_argument("--base", default=None, help="testing only")
    a = ap.parse_args()
    import pandas as pd

    if a.merge or a.derive:
        out = Path(a.out) / "bvmt" / "histdata"
        hist = out / "history"
        if not hist.is_dir():
            raise SystemExit(f"no {hist}: run python -m ownership.collector.scrapers.bvmt_histdata --out {a.out} first")
        if a.merge:
            mdir = out / "merged"
            mdir.mkdir(parents=True, exist_ok=True)
            for tdir in sorted(p for p in hist.iterdir() if p.is_dir()):
                parts = [pd.read_csv(f, dtype=str, keep_default_na=False) for f in sorted(tdir.glob("*.csv"))]
                if parts:
                    df, n_drop, n_rev = dedupe(tdir.name, pd.concat(parts, ignore_index=True))
                    df.to_csv(mdir / f"{tdir.name}.csv", index=False)
                    print(f"  {tdir.name}: {len(parts)} days, {len(df):,} rows"
                          + (f" ({n_drop:,} duplicates dropped, {n_rev:,} revised keys: newest kept)" if n_drop else ""))
        print("derived tables")
        derive(out)
        return
    base = (a.base or BASE).rstrip("/")
    client = PoliteClient(delay=a.delay)
    client.s.headers.update({"Referer": base + a.lang + "/historique", "Accept": "application/json, */*"})
    out = Path(a.out) / "bvmt" / "histdata"
    print("discovering data files")
    files = discover(client, base, [a.lang + "/historique", a.lang + "/market-watch"])
    print(f"{len(files)} data files known: {', '.join(sorted(files))}")
    if a.list_only:
        return
    (out / "latest").mkdir(parents=True, exist_ok=True)
    (out / "history").mkdir(parents=True, exist_ok=True)
    report, structure = [], {}
    for name, url in sorted(files.items()):
        r = client.get(url)
        if r is None or r.status_code != 200 or not r.content:
            code = r.status_code if r is not None else "no response"
            print(f"  ! {name}: {code}")
            report.append({"name": name, "url": url, "status": code})
            continue
        fname = name if Path(name).suffix else name + ".json"
        latest = out / "latest" / fname
        sha = hashlib.sha256(r.content).hexdigest()
        changed = "new"
        if latest.exists():
            old_sha = hashlib.sha256(latest.read_bytes()).hexdigest()
            if old_sha == sha:
                changed = "unchanged"
            else:
                arch = out / "archive" / date.fromtimestamp(latest.stat().st_mtime).isoformat()
                arch.mkdir(parents=True, exist_ok=True)
                with latest.open("rb") as src, gzip.open(arch / (fname + ".gz"), "wb") as dst:   # ~10x smaller
                    shutil.copyfileobj(src, dst)
                changed = "changed (previous archived)"
        latest.write_bytes(r.content)
        stats = explode(Path(fname).stem, latest, out / "history", structure)     # streamed from disk
        first, last = (stats["dates"][0], stats["dates"][-1]) if stats["dates"] else ("", "")
        report.append({"name": fname, "url": url, "status": 200, "bytes": len(r.content), "rows": stats["records"],
                       "days": len(stats["dates"]), "first": first, "last": last,
                       "tables": " | ".join(f"{t}:{n}" for t, n in stats["tables"].items()),
                       "duplicates_dropped": sum(stats["dropped"].values()),
                       "revised_keys": sum(stats["revised"].values()),
                       "sha256": sha, "changed": changed})
        print(f"  {fname}: {len(r.content):,} bytes, {stats['records']} records, {len(stats['dates'])} days"
              + (f" ({first} .. {last})" if first else "") + f", {changed}")
        for t, nrows in stats["tables"].items():
            nd, nr = stats["dropped"].get(t, 0), stats["revised"].get(t, 0)
            extra = f" ({nd:,} duplicates dropped" + (f", {nr:,} revised keys: newest kept)" if nr else ")") if nd else ""
            if t != Path(fname).stem or extra:
                print(f"      -> {t}: {nrows:,} rows{extra}")
    with (out / "files.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["name", "url", "status", "bytes", "rows", "days", "first", "last", "tables",
                               "duplicates_dropped", "revised_keys", "sha256", "changed"])
        w.writeheader()
        w.writerows(report)
    with (out / "structure.txt").open("w", encoding="utf-8") as f:
        for table, st in sorted(structure.items()):
            f.write(f"== {table}  ({st['records']:,} records)\n")
            for k, v in st["fields"].items():
                f.write(f"   {k} = {v}\n")
            for k, n in st["lists"].items():
                f.write(f"   [list] {k}: {n:,} items -> table {table}__{k}\n")
    print(f"report -> {out / 'files.csv'}")
    print(f"structure (send this one back) -> {out / 'structure.txt'}")
    print(f"tables, one CSV per day -> {out / 'history'}/<table>/<date>.csv   (merge: python -m ownership.collector.scrapers.bvmt_histdata --merge)")
    print("derived tables")
    derive(out)
    print(f"clean tables -> {out / 'derived'}/")


if __name__ == "__main__":
    main()
