"""ilboursa.com: daily volume history of every BVMT share (2006-11 -> today) + company profile pages.

Why: the exchange's daily bulletins print prices but NO volume; the exchange's data files (histdata) only keep 2026.
ilboursa keeps open / high / low / close / volume (shares, central order book, block trades NOT included) per share
since 2006-11. Checked 2026-11-07: its 2026 volume = the exchange's `volume_shares` (histdata) on every day compared.

    python -m ownership.collector.scrapers.ilboursa tickers  --out test4        # share list of the site's own dropdown
    python -m ownership.collector.scrapers.ilboursa histos   --out test4 [--tickers BH,BIAT] [--refresh-days 45]
    python -m ownership.collector.scrapers.ilboursa profiles --out test4        # "Profil société" pages (shareholders, managers, 5-year figures)
    python -m ownership.collector.scrapers.ilboursa news     --out test4        # per-company headlines (date, title, link), ~2016 -> today
    python -m ownership.collector.scrapers.ilboursa build    --out test4 [--kaggle test4/external/ilboursa_kaggle]

Source facts (read from the site 2026-11-07; robots.txt allows these pages):
- history page /marches/historiques/<T> loads its table with POST /api/general/GetHistos
  {ticker, datedeb, datefin, xperiod: 0 daily | 7 | 30 | 91 | 365 yearly}; at most 3 months per daily request
  (error "toolong"), "nodata" outside the share's life. The yearly series is returned in full -> first year.
- prices AND volumes are ADJUSTED for some splits / bonus issues (not all: e.g. not for PLAST / PGH 2026, not for most
  SFBT / Air Liquide bonus issues), never for dividends. Volumes move with prices (10-for-1 splits of BT / SOTUV 2010:
  volume flat across the split). So per day: ratio = ilboursa close / bulletin close (prices_history), raw price =
  ilboursa / ratio, raw volume = ilboursa volume * ratio. The ratio is smoothed per share (rolling median) so one
  misprinted bulletin day does not move the volume.
- the "Volume MDT" column of the page is computed in the browser (volume x (high+low)/2): not data, not kept.

Outputs (<out>/ilboursa/): raw/<T>/<YYYY>Q<n>.json (responses as received), tickers.csv, daily_raw.csv,
daily_unadjusted.csv, adjustment_steps.csv, profiles/<T>.html, profiles.csv, profile_shareholders.csv,
profile_financials.csv, news.csv; <out>/checks/ilboursa_report.txt, ilboursa_adjustments_review.csv.
The volumes go into <out>/bvmt/prices_history_plus.csv through scrapers/price_panel.py.
Phone / fax numbers of the profile pages are not kept.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from ownership.collector.scrapers.common import PoliteClient  # noqa: E402

BASE = "https://www.ilboursa.com"
API = BASE + "/api/general/GetHistos"
NOT_SHARES = {"PX1", "TBIDX"}            # TUNINDEX, bond index
UA = "ownership-graph-research/0.1 (personal research on Tunisian listed companies; polite, 1 request / 2.5 s)"


def client(delay=2.5) -> PoliteClient:
    return PoliteClient(delay=delay, user_agent=UA)


# ---------------------------------------------------------------------------------------------------------- tickers
def tickers(out: Path, c: PoliteClient | None = None) -> pd.DataFrame:
    d = out / "ilboursa"
    d.mkdir(parents=True, exist_ok=True)
    c = c or client()
    r = c.get(BASE + "/marches/historiques/BIAT")
    if r is None or r.status_code != 200:
        raise SystemExit("history page not reachable")
    sel = re.search(r'<select id="dpShares".*?</select>', r.text, re.S).group(0)
    rows = [{"ticker": t.strip(), "name": html.unescape(n).strip()}
            for t, n in re.findall(r'<option value="([^"]+)">([^<]+)', sel)]
    t = pd.DataFrame(rows)
    t.to_csv(d / "tickers.csv", index=False)
    print(f"{len(t)} tickers -> {d / 'tickers.csv'}")
    return t


# ----------------------------------------------------------------------------------------------------------- histos
def post(c: PoliteClient, ticker: str, d1: str, d2: str, period: int = 0):
    r = c.request("POST", API, json={"ticker": ticker, "datedeb": d1, "datefin": d2, "xperiod": str(period)},
                  headers={"Referer": f"{BASE}/marches/historiques/{ticker}"})
    if r is None or r.status_code != 200:
        return None, f"http {getattr(r, 'status_code', 'none')}"
    try:
        j = r.json()
    except ValueError:
        return None, "not json"
    if j.get("lst") in ("", None):
        return [], j.get("error") or "empty"
    return j["lst"], ""


def quarters(first: date, last: date):
    y, q = first.year, (first.month - 1) // 3
    while date(y, 3 * q + 1, 1) <= last:
        start = date(y, 3 * q + 1, 1)
        end = (date(y + (q == 3), (3 * q + 3) % 12 + 1, 1)) - timedelta(days=1)
        yield f"{y}Q{q + 1}", start, end
        y, q = (y + 1, 0) if q == 3 else (y, q + 1)


def histos(out: Path, only: list[str] | None = None, refresh_days: int = 45, since: str = "2006-01-01") -> None:
    d = out / "ilboursa"
    c = client()
    tk = pd.read_csv(d / "tickers.csv") if (d / "tickers.csv").exists() else tickers(out, c)
    today = date.today()
    todo = [t for t in tk.ticker if t not in NOT_SHARES and (not only or t in only)]
    n_req = 0
    for i, t in enumerate(todo, 1):
        td = d / "raw" / t
        td.mkdir(parents=True, exist_ok=True)
        yf = td / "yearly.json"
        if not yf.exists() or (today - date.fromtimestamp(yf.stat().st_mtime)).days > 30:
            lst, err = post(c, t, "2000-01-01", today.isoformat(), 365)
            n_req += 1
            yf.write_text(json.dumps({"fetched_at": now(), "ticker": t, "error": err, "lst": lst}, ensure_ascii=False))
        y = json.loads(yf.read_text())
        if not y["lst"]:
            print(f"[{i}/{len(todo)}] {t}: no yearly data ({y['error']})")
            continue
        first = max(datetime.strptime(y["lst"][0]["Date"], "%d/%m/%Y").date(), date.fromisoformat(since))
        last_year = int(y["lst"][-1]["Date"][-4:])
        end = today if last_year >= today.year - 1 else date(last_year, 12, 31)
        got = 0
        for name, a, b in quarters(first, end):
            f = td / f"{name}.json"
            if f.exists() and (today - b).days > refresh_days:
                continue
            lst, err = post(c, t, a.isoformat(), min(b, today).isoformat())
            n_req += 1
            if err == "toolong":                     # never seen with calendar quarters; split per month
                lst, err = [], ""
                for m in range(3):
                    ma = date(a.year, a.month + m, 1)
                    mb = (date(ma.year + (ma.month == 12), ma.month % 12 + 1, 1)) - timedelta(days=1)
                    part, e2 = post(c, t, ma.isoformat(), min(mb, today).isoformat())
                    n_req += 1
                    lst += part or []
                    err = err or (e2 if e2 != "nodata" else "")
            if lst is None:
                print(f"  {t} {name}: {err} (not saved, retried next run)")
                continue
            f.write_text(json.dumps({"fetched_at": now(), "ticker": t, "from": a.isoformat(), "to": b.isoformat(),
                                     "error": err, "lst": lst}, ensure_ascii=False))
            got += len(lst)
        print(f"[{i}/{len(todo)}] {t}: from {first}, {got} new rows, {n_req} requests so far", flush=True)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------------------------------------- profiles
def _text(fragment: str) -> str:
    t = re.sub(r"<script.*?</script>", " ", fragment, flags=re.S)
    t = re.sub(r"<br\s*/?>", "\n", t)
    t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    return re.sub(r"[ \t\r\f\v]+", " ", t)


def num_fr(s: str):
    s = (s or "").replace("\xa0", " ").replace(" ", "").replace("%", "").strip()
    if s in ("", "-"):
        return None
    try:
        return float(s.replace(",", "."))
    except ValueError:
        return None


def parse_profile(t: str, page: str) -> tuple[dict, list[dict], list[dict]]:
    body = page[page.find("Profil soci"):] if "Profil soci" in page else page
    txt = _text(body)
    one = lambda pat: (re.search(pat, txt, re.S).group(1).strip() if re.search(pat, txt, re.S) else "")
    prof = {
        "ticker": t,
        "isin": one(r"ISIN\s*:\s*(TN[A-Z0-9]{10})"),
        "description": one(r"La soci[ée]t[ée]\s*:\s*(.*?)\s*T[ée]l[ée]phone\s*:"),
        "address": one(r"Adresse\s*:\s*(.*?)\s*Dirigeants\s*:"),
        "managers": one(r"Dirigeants\s*:\s*(.*?)\s*Nombre de titres"),
        "shares": num_fr(one(r"Nombre de titres\s*:\s*([\d\s\xa0]+)")),
        "free_float_pct": num_fr(one(r"Flottant\s*:\s*([\d,]+)\s*%")),
        "valuation_mtnd": num_fr(one(r"Valorisation de la soci[ée]t[ée]\s*:\s*([\d\s,]+)\s*MTND")),
        "shareholders_raw": one(r"Principaux actionnaires\s*(.*?)\s*Les chiffres sont"),
    }
    holders = []
    for part in prof["shareholders_raw"].split(";"):
        if "*" in part:
            n, p = part.rsplit("*", 1)
            holders.append({"ticker": t, "holder": n.strip(), "pct": num_fr(p)})
    fin = []
    unit = (re.search(r"Les chiffres sont en (\w+) de dinars", txt) or [None, "milliers"])[1]
    tb = re.search(r'<table[^>]*tabSociete[^>]*>(.*?)</table>', page, re.S)
    if tb:                                       # read cell by cell: empty first cell = growth rows start a year later
        years = [int(y) for y in re.findall(r"<th>\s*(\d{4})\s*</th>", tb.group(1))]
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", tb.group(1), re.S):
            cells = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<td[^>]*>(.*?)</td\s*>", tr, re.S)]
            if len(cells) < 2:
                continue
            label, vals = cells[0], cells[1:]
            for y, x in zip(years, vals):
                if x in ("", "-"):
                    continue
                fin.append({"ticker": t, "item": label, "year": y, "value": num_fr(x),
                            "unit": "pct" if x.endswith("%") else "ratio" if label == "PER" else
                            (f"{unit} TND" if label in ("Chiffre d'affaires", "Résultat net") else "TND")})
    return prof, holders, fin


def profiles(out: Path, refetch: bool = False) -> None:
    d = out / "ilboursa"
    pdir = d / "profiles"
    pdir.mkdir(parents=True, exist_ok=True)
    c = client()
    tk = pd.read_csv(d / "tickers.csv")
    P, H, F = [], [], []
    for t in tk.ticker:
        if t in NOT_SHARES:
            continue
        f = pdir / f"{t}.html"
        if refetch or not f.exists():
            r = c.get(f"{BASE}/marches/societe/{t}")
            if r is None or r.status_code != 200:
                print(f"  {t}: profile http {getattr(r, 'status_code', 'none')}")
                continue
            f.write_text(r.text, encoding="utf-8")
        p, h, fi = parse_profile(t, f.read_text(encoding="utf-8"))
        p["fetched"] = date.fromtimestamp(f.stat().st_mtime).isoformat()
        P.append(p)
        H += [{**x, "as_seen": p["fetched"]} for x in h]
        F += fi
    pd.DataFrame(P).to_csv(d / "profiles.csv", index=False)
    pd.DataFrame(H).to_csv(d / "profile_shareholders.csv", index=False)
    pd.DataFrame(F).to_csv(d / "profile_financials.csv", index=False)
    print(f"profiles {len(P)}, shareholder rows {len(H)}, financial values {len(F)} -> {d}")


# ------------------------------------------------------------------------------------------------------------- news
def parse_news(page: str) -> list[dict]:
    """Headlines of /marches/news_valeur?s=<T>&p=<n>: 'dd/mm/yy HH:MM' then the linked title."""
    body = page[page.find("Actualit"):] if "Actualit" in page else page
    out = []
    for m in re.finditer(r"(\d{2}/\d{2}/\d{2})\s*(?:<[^>]+>\s*)*(\d{2}:\d{2})(.*?)<a[^>]+href=\"/?([^\"]*_\d{3,})\"[^>]*>(.*?)</a>",
                         body, re.S):
        d, hm, between, url, title = m.groups()
        if re.search(r"\d{2}/\d{2}/\d{2}\s*(?:<[^>]+>\s*)*\d{2}:\d{2}", between):
            continue
        out.append({"published": datetime.strptime(d + " " + hm, "%d/%m/%y %H:%M").isoformat(sep=" "),
                    "title": html.unescape(re.sub(r"<[^>]+>", "", title)).strip(),
                    "url": BASE + ("" if url.startswith("/") else "/marches/") + url})   # links relative to /marches/
    return out


def news(out: Path, only: list[str] | None = None, max_pages: int = 40, refresh: bool = False) -> None:
    """Per-company headline lists (date, title, link; no article text). Stops at the first page without headlines;
    with an existing news.csv and without --refresh, stops at the first page whose headlines are all known."""
    d = out / "ilboursa"
    c = client()
    tk = pd.read_csv(d / "tickers.csv")
    f = d / "news.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["ticker", "published", "title", "url"])
    known = set(zip(old.ticker, old.url))
    rows = []
    for t in tk.ticker:
        if t in NOT_SHARES or (only and t not in only):
            continue
        n_new = 0
        for p in range(1, max_pages + 1):
            r = c.get(f"{BASE}/marches/news_valeur?s={t}" + (f"&p={p}" if p > 1 else ""))
            if r is None or r.status_code != 200:
                break
            items = parse_news(r.text)
            if not items:
                break
            fresh = [x for x in items if (t, x["url"]) not in known]
            rows += [{"ticker": t, **x} for x in fresh]
            n_new += len(fresh)
            if not fresh and not refresh:
                break
        print(f"  {t}: {n_new} new headlines", flush=True)
    a = pd.concat([old, pd.DataFrame(rows)], ignore_index=True).drop_duplicates(["ticker", "url"])
    a.sort_values(["ticker", "published"]).to_csv(f, index=False)
    print(f"news.csv: {len(a):,} headlines of {a.ticker.nunique()} shares, {a.published.min()} -> {a.published.max()}")


# ------------------------------------------------------------------------------------------------------------ build
def load_raw(d: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((d / "raw").glob("*/*Q*.json")):
        j = json.loads(f.read_text())
        for x in j["lst"] or []:
            rows.append((j["ticker"], x["Date"], x["Open"], x["High"], x["Low"], x["Close"], x["Volume"], f.stem,
                         j["fetched_at"][:10]))
    a = pd.DataFrame(rows, columns=["ticker", "date", "open", "high", "low", "close", "volume", "window", "fetched"])
    a["date"] = pd.to_datetime(a.date, format="%d/%m/%Y")
    return a.sort_values(["ticker", "date", "fetched"]).drop_duplicates(["ticker", "date"], keep="last")


def security_map(out: Path, tk: pd.DataFrame, ph: pd.DataFrame) -> dict:
    """ilboursa ticker -> our security_id: same ticker in prices_history, else the name resolver (delisted shares)."""
    by_ticker = ph.dropna(subset=["ticker"]).groupby("ticker").security_id.agg(lambda s: s.value_counts().index[0])
    from ownership.collector.scrapers.bvmt_link import Resolver
    res = Resolver(out)
    m = {}
    for t, n in zip(tk.ticker, tk.name):
        if t in NOT_SHARES:
            continue
        if t in by_ticker:
            m[t] = (by_ticker[t], "ticker")
            continue
        isin, sid, how, score = res.resolve(n, t)
        if sid:
            m[t] = (sid, f"name:{how}")
    return m


def unadjust(j: pd.DataFrame) -> pd.DataFrame:
    """j: ilboursa rows of one share merged with our bulletin close (`b_close`). Adds ratio, raw prices, raw volume."""
    j = j.sort_values("date").copy()
    ok = j.b_close.gt(0) & j.close.gt(0)
    j["ratio_day"] = (j.close / j.b_close).where(ok)
    s = j.ratio_day.dropna()
    med = s.rolling(9, center=True, min_periods=3).median()
    j["ratio"] = med.reindex(j.index)
    j["ratio_from"] = j.ratio.notna().map({True: "same_day", False: "nearest"})
    j["ratio"] = j.ratio.ffill().bfill()          # days without a bulletin row: nearest smoothed ratio
    j["ratio"] = j.ratio.fillna(1.0)
    j.loc[j.ratio_day.isna() & j.ratio.eq(1.0) & s.empty, "ratio_from"] = "none"
    for col in ("open", "high", "low", "close"):
        j[f"{col}_raw"] = (j[col] / j.ratio).round(3)
    j["volume_book"] = (j.volume * j.ratio).round().astype("Int64")
    j["price_check"] = ((j.ratio_day / j.ratio - 1).abs() <= 0.005).where(j.ratio_day.notna())
    return j


def steps(u: pd.DataFrame) -> pd.DataFrame:
    """Dates where ilboursa's adjustment ratio changes for good (> 2 %): its view of splits / bonus issues."""
    out = []
    for sid, g in u[u.ratio_from == "same_day"].groupby("security_id"):
        g = g.sort_values("date")
        prev, prev_d = None, None
        for d, r in zip(g.date, g.ratio):
            if prev is not None and abs(r / prev - 1) > 0.02:
                out.append({"security_id": sid, "ticker": g.ticker.iloc[0], "date": d.date().isoformat(),
                            "prev_date": prev_d.date().isoformat(), "share_factor": round(r / prev, 4)})
            prev, prev_d = r, d
    s = pd.DataFrame(out)
    if len(s):                                   # a step and its reverse within 15 days = noise, drop both
        keep = []
        for sid, g in s.groupby("security_id"):
            g = g.reset_index(drop=True)
            skip = set()
            for i in range(len(g)):
                if i in skip:
                    continue
                if i + 1 < len(g) and (pd.Timestamp(g.date[i + 1]) - pd.Timestamp(g.date[i])).days <= 15 \
                        and abs(g.share_factor[i] * g.share_factor[i + 1] - 1) < 0.03:
                    skip |= {i, i + 1}
                    continue
                keep.append(g.iloc[i])
        s = pd.DataFrame(keep)
    return s


def build(out: Path, kaggle: Path | None = None) -> None:
    d = out / "ilboursa"
    (out / "checks").mkdir(exist_ok=True)
    tk = pd.read_csv(d / "tickers.csv")
    a = load_raw(d)
    a.to_csv(d / "daily_raw.csv", index=False)
    ph = pd.read_csv(out / "bvmt" / "prices_history.csv", low_memory=False, parse_dates=["date"])
    smap = security_map(out, tk, ph)
    a = a[a.ticker.isin(smap)].copy()
    a["security_id"] = a.ticker.map(lambda t: smap[t][0])
    a["link"] = a.ticker.map(lambda t: smap[t][1])
    b = ph[["security_id", "date", "open", "close", "flag"]].rename(columns={"close": "b_close", "open": "b_open",
                                                                           "flag": "b_flag"})
    b = b.drop_duplicates(["security_id", "date"])
    j = a.merge(b, on=["security_id", "date"], how="left")
    u = pd.concat([unadjust(g) for _, g in j.groupby("security_id")], ignore_index=True)
    cols = ["security_id", "ticker", "date", "open_raw", "high_raw", "low_raw", "close_raw", "volume_book", "ratio",
            "ratio_from", "price_check", "b_close", "open", "high", "low", "close", "volume", "window", "fetched", "link"]
    u[cols].to_csv(d / "daily_unadjusted.csv", index=False)

    bdays = set(ph.date)
    gap = u[~u.date.isin(bdays)]                 # merged into prices_history_plus by scrapers/price_panel.py

    # adjustment steps vs our factors (step 4)
    st = steps(u)
    st.to_csv(d / "adjustment_steps.csv", index=False)
    af = pd.read_csv(out / "bvmt" / "adjustment_factors.csv", parse_dates=["ex_date"])
    rev = []
    for _, r in st.iterrows():
        c = af[(af.security_id == r.security_id) & ((af.ex_date - pd.Timestamp(r.date)).dt.days.abs() <= 7)]
        best = c.iloc[(c.factor - r.share_factor).abs().argsort()[:1]] if len(c) else None
        rr = {**r.to_dict(), "our_ex_date": None, "our_factor": None, "our_kind": None, "our_used": None}
        if best is not None:
            rr.update(our_ex_date=best.ex_date.iloc[0].date().isoformat(), our_factor=best.factor.iloc[0],
                      our_kind=best.kind.iloc[0], our_used=int(best.used.iloc[0]))
        agree = rr["our_factor"] is not None and abs(rr["our_factor"] - r.share_factor) <= 0.02 * rr["our_factor"]
        rr["status"] = ("no ex-date in ours" if rr["our_factor"] is None else
                        "agree, used by us" if agree and rr["our_used"] == 1 else
                        "agree, NOT used by us" if agree else "factor differs")
        rev.append(rr)
    rev = pd.DataFrame(rev)
    confirmed = af[(af.used == 1) & (af.ex_date >= u.date.min())]
    miss = [x for _, x in confirmed.iterrows()
            if not len(st) or not ((st.security_id == x.security_id) &
                                   ((pd.to_datetime(st.date) - x.ex_date).dt.days.abs() <= 7)).any()]
    if len(miss):
        rev = pd.concat([rev, pd.DataFrame([{"security_id": x.security_id, "date": None, "our_ex_date": x.ex_date.date().isoformat(),
                                             "our_factor": x.factor, "our_kind": x.kind, "our_used": 1,
                                             "status": "ours only (ilboursa does not adjust)"} for x in miss])])
    rev.to_csv(out / "checks" / "ilboursa_adjustments_review.csv", index=False)

    # report
    L = [f"ilboursa build {date.today()}", f"raw rows {len(a):,} of {a.ticker.nunique()} shares linked "
         f"({len(smap)} of {len(tk) - len(NOT_SHARES)} tickers; not linked: "
         f"{sorted(set(tk.ticker) - set(smap) - NOT_SHARES)}), {a.date.min().date()} -> {a.date.max().date()}"]
    L.append("links by name: " + ", ".join(f"{t}->{s} ({h})" for t, (s, h) in smap.items() if h != "ticker"))
    have = u.ratio_day.notna()
    L.append(f"\nrows on a bulletin row of ours: {have.mean():.1%}; price check (raw close = bulletin close +-0.5 %): "
             f"{u.price_check.mean():.2%} of those")
    by = u.assign(y=u.date.dt.year).groupby("y").agg(rows=("ticker", "size"), shares=("ticker", "nunique"),
                                                      on_bulletin=("ratio_day", lambda s: s.notna().mean()),
                                                      price_ok=("price_check", "mean"),
                                                      adjusted=("ratio", lambda s: (s.sub(1).abs() > 0.005).mean()))
    L.append(by.round(3).to_string())
    untr = u[u.b_open.isna() & u.b_close.notna()]
    L.append(f"\nilboursa rows on days our bulletin shows the share UNTRADED: {len(untr):,} (volume kept, check)")
    traded = ph[(ph.open > 0) & (ph.date >= u.date.min())]
    cov = traded.merge(u[["security_id", "date"]], on=["security_id", "date"], how="left", indicator=True)
    L.append(f"our traded share-days since {u.date.min().date()} with an ilboursa volume: "
             f"{(cov._merge == 'both').mean():.1%} ({(cov._merge == 'left_only').sum():,} without)")
    gd = sorted(gap.date.dt.date.unique())
    L.append(f"\ndays without any bulletin filled from ilboursa: {len(gd)} days, {len(gap):,} rows: "
             + ", ".join(map(str, gd[:60])))
    hd = out / "bvmt" / "histdata" / "derived" / "equity_daily.csv"
    if hd.exists():
        e = pd.read_csv(hd, low_memory=False, usecols=["date", "ticker", "volume_shares", "source"], parse_dates=["date"])
        e = e[e.source != "bulletin"].dropna(subset=["volume_shares"])
        e["ticker"] = e.ticker.astype(str).str.strip()
        x = e.merge(u[["ticker", "date", "volume_book"]], on=["ticker", "date"])
        x = x[x.volume_shares > 0]
        L.append(f"\nvs the exchange's own volume (histdata 2026, {len(x):,} share-days): equal "
                 f"{(x.volume_book == x.volume_shares).mean():.1%}, within 1 % "
                 f"{((x.volume_book - x.volume_shares).abs() <= 0.01 * x.volume_shares).mean():.1%}")
    if len(rev):
        L.append("\nadjustment steps (ilboursa) vs adjustment_factors.csv:\n" + rev.status.value_counts().to_string())
    if kaggle and (kaggle / "ALL_DATA.csv").exists():
        k = pd.read_csv(kaggle / "ALL_DATA.csv", parse_dates=["Date"]).drop_duplicates(["Ticker", "Date"], keep="last")
        x = k.merge(a, left_on=["Ticker", "Date"], right_on=["ticker", "date"], how="outer", indicator=True)
        both = x[x._merge == "both"]
        tv = lambda c, v: c * v
        same_turn = ((tv(both.Close, both.Volume) - tv(both.close, both.volume)).abs()
                     <= 0.01 * tv(both.close, both.volume).clip(lower=1))
        rk = both.Close / both.close
        L.append(f"\nKaggle copy (amariaziz/tunisian-stock-market, ilboursa scraped 2023) vs ilboursa now: "
                 f"{len(both):,} common share-days; same volume {(both.Volume == both.volume).mean():.1%}, same turnover "
                 f"(close x volume, insensitive to re-adjustment) +-1 % {same_turn.mean():.1%}, same close "
                 f"{(rk.sub(1).abs() <= 0.005).mean():.1%}; only in Kaggle {(x._merge == 'left_only').sum():,} "
                 f"(in Kaggle's period), only in ilboursa {((x._merge == 'right_only') & x.date.between(k.Date.min(), k.Date.max())).sum():,}")
        L.append("Kaggle volumes that differ, by year: " + str(both[both.Volume != both.volume].Date.dt.year.value_counts().sort_index().to_dict()))
    rep = "\n".join(L)
    (out / "checks" / "ilboursa_report.txt").write_text(rep + "\n", encoding="utf-8")
    print(rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tickers", "histos", "profiles", "news", "build"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tickers", default="")
    ap.add_argument("--refresh-days", type=int, default=45, help="re-fetch quarters that ended less than N days ago")
    ap.add_argument("--refetch", action="store_true", help="profiles: fetch the pages again")
    ap.add_argument("--kaggle", default="", help="folder with the Kaggle copy (ALL_DATA.csv) to compare")
    a = ap.parse_args()
    out = Path(a.out)
    if a.cmd == "tickers":
        tickers(out)
    elif a.cmd == "histos":
        histos(out, [t for t in a.tickers.split(",") if t], a.refresh_days)
    elif a.cmd == "profiles":
        profiles(out, a.refetch)
    elif a.cmd == "news":
        news(out, [t for t in a.tickers.split(",") if t], refresh=a.refetch)
    else:
        build(out, Path(a.kaggle) if a.kaggle else None)


if __name__ == "__main__":
    main()
