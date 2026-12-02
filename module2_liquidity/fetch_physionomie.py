
import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

BASE = ("https://tunis-stockexchange.com/sites/default/files/pdf_export/"
        "{y}/{m:02d}/daily/{lang}/{lang}-physionomie-seance-{d:%Y-%m-%d}.pdf")
RAW_DIR = Path("data/raw/physionomie")
LOG_FILE = Path("logs/physionomie_download_log.csv")
HEADERS = {"User-Agent": "Mozilla/5.0 (academic project, ESPRIT / InvestIQ)"}


def url_for(d, lang="fr"):
    return BASE.format(y=d.year, m=d.month, d=d, lang=lang)


def get_pdf(session, url, retries=3, timeout=45):
    """Return (status, content_or_None). status: ok | missing | error."""
    for attempt in range(retries):
        try:
            r = session.get(url, headers=HEADERS, timeout=timeout)
            if r.status_code == 200 and r.content[:4] == b"%PDF":
                return "ok", r.content
            if r.status_code in (403, 404) or (r.status_code == 200 and r.content[:4] != b"%PDF"):
                return "missing", None
            err = f"http_{r.status_code}"
        except requests.RequestException as e:
            err = type(e).__name__
        time.sleep(2 * (attempt + 1))
    return err, None


def log_row(row):
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG_FILE.exists()
    with LOG_FILE.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "date", "status", "bytes", "url"])
        w.writerow(row)


def fetch(start, end, lang="fr", pause=0.7):
    out = RAW_DIR / lang
    out.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    days = pd.bdate_range(start, end)  # BVMT trades Mon-Fri; holidays show up as 'missing'
    n_ok = n_miss = n_skip = n_err = 0
    for d in days:
        f = out / f"{lang}-physionomie-seance-{d:%Y-%m-%d}.pdf"
        if f.exists() and f.stat().st_size > 10_000:
            n_skip += 1
            continue
        url = url_for(d, lang)
        status, content = get_pdf(session, url)
        if status == "ok":
            f.write_bytes(content)
            n_ok += 1
        elif status == "missing":
            n_miss += 1
        else:
            n_err += 1
        log_row([datetime.now().isoformat(timespec="seconds"), f"{d:%Y-%m-%d}",
                 status, len(content) if content else 0, url])
        print(f"{d:%Y-%m-%d}  {status}")
        time.sleep(pause)  # be polite to the server
    print(f"\nDone. downloaded={n_ok} already_had={n_skip} missing={n_miss} errors={n_err}")
    print(f"Log: {LOG_FILE}")


def probe(lang="fr", first_year=2018):
    """Check ~3 business days per month, going back, to see where this PDF format starts."""
    session = requests.Session()
    print("month      available")
    for p in pd.period_range(f"{first_year}-01", pd.Timestamp.today().to_period("M"), freq="M")[::-1]:
        days = pd.bdate_range(p.start_time, p.end_time)
        picks = [days[2], days[len(days) // 2], days[-3]] if len(days) >= 6 else list(days)
        hits = sum(get_pdf(session, url_for(d, lang), retries=1)[0] == "ok" for d in picks)
        print(f"{p}    {hits}/{len(picks)}")
        time.sleep(0.5)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("probe").add_argument("--lang", default="fr")
    pf = sub.add_parser("fetch")
    pf.add_argument("start")
    pf.add_argument("end")
    pf.add_argument("--lang", default="fr")
    a = ap.parse_args()
    if a.cmd == "probe":
        probe(a.lang)
    else:
        fetch(a.start, a.end, a.lang)
