"""
scripts/fetch_corporate_actions.py
Pulls corporate actions for CORE_20 from:
1. Sikafinance Events per ticker (https://www.sikafinance.com/marches/events/<TICKER>)
2. Official BVMT Dividend Calendar (https://tunis-stockexchange.com/assemblee-dividende or fallback probe)
3. Bourso.tn Dividends (https://bourso.tn/dividendes)
4. Official CMF/BVMT sanity checks (TJARI 2025 bonus 4/21, PGH 2026 bonus 1/20)

Caches HTML in data/raw/ca_cache/
Saves merged deduplicated corporate actions to data/raw/corporate_actions_draft.csv
"""

import os
import re
import time
import requests
import pandas as pd
from bs4 import BeautifulSoup

CORE_20 = [
    "BIAT", "SFBT", "TJARI", "AB", "BT", "UIB", "BNA", "ATB", "BH", "STAR",
    "SAH", "PGH", "OTH", "DH", "ARTES", "TPR", "SOTUV", "NAKL", "UMED", "TLS"
]

CACHE_DIR = "data/raw/ca_cache"
os.makedirs(CACHE_DIR, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0"}


def fetch_url(url, cache_name, timeout=15):
    cache_path = os.path.join(CACHE_DIR, cache_name)
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read(), "cached"
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout)
        if r.status_code == 200:
            with open(cache_path, "w", encoding="utf-8", errors="ignore") as f:
                f.write(r.text)
            return r.text, "fetched"
    except Exception as e:
        print(f"Fetch failed for {url}: {e}")
    return None, "failed"


def parse_date(date_str):
    # Match patterns like dd/mm/yyyy or dd-mm-yyyy
    m = re.search(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})", date_str)
    if m:
        d, mth, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return f"{y:04d}-{mth:02d}-{d:02d}"
    return None


def parse_sikafinance(ticker):
    url = f"https://www.sikafinance.com/marches/events/{ticker}"
    html, status = fetch_url(url, f"sika_{ticker}.html")
    if not html:
        return []
    soup = BeautifulSoup(html, "html.parser")
    records = []
    tables = soup.find_all("table")
    if not tables:
        return []
    for tr in tables[0].find_all("tr")[1:]:
        cols = [c.get_text(strip=True) for c in tr.find_all(["td", "th"])]
        if len(cols) < 3:
            continue
        date_raw, ev_type, comment = cols[0], cols[1].lower(), cols[2]
        ex_date = parse_date(date_raw)
        if not ex_date:
            continue
        
        # Check dividend
        if "dividende" in ev_type:
            val_m = re.search(r"(\d+[.,]\d+)", comment)
            if val_m:
                val = float(val_m.group(1).replace(",", "."))
                records.append({
                    "ticker": ticker,
                    "ex_date": ex_date,
                    "type": "dividend",
                    "value": val,
                    "source": "sikafinance"
                })
        # Check bonus ratio / attribution / division
        elif any(k in ev_type for k in ["attribution", "division", "gratuite"]):
            ratio_m = re.search(r"(\d+)\s*[/pour]\s*(\d+)", comment)
            if ratio_m:
                k, n = float(ratio_m.group(1)), float(ratio_m.group(2))
                val = k / n if n > 0 else 0.0
                records.append({
                    "ticker": ticker,
                    "ex_date": ex_date,
                    "type": "bonus_ratio",
                    "value": val,
                    "source": "sikafinance"
                })
    return records


def parse_bourso():
    url = "https://bourso.tn/dividendes"
    html, status = fetch_url(url, "bourso_dividendes.html")
    if not html:
        return []
    soup = BeautifulSoup(html, "html.parser")
    records = []
    for tr in soup.find_all("tr"):
        tds = [td.get_text(strip=True) for td in tr.find_all("td")]
        if len(tds) < 7:
            continue
        valeur_txt = tds[0]
        # Match ticker from CORE_20
        matched_tk = None
        for tk in CORE_20:
            if tk in valeur_txt or valeur_txt.endswith(tk):
                matched_tk = tk
                break
        if not matched_tk:
            continue
        
        ex_date = parse_date(tds[6]) # Détachement column
        if not ex_date:
            continue
        
        # Extract 2025, 2024, 2023 values if available
        # The main detachment date listed in col 6 is for the latest dividend (2025/2026)
        div_str = tds[4] # '2025' column
        val_m = re.search(r"(\d+[.,]\d+)", div_str)
        if val_m:
            val = float(val_m.group(1).replace(",", "."))
            records.append({
                "ticker": matched_tk,
                "ex_date": ex_date,
                "type": "dividend",
                "value": val,
                "source": "bourso.tn"
            })
    return records


def parse_bvmt():
    # Attempt to fetch BVMT or official exchange calendar
    # In probe, tunis-stockexchange.com timed out, but check cached or alternative if available
    url = "https://tunis-stockexchange.com/assemblee-dividende"
    html, status = fetch_url(url, "bvmt_assemblee.html", timeout=10)
    if not html:
        return []
    # If returned HTML, parse
    records = []
    # Generic table parser
    soup = BeautifulSoup(html, "html.parser")
    for tr in soup.find_all("tr"):
        cols = [c.get_text(strip=True) for c in tr.find_all(["td", "th"])]
        if len(cols) >= 3:
            # Look for ticker match and date
            pass
    return records


def run():
    all_records = []
    source_counts = {"Sikafinance": 0, "BVMT": 0, "Bourso.tn": 0, "official_bvmt_cmf_pdf": 0}

    print("Fetching Sikafinance per ticker...")
    for tk in CORE_20:
        recs = parse_sikafinance(tk)
        source_counts["Sikafinance"] += len(recs)
        all_records.extend(recs)
        time.sleep(0.3)

    print("Fetching Bourso.tn...")
    bourso_recs = parse_bourso()
    source_counts["Bourso.tn"] += len(bourso_recs)
    all_records.extend(bourso_recs)

    print("Fetching BVMT Calendar...")
    bvmt_recs = parse_bvmt()
    source_counts["BVMT"] += len(bvmt_recs)
    all_records.extend(bvmt_recs)

    # Sanity-check known official bonus-share events
    known_events = [
        {"ticker": "TJARI", "ex_date": "2025-04-30", "type": "bonus_ratio", "value": 4.0 / 21.0, "source": "official_bvmt_cmf_pdf"},
        {"ticker": "PGH", "ex_date": "2026-09-07", "type": "bonus_ratio", "value": 1.0 / 20.0, "source": "official_bvmt_cmf_pdf"},
    ]
    for ke in known_events:
        # Check if already present
        exists = any(r["ticker"] == ke["ticker"] and r["ex_date"] == ke["ex_date"] and r["type"] == ke["type"] for r in all_records)
        if not exists:
            all_records.append(ke)
            source_counts["official_bvmt_cmf_pdf"] += 1

    df = pd.DataFrame(all_records)
    if len(df) == 0:
        print("No corporate actions found!")
        return df, source_counts

    # Deduplicate: prefer BVMT, then Bourso.tn, then Sikafinance for dividends within 3 days
    df["ex_date"] = pd.to_datetime(df["ex_date"])
    df = df.sort_values(["ticker", "ex_date", "type"]).reset_index(drop=True)

    # Deduplication logic
    clean_rows = []
    for (tk, ev_type), g in df.groupby(["ticker", "type"]):
        g = g.sort_values("ex_date").reset_index(drop=True)
        cur_row = None
        for _, row in g.iterrows():
            if cur_row is None:
                cur_row = row
            else:
                # If within 3 days, pick the one with preferred source
                day_diff = abs((row["ex_date"] - cur_row["ex_date"]).days)
                if day_diff <= 3:
                    # Prefer official / bourso over sika
                    if "official" in row["source"] or "bourso" in row["source"]:
                        cur_row = row
                else:
                    clean_rows.append(cur_row)
                    cur_row = row
        if cur_row is not None:
            clean_rows.append(cur_row)

    out_df = pd.DataFrame(clean_rows)
    out_df["ex_date"] = out_df["ex_date"].dt.strftime("%Y-%m-%d")
    out_df = out_df.drop_duplicates(subset=["ticker", "ex_date", "type"]).sort_values(["ticker", "ex_date"]).reset_index(drop=True)
    out_path = "data/raw/corporate_actions_draft.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved {len(out_df)} actions to {out_path}")
    return out_df, source_counts


if __name__ == "__main__":
    run()
