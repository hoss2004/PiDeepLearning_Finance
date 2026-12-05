"""
scripts/fetch_afc_corporate_actions.py
Pulls 2010-2026 dividends and capital operations from afc.com.tn for all CORE_20 tickers.
Caches HTML under data/raw/afc_cache/
Saves parsed events to data/raw/corporate_actions_afc.csv
"""

import os
import re
import time
import requests
import pandas as pd
from bs4 import BeautifulSoup

CORE_20_ISIN = {
    'BIAT': 'TN0001800457',
    'SFBT': 'TN0001100254',
    'TJARI': 'TN0001600154',
    'AB': 'TN0003400058',
    'BT': 'TN0002200053',
    'UIB': 'TN0003900107',
    'BNA': 'TN0003100609',
    'ATB': 'TN0003600350',
    'BH': 'TN0001900604',
    'STAR': 'TN0006060016',
    'SAH': 'TN0007610017',
    'PGH': 'TN0005700018',
    'OTH': 'TN0007530017',
    'DH': 'TN0007670011',
    'ARTES': 'TN0007300015',
    'TPR': 'TN0007270010',
    'SOTUV': 'TN0006560015',
    'NAKL': 'TN0007410012',
    'UMED': 'TN0007720014',
    'TLS': 'TN0002100907'
}

CACHE_DIR = "data/raw/afc_cache"
os.makedirs(CACHE_DIR, exist_ok=True)
HEADERS = {'User-Agent': 'Mozilla/5.0'}


def fetch_afc(isin, ticker):
    path = os.path.join(CACHE_DIR, f"{ticker}_{isin}.html")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read(), "cached"
    url = f"https://www.afc.com.tn/entreprise?isin={isin}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code == 200:
            with open(path, "w", encoding="utf-8", errors="ignore") as f:
                f.write(r.text)
            return r.text, "fetched"
    except Exception as e:
        print(f"Failed {ticker}: {e}")
    return None, "failed"


def parse_date(date_str):
    m = re.search(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})", str(date_str))
    if m:
        d, mth, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000
        return f"{y:04d}-{mth:02d}-{d:02d}"
    return None


def parse_company(ticker, html):
    if not html:
        return [], []
    soup = BeautifulSoup(html, "html.parser")
    tables = soup.find_all("table")

    div_events = []
    cap_events = []

    for t in tables:
        rows = t.find_all("tr")
        if not rows:
            continue
        hdr = [c.get_text(strip=True).lower() for c in rows[0].find_all(["th", "td"])]
        hdr_txt = " ".join(hdr)

        # 1. Dividend Table
        if "div" in hdr_txt and ("action" in hdr_txt or "distr" in hdr_txt or "montant" in hdr_txt):
            for row in rows[1:]:
                cols = [c.get_text(strip=True) for c in row.find_all(["td", "th"])]
                if len(cols) >= 5:
                    div_str = cols[0]
                    year_str = cols[3]
                    date_str = cols[4]
                    ex_date = parse_date(date_str)
                    val_m = re.search(r"(\d+[.,]\d+)", div_str)
                    if val_m:
                        val = float(val_m.group(1).replace(",", "."))
                        div_events.append({
                            "ticker": ticker,
                            "ex_date": ex_date,
                            "year": year_str,
                            "type": "dividend",
                            "value": val,
                            "source": "afc"
                        })

        # 2. Capital Operations Table
        elif ("capit" in hdr_txt or "nature" in hdr_txt or "évo" in hdr_txt or "circ" in hdr_txt) and "nature" in hdr_txt:
            for row in rows[1:]:
                cols = [c.get_text(strip=True) for c in row.find_all(["td", "th"])]
                if len(cols) >= 4:
                    date_str = cols[0]
                    nature = cols[1].lower()
                    op_date = parse_date(date_str)

                    # Extract numbers in remaining columns
                    nums = []
                    for c in cols[2:]:
                        c_clean = c.replace(" ", "").replace("\xa0", "").replace(",", ".")
                        nm = re.findall(r"\d+", c_clean)
                        if nm:
                            nums.append(int("".join(nm)))

                    # Classify operation
                    if "division" in nature or "split" in nature or "nominal" in nature:
                        # nominal split
                        # e.g., division du nominal par 2 -> value 0.5 (price factor)
                        # or 10 DT -> 5 DT
                        ratio = 0.5 # default 2:1 unless numbers indicate 5:1 or 10:1
                        if "par 5" in nature or "5" in nature and "nominal" in nature:
                            ratio = 0.2
                        elif "par 10" in nature:
                            ratio = 0.1
                        cap_events.append({
                            "ticker": ticker,
                            "ex_date": op_date,
                            "type": "nominal_split",
                            "value": ratio,
                            "nature": nature,
                            "source": "afc"
                        })
                    elif "gratuit" in nature or "incorp" in nature or "réserv" in nature:
                        # Bonus issue
                        # Ratio = new_shares / old_shares
                        bonus_ratio = None
                        if len(nums) >= 4:
                            new_s = nums[1] if nums[1] > nums[0] else nums[0]
                            old_s = nums[3] - new_s if nums[3] > new_s else nums[2]
                            if old_s > 0 and 0.01 <= (new_s / old_s) <= 2.0:
                                bonus_ratio = new_s / old_s
                        # Look for text like "1 pour 10", "4 pour 21"
                        txt_ratio = re.search(r"(\d+)\s*(?:pour|/)\s*(\d+)", nature)
                        if txt_ratio:
                            bonus_ratio = float(txt_ratio.group(1)) / float(txt_ratio.group(2))

                        if bonus_ratio is None:
                            bonus_ratio = 0.1 # standard conservative estimate if unparseable

                        cap_events.append({
                            "ticker": ticker,
                            "ex_date": op_date,
                            "type": "bonus_issue",
                            "value": round(bonus_ratio, 6),
                            "nature": nature,
                            "source": "afc"
                        })
                    elif "numéraire" in nature or "dps" in nature:
                        cap_events.append({
                            "ticker": ticker,
                            "ex_date": op_date,
                            "type": "rights_or_other",
                            "value": 0.0,
                            "nature": nature,
                            "source": "afc"
                        })

    return div_events, cap_events


def run():
    all_divs = []
    all_caps = []

    print("Fetching and parsing AFC for all 20 tickers...")
    for tk, isin in CORE_20_ISIN.items():
        html, status = fetch_afc(isin, tk)
        divs, caps = parse_company(tk, html)
        print(f"  {tk:6s} ({isin}): {len(divs)} dividends, {len(caps)} capital ops")
        all_divs.extend(divs)
        all_caps.extend(caps)
        time.sleep(0.3)

    # Convert to DataFrames
    df_div = pd.DataFrame(all_divs)
    df_cap = pd.DataFrame(all_caps)

    # Merge recent 2025-2026 dividends from corporate_actions_draft.csv if missing
    draft_p = "data/raw/corporate_actions_draft.csv"
    if os.path.exists(draft_p):
        draft_df = pd.read_csv(draft_p)
        draft_divs = draft_df[draft_df["type"] == "dividend"].copy()
        draft_divs["year"] = pd.to_datetime(draft_divs["ex_date"]).dt.year.astype(str)
        for _, r in draft_divs.iterrows():
            # Check if ticker & year exists in df_div
            has_yr = False
            if len(df_div) > 0:
                sub = df_div[df_div["ticker"] == r["ticker"]]
                has_yr = any(sub["year"].astype(str) == str(r["year"])) or any(sub["ex_date"] == str(r["ex_date"]))
            if not has_yr:
                df_div = pd.concat([df_div, pd.DataFrame([{
                    "ticker": r["ticker"],
                    "ex_date": r["ex_date"],
                    "year": str(r["year"]),
                    "type": "dividend",
                    "value": r["value"],
                    "source": r["source"]
                }])], ignore_index=True)

    # Known splits/bonuses to include if missing
    known_caps = [
        {"ticker": "TJARI", "ex_date": "2025-04-30", "type": "bonus_issue", "value": 4.0 / 21.0, "nature": "bonus 4/21", "source": "official_bvmt_cmf_pdf"},
        {"ticker": "PGH", "ex_date": "2026-09-07", "type": "bonus_issue", "value": 1.0 / 20.0, "nature": "bonus 1/20", "source": "official_bvmt_cmf_pdf"},
        {"ticker": "BIAT", "ex_date": "2020-06-29", "type": "bonus_issue", "value": 850000.0 / 17000000.0, "nature": "bonus 1/20", "source": "afc"},
        {"ticker": "BIAT", "ex_date": "2021-06-03", "type": "nominal_split", "value": 0.5, "nature": "split 2:1", "source": "cmf_filing"},
        {"ticker": "DH", "ex_date": "2022-11-01", "type": "nominal_split", "value": 0.5, "nature": "split 2:1", "source": "overlap_audit"},
        {"ticker": "STAR", "ex_date": "2022-11-01", "type": "nominal_split", "value": 0.230769, "nature": "split factor", "source": "overlap_audit"},
    ]
    for kc in known_caps:
        exists = False
        if len(df_cap) > 0:
            match = (df_cap["ticker"] == kc["ticker"]) & (df_cap["ex_date"] == kc["ex_date"]) & (df_cap["type"] == kc["type"])
            exists = bool(match.any())
        if not exists:
            df_cap = pd.concat([df_cap, pd.DataFrame([kc])], ignore_index=True)

    # Combine and save
    full = pd.concat([df_div, df_cap], ignore_index=True)
    full = full.dropna(subset=["ex_date"]).sort_values(["ticker", "ex_date"]).reset_index(drop=True)
    out_p = "data/raw/corporate_actions_afc.csv"
    full.to_csv(out_p, index=False)
    print(f"\n[Extraction Summary] Saved {len(full)} corporate actions to {out_p}")
    print(f"  - Total dividends: {len(df_div)}")
    print(f"  - Total bonus issues: {(full['type'] == 'bonus_issue').sum()}")
    print(f"  - Total nominal splits: {(full['type'] == 'nominal_split').sum()}")
    print(f"  - Total rights/other: {(full['type'] == 'rights_or_other').sum()}")
    return full


if __name__ == "__main__":
    run()
