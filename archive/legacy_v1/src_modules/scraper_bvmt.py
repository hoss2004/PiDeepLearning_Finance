"""
Bourse de Tunis (BVMT) Web Scraper:
Fetches daily OHLCV quotes directly from IlBoursa for any listed Tunisian equity.
Standardizes numbers, dates, and column structures for the Chart & Volume Reader.
"""

import os
import re
import time
import urllib.request
import pandas as pd
import numpy as np

# Core BVMT listed tickers
DEFAULT_BVMT_TICKERS = [
    "BIAT", "SFBT", "BT", "TJARI", "SAH", "ECYCL", "DH", "SOTUV",
    "MNP", "TLNET", "UIB", "BNA", "ATB", "AB", "BH", "CC", "CITY",
    "LNDOR", "OTH", "PGH", "SMART", "SOMOC", "STA", "STAR", "STB", "TPR"
]

def clean_french_number(num_str: str) -> float:
    """Converts French-formatted numbers ('166,38', '5&#xA0;180') into standard floats."""
    if not num_str or num_str.strip() == '-' or num_str.strip() == '':
        return np.nan
    # Remove HTML entities like &#xA0; or &nbsp; and non-breaking spaces
    cleaned = re.sub(r'&#x[0-9a-fA-F]+;|&#[0-9]+;|&[a-zA-Z]+;|\s+', '', num_str)
    # Replace comma with period
    cleaned = cleaned.replace(',', '.')
    try:
        return float(cleaned)
    except ValueError:
        return np.nan

def scrape_bvmt_stock(ticker: str, save_dir: str = None) -> pd.DataFrame:
    """
    Scrapes the most recent daily historical quotes for a given BVMT ticker from IlBoursa.
    Returns a standardized DataFrame with DatetimeIndex and columns:
    ['Open', 'High', 'Low', 'Close', 'Volume'].
    """
    ticker_clean = ticker.upper().strip()
    url = f"https://www.ilboursa.com/marches/historiques/{ticker_clean}"
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept-Language': 'fr-FR,fr;q=0.9,en;q=0.8'
    }

    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=12) as response:
            html = response.read().decode('utf-8', errors='ignore')
    except Exception as e:
        print(f"[Scraper Error] Could not connect to {url}: {e}")
        return pd.DataFrame()

    tables = re.findall(r'<table[^>]*>(.*?)</table>', html, re.DOTALL)
    if len(tables) < 2:
        print(f"[Scraper Warning] No historical quote table found for {ticker_clean}.")
        return pd.DataFrame()

    quote_table = tables[1]
    rows = re.findall(r'<tr[^>]*>(.*?)</tr>', quote_table, re.DOTALL)
    if len(rows) < 2:
        return pd.DataFrame()

    records = []
    # Skip header row
    for r in rows[1:]:
        cells = re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>', r, re.DOTALL)
        clean_cells = [re.sub(r'<[^>]+>', '', c).strip() for c in cells]
        
        # Expected row structure: [Date, Clôture, Plus bas, Plus haut, Ouverture, Volume Titres, ...]
        if len(clean_cells) >= 6:
            date_str = clean_cells[0]
            close_val = clean_french_number(clean_cells[1])
            low_val = clean_french_number(clean_cells[2])
            high_val = clean_french_number(clean_cells[3])
            open_val = clean_french_number(clean_cells[4])
            vol_val = clean_french_number(clean_cells[5])

            if pd.notna(close_val):
                records.append({
                    'Date': date_str,
                    'Open': open_val if pd.notna(open_val) else close_val,
                    'High': high_val if pd.notna(high_val) else max(open_val, close_val),
                    'Low': low_val if pd.notna(low_val) else min(open_val, close_val),
                    'Close': close_val,
                    'Volume': int(vol_val) if pd.notna(vol_val) else 0
                })

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    # Parse DD/MM/YYYY dates
    df['Date'] = pd.to_datetime(df['Date'], format='%d/%m/%Y', errors='coerce')
    df = df.dropna(subset=['Date'])
    df = df.sort_values('Date', ascending=True)
    df = df.set_index('Date')

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        csv_path = os.path.join(save_dir, f"{ticker_clean}.csv")
        
        # Merge with existing file if present to retain older history
        if os.path.exists(csv_path):
            try:
                existing_df = pd.read_csv(csv_path)
                if 'Date' in existing_df.columns:
                    existing_df['Date'] = pd.to_datetime(existing_df['Date'], dayfirst=True)
                    existing_df.set_index('Date', inplace=True)
                merged = pd.concat([existing_df, df])
                merged = merged[~merged.index.duplicated(keep='last')].sort_index()
                merged.to_csv(csv_path)
                print(f"[Scraper] Updated {csv_path} (Total rows: {len(merged):,})")
                return merged
            except Exception as e:
                print(f"[Scraper Warning] Merge failed for {csv_path}: {e}")

        df.to_csv(csv_path)
        print(f"[Scraper] Saved {len(df)} rows to {csv_path}")

    return df

def scrape_multiple_stocks(tickers=None, save_dir="data/raw/bvmt", delay_sec=1.0):
    """
    Scrapes a list of BVMT stocks and saves them as individual CSV files.
    """
    if tickers is None:
        tickers = DEFAULT_BVMT_TICKERS

    print(f"[*] Starting BVMT Scraper for {len(tickers)} equities...")
    results = {}
    for t in tickers:
        print(f"  -> Scraping {t}...")
        df = scrape_bvmt_stock(t, save_dir=save_dir)
        if not df.empty:
            results[t] = df
        time.sleep(delay_sec) # Polite rate-limiting

    print(f"[+] Scraping complete! Successfully scraped {len(results)}/{len(tickers)} tickers.")
    return results

if __name__ == "__main__":
    # Smoke test on BIAT
    print("Testing live scraper on BIAT...")
    df_biat = scrape_bvmt_stock("BIAT")
    print(f"Scraped {len(df_biat)} daily candles for BIAT:")
    print(df_biat.tail())
