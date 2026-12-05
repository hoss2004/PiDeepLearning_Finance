"""
CLI Tool: Scrape Bourse de Tunis (BVMT) Stock Quotes
Usage:
  python scripts/scrape_bvmt.py --ticker BIAT
  python scripts/scrape_bvmt.py --all
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.scraper_bvmt import scrape_bvmt_stock, scrape_multiple_stocks, DEFAULT_BVMT_TICKERS

def main():
    parser = argparse.ArgumentParser(description="Scrape daily OHLCV quotes for BVMT listed equities from IlBoursa")
    parser.add_argument('--ticker', type=str, default=None, help="Specific BVMT ticker to scrape (e.g., BIAT, SFBT, TJARI)")
    parser.add_argument('--all', action='store_true', help="Scrape all core BVMT equities")
    parser.add_argument('--save-dir', type=str, default='data/raw/bvmt', help="Directory to save/update CSV files")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    if args.ticker:
        print(f"[*] Scraping single ticker: {args.ticker.upper()}...")
        df = scrape_bvmt_stock(args.ticker, save_dir=args.save_dir)
        if not df.empty:
            print(f"[+] Successfully scraped {len(df)} rows for {args.ticker.upper()}:")
            print(df.tail(5))
        else:
            print(f"[-] Failed to scrape data for {args.ticker.upper()}.")

    elif args.all:
        scrape_multiple_stocks(tickers=DEFAULT_BVMT_TICKERS, save_dir=args.save_dir, delay_sec=1.0)
    else:
        # Default behavior: scrape top 5 liquid Tunisian stocks
        sample_tickers = ["BIAT", "SFBT", "TJARI", "SAH", "UIB"]
        print(f"[*] No flag provided. Scraping top 5 liquid BVMT stocks: {sample_tickers}...")
        scrape_multiple_stocks(tickers=sample_tickers, save_dir=args.save_dir, delay_sec=1.0)

if __name__ == '__main__':
    main()
