"""
Live Financial News & CMF Disclosure Scraper for Bourse de Tunis (BVMT):
Scrapes authentic, real-time corporate announcements, financial statements,
and market-wide news from IlBoursa (official financial portal for BVMT).
Saves authentic text documents for the Financial RAG Engine.
"""

import os
import re
import json
import requests
from bs4 import BeautifulSoup
from datetime import datetime
from typing import List, Dict

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

def scrape_stock_news(ticker: str = "BIAT", max_items: int = 15) -> List[Dict]:
    """
    Scrapes real corporate news and disclosures for a specific BVMT equity.
    URL: https://www.ilboursa.com/marches/news_valeur?s={TICKER}
    """
    url = f"https://www.ilboursa.com/marches/news_valeur?s={ticker.upper()}"
    print(f"[*] Scraping real corporate disclosures for {ticker} from {url}...")
    
    try:
        resp = requests.get(url, headers=HEADERS, timeout=12)
        resp.raise_for_status()
    except Exception as e:
        print(f"  [-] Failed to fetch {url}: {e}")
        return []

    soup = BeautifulSoup(resp.text, 'html.parser')
    news_items = []

    # Find the news container
    # Format on IlBoursa: Date in one block, title/link in adjacent block
    text_content = ""
    for d in soup.find_all('div'):
        if 'Actualités de' in d.text and ticker.upper() in d.text:
            text_content = d.text
            break

    if text_content:
        # Regex to capture "DD/MM/YY HH:MM \n Headline"
        pattern = re.compile(r'(\d{2}/\d{2}/\d{2}\s+\d{2}:\d{2})\s*\n\s*([^\n]+)')
        matches = pattern.findall(text_content)
        for date_str, headline in matches[:max_items]:
            headline_clean = headline.strip()
            if len(headline_clean) > 10:
                news_items.append({
                    "ticker": ticker.upper(),
                    "date": date_str,
                    "headline": headline_clean,
                    "source": "IlBoursa / CMF Official Disclosure",
                    "url": url
                })

    print(f"  [+] Scraped {len(news_items)} authentic news items for {ticker}.")
    return news_items

def scrape_market_news(max_items: int = 15) -> List[Dict]:
    """
    Scrapes general BVMT and Tunisian macroeconomic news.
    URL: https://www.ilboursa.com/marches/actualites_bourse_tunis
    """
    url = "https://www.ilboursa.com/marches/actualites_bourse_tunis"
    print(f"[*] Scraping market-wide BVMT news from {url}...")
    
    try:
        resp = requests.get(url, headers=HEADERS, timeout=12)
        resp.raise_for_status()
    except Exception as e:
        print(f"  [-] Failed to fetch {url}: {e}")
        return []

    soup = BeautifulSoup(resp.text, 'html.parser')
    market_items = []

    for a in soup.find_all('a', href=True):
        href = a['href']
        if '/marches/' in href and ('_' in href or 'actualite' in href):
            title = a.text.strip().replace('\n', ' ')
            if len(title) > 25 and not title.startswith('Actualités') and not title.startswith('COURS'):
                full_url = f"https://www.ilboursa.com{href}" if href.startswith('/') else href
                market_items.append({
                    "ticker": "BVMT_MARKET",
                    "date": datetime.now().strftime("%d/%m/%y"),
                    "headline": title,
                    "source": "IlBoursa Macro / BVMT Market Wire",
                    "url": full_url
                })
                if len(market_items) >= max_items:
                    break

    print(f"  [+] Scraped {len(market_items)} market-wide BVMT news articles.")
    return market_items

def update_news_corpus(tickers: List[str] = ['BIAT', 'SFBT', 'TJARI', 'SAH', 'UIB'], output_dir: str = "data/scraped_news"):
    """
    Scrapes and saves real authentic news for all core BVMT stocks into local JSON files.
    """
    os.makedirs(output_dir, exist_ok=True)
    all_news = {}

    # 1. Market news
    market_news = scrape_market_news()
    all_news['MARKET'] = market_news
    with open(os.path.join(output_dir, "BVMT_MARKET_news.json"), "w", encoding="utf-8") as f:
        json.dump(market_news, f, ensure_ascii=False, indent=2)

    # 2. Per-ticker news
    for t in tickers:
        stock_news = scrape_stock_news(t)
        all_news[t] = stock_news
        with open(os.path.join(output_dir, f"{t}_news.json"), "w", encoding="utf-8") as f:
            json.dump(stock_news, f, ensure_ascii=False, indent=2)

    print(f"\n[+] Successfully saved real news datasets to {output_dir}/")
    return all_news

if __name__ == '__main__':
    update_news_corpus(['BIAT', 'SFBT'])
