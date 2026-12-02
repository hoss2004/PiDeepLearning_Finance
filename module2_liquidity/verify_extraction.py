# verify_extraction.py
import json
from pathlib import Path

EXTRACTED = Path("data/extracted")
json_files = list(EXTRACTED.glob("*.json"))

print(f" Total JSON files extracted: {len(json_files)} / 123")

total_stocks = 0
total_days_with_data = 0

for f in json_files:
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
        stocks = [r for r in d.get("p22", {}).get("rows", []) if r.get("row_type") == "stock"]
        total_stocks += len(stocks)
        if len(stocks) > 0:
            total_days_with_data += 1
    except Exception as e:
        print(f" Error reading {f.name}: {e}")

print(f" Total stock-day records extracted: ~{total_stocks}")
print(f" Days with successful stock data: {total_days_with_data}")