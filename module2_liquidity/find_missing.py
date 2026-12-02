# find_missing.py
from pathlib import Path

RAW = Path("data/raw/physionomie/fr")
EXTRACTED = Path("data/extracted")

raw_dates = sorted([p.stem.replace("fr-physionomie-seance-", "") for p in RAW.glob("*.pdf")])
done_dates = sorted([f.stem for f in EXTRACTED.glob("*.json")])

missing = set(raw_dates) - set(done_dates)
print(f"❌ Missing JSON files ({len(missing)}):")
for d in sorted(missing):
    print(f"  - {d}")