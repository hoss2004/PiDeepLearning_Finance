# extract_all.py
import subprocess, sys, time
from pathlib import Path

RAW = Path("data/raw/physionomie/fr")
OUT = Path("data/extracted")
OUT.mkdir(parents=True, exist_ok=True)

pdfs = sorted(RAW.glob("*.pdf"))
dates = [p.stem.replace("fr-physionomie-seance-", "") for p in pdfs]
done = {f.stem for f in OUT.glob("*.json")}
todo = [d for d in dates if d not in done]

print(f"📊 Total PDFs: {len(dates)} | ✅ Already Done: {len(done)} | ⏳ Remaining: {len(todo)}")

for i, d in enumerate(todo):
    print(f"\n[{i+1}/{len(todo)}] Extracting {d}...")
    try:
        # check=True ensures we catch if the VLM fails on a specific day
        subprocess.run([sys.executable, "extract_one.py", d], check=True)
    except subprocess.CalledProcessError:
        print(f"❌ Failed on {d}, skipping to next...")
    
    # CRITICAL: Sleep to avoid OpenRouter 429 Rate Limit (Free tier)
    # (If you have paid credits, you can delete this line to go 10x faster)
    time.sleep(3) 

print("\n🎉 ALL EXTRACTIONS COMPLETE!")