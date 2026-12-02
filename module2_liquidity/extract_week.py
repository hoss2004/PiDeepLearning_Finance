# extract_week.py
import subprocess, sys

DATES = ["2026-10-21", "2026-10-22", "2026-10-23", "2026-10-26"] # 27 is already done
for d in DATES:
    print(f"\n=== Extracting {d} ===")
    subprocess.run([sys.executable, "extract_one.py", d])