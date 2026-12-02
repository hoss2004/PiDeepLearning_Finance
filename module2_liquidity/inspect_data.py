"""Audit both data sources + freeze the panel contract.
Run: python inspect_data.py   -> paste the full output back to me.
"""
import hashlib, json
from pathlib import Path
import pandas as pd
from config import ROOT, PANEL, KAGGLE_DIR

def report(df, name):
    print(f"\n=== {name} ===")
    print("rows:", len(df))
    print("dtypes:", {c: str(t) for c, t in df.dtypes.items()})
    print("nunique:", df.nunique().to_dict())
    print(df.head(3).to_string(index=False))

# --- Layer 1 output: the BVMT panel ---
panel = pd.read_csv(PANEL)
report(panel, "daily_panel.csv")

# freeze: schema + hash, so later retries can't silently change the contract
schema = {"rows": int(len(panel)),
          "columns": {c: str(t) for c, t in panel.dtypes.items()},
          "sha256": hashlib.sha256(PANEL.read_bytes()).hexdigest()}
(ROOT / "panel_schema.json").write_text(json.dumps(schema, indent=2))
print("\nfrozen -> panel_schema.json")

# --- Layer 3 training source: Kaggle history ---
for f in sorted(KAGGLE_DIR.glob("*.csv")):
    report(pd.read_csv(f), f"kaggle/{f.name}")