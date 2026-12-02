# eda_kaggle.py
import pandas as pd
from pathlib import Path

KAGGLE_DIR = Path("data/kaggle")
# Search for CSVs in the folder and any subfolders
csvs = list(KAGGLE_DIR.rglob("*.csv"))

if not csvs:
    print("❌ No CSVs found! Please make sure you extracted the dataset into 'data/kaggle/'.")
else:
    print(f"🎉 Found {len(csvs)} CSV files in the dataset.")
    print(f"🔍 Inspecting the first file: {csvs[0].name}\n")
    
    # Read the first file to see the structure
    df = pd.read_csv(csvs[0])
    print(f"Shape: {df.shape} (Rows, Columns)")
    print(f"\nColumns: {df.columns.tolist()}")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nMissing values per column:")
    print(df.isnull().sum())