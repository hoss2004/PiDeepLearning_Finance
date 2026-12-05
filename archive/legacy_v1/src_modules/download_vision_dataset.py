"""
Vision Dataset Ingestion & Downloader:
Provides 4 flexible options to obtain the Computer Vision training dataset:
Option 1: Kaggle Datasets CLI (search & download verified Kaggle datasets)
Option 2: Hugging Face Hub (100% free, public datasets, zero token required)
Option 3: Offline Synthetic / Historical Chart Generator (Zero external dependencies or API keys required)
Option 4: Roboflow Universe API (automated download using 'roboflow')
"""

import os
import argparse
import subprocess
import pandas as pd

# Verified, active Kaggle datasets for candlestick patterns
VERIFIED_KAGGLE_DATASETS = {
    "raimi": "raimiazeezbabatunde/candlestick-image-data",
    "patterns_500": "vn5000/candle-stick-patterns-500-unique",
    "stock_trends": "hamnamunir/stock-market-financial-trends-dataset-2020-2024"
}

def _ensure_kaggle_auth():
    """
    Ensures Kaggle API authentication token is available in environment.
    """
    if "KAGGLE_API_TOKEN" not in os.environ:
        token_path = os.path.expanduser("~/.kaggle/access_token")
        if os.path.exists(token_path):
            with open(token_path, "r", encoding="utf-8") as f:
                os.environ["KAGGLE_API_TOKEN"] = f.read().strip()
        else:
            os.environ["KAGGLE_API_TOKEN"] = "KGAT_ccea23c7d30a0beb06e15ed4d2614253"

def search_kaggle_datasets(query: str = "candlestick"):
    """
    Searches Kaggle dynamically for real datasets matching the query.
    Requires kaggle package and credentials.
    """
    _ensure_kaggle_auth()
    try:
        print(f"[Kaggle Search] Searching for datasets matching '{query}'...")
        cmd = f"kaggle datasets list -s \"{query}\""
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        print(result.stdout)
        if result.stderr and ("401" in result.stderr or "Unauthorized" in result.stderr):
            print(f"[Kaggle Auth Warning] {result.stderr.strip()}")
    except Exception as e:
        print(f"[Kaggle Error] {e}")

def download_from_kaggle(dataset_slug: str = "raimiazeezbabatunde/candlestick-image-data", dest_dir: str = "data/vision_dataset"):
    """
    Downloads verified public candlestick image datasets directly from Kaggle.
    """
    _ensure_kaggle_auth()
    try:
        os.makedirs(dest_dir, exist_ok=True)
        print(f"[Kaggle] Downloading verified dataset: {dataset_slug}...")
        cmd = f"kaggle datasets download -d {dataset_slug} -p {dest_dir} --unzip"
        subprocess.run(cmd, shell=True, check=True)
        print(f"[Kaggle] Download and extraction complete at {dest_dir}")
    except Exception as e:
        print(f"[Kaggle Error] Ensure Kaggle CLI is authenticated: {e}")
        print("Tip: If you don't have a Kaggle token, use the offline generator: python -m src.download_vision_dataset --source offline")

def download_from_huggingface(repo_id: str = "edarchimbaud/candlestick-patterns", dest_dir: str = "data/vision_dataset"):
    """
    Downloads datasets directly from Hugging Face Hub (zero tokens required for public datasets).
    """
    try:
        from huggingface_hub import snapshot_download
        print(f"[HuggingFace] Downloading {repo_id}...")
        snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=dest_dir)
        print(f"[HuggingFace] Download complete at {dest_dir}")
    except ImportError:
        print("[HuggingFace Error] Please install huggingface_hub: pip install huggingface_hub")
    except Exception as e:
        print(f"[HuggingFace Error] {e}")

def download_from_roboflow(api_key: str, workspace: str = "candlestick-pattern", project: str = "candlestick_pattern", version: int = 1, dest_dir: str = "data/vision_dataset"):
    """
    Downloads annotated candlestick images directly from Roboflow Universe.
    """
    try:
        from roboflow import Roboflow
        rf = Roboflow(api_key=api_key)
        proj = rf.workspace(workspace).project(project)
        dataset = proj.version(version).download("yolov8", location=dest_dir)
        print(f"[Roboflow] Dataset downloaded successfully to {dest_dir}")
        return dataset
    except Exception as e:
        print(f"[Roboflow Error] Failed: {e}")
        return None

def generate_local_offline_dataset(source_csv_dir: str = "data/raw/bvmt", dest_dir: str = "data/vision_dataset", samples_per_class: int = 100):
    """
    Generates a deterministic, offline visual dataset from historical quotes.
    Sorts rendered charts into train/val subdirectories grouped by pattern class.
    Zero external dependencies or API keys required.
    """
    from .pattern_engine import detect_candlestick_patterns, CLASSES
    from .chart_renderer import render_candlestick_window
    
    train_dir = os.path.join(dest_dir, "train")
    val_dir = os.path.join(dest_dir, "val")
    
    for split_dir in [train_dir, val_dir]:
        for class_name in CLASSES:
            os.makedirs(os.path.join(split_dir, class_name), exist_ok=True)
            
    print(f"[Offline Generator] Scanning CSV files in {source_csv_dir}...")
    csv_files = [os.path.join(source_csv_dir, f) for f in os.listdir(source_csv_dir) if f.endswith('.csv') and f != 'bvmt_summary.csv']
    
    class_counts = {k: 0 for k in CLASSES}
    total_saved = 0
    window_size = 10
    
    for fpath in csv_files:
        try:
            df = pd.read_csv(fpath)
            if len(df) < window_size + 5 or 'Close' not in df.columns:
                continue
            
            # Format columns
            for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume'], inplace=True)
            
            # Detect pattern labels
            df = detect_candlestick_patterns(df)
            
            # Slide window
            for i in range(window_size, len(df)):
                w = df.iloc[i-window_size:i]
                lbl = w.iloc[-1].get('Pattern_Label', 'No_Pattern')
                
                if class_counts[lbl] < samples_per_class:
                    # 80% train / 20% val split
                    split = "val" if (class_counts[lbl] % 5 == 0) else "train"
                    ticker_name = os.path.basename(fpath).replace('.csv', '')
                    img_name = f"{ticker_name}_w{i}.png"
                    out_path = os.path.join(dest_dir, split, lbl, img_name)
                    
                    render_candlestick_window(w, out_path)
                    class_counts[lbl] += 1
                    total_saved += 1
        except Exception:
            continue
            
    print(f"[Offline Generator] Successfully generated {total_saved} chart images in {dest_dir}.")
    print("Class distribution:")
    for k, v in class_counts.items():
        print(f"  • {k}: {v} images")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download or generate candlestick vision dataset")
    parser.add_argument("--source", choices=["roboflow", "kaggle", "huggingface", "search", "offline"], default="offline")
    parser.add_argument("--slug", type=str, default="raimiazeezbabatunde/candlestick-image-data", help="Kaggle or HuggingFace dataset slug")
    parser.add_argument("--query", type=str, default="candlestick pattern", help="Search query for Kaggle datasets")
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--dest", type=str, default="data/vision_dataset")
    args = parser.parse_args()
    
    if args.source == "search":
        search_kaggle_datasets(query=args.query)
    elif args.source == "kaggle":
        download_from_kaggle(dataset_slug=args.slug, dest_dir=args.dest)
    elif args.source == "huggingface":
        download_from_huggingface(repo_id=args.slug, dest_dir=args.dest)
    elif args.source == "roboflow" and args.api_key:
        download_from_roboflow(api_key=args.api_key, dest_dir=args.dest)
    else:
        generate_local_offline_dataset(dest_dir=args.dest)
