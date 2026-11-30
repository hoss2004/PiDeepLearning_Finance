"""
Script to generate notebooks/03_unimodal_deep_encoders.ipynb and notebooks/04_rc_gmu_ablation_and_holdout.ipynb
as 100% self-contained Kaggle GPU notebooks.
"""

import nbformat as nbf
import os

def create_notebook_03(dry_run=False):
    nb = nbf.v4.new_notebook()
    cells = []
    
    # Markdown Cell: Title
    cells.append(nbf.v4.new_markdown_cell(
        "# Stage 3: Unimodal Deep Encoders (100% Self-Contained Kaggle GPU Notebook)\n\n"
        "This notebook trains and evaluates the 4 unimodal deep feature encoders:\n"
        "1. **Vision Encoder (ImageNet-pretrained ResNet-18)**\n"
        "2. **Vision Encoder (Candlestick-pretrained ResNet-18)** with strict key-loading assertions\n"
        "3. **Sequence Encoder (Dilated 1D-CNN / TCN)** on 60x7 market sequences\n"
        "4. **Tabular Encoder (Gated Residual Network / GRN)** on 19 standardized tabular features\n\n"
        "All models utilize Kendall homoscedastic uncertainty-weighted multi-task loss and OOF HAR-C2C residual forecasting."
    ))

    # Cell 1: Config, Paths & Resume Helpers
    cells.append(nbf.v4.new_code_cell('''# Cell 1: Config, Paths & Resume Helpers
import os
import sys
import json
import time
import math
import hashlib
import random
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
from sklearn.metrics import r2_score, mean_squared_error, roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression

# === TOP-LEVEL CONFIG ===
N_SEEDS = 5
SAMPLE_STRIDE = 1
DRY_RUN = ''' + str(dry_run) + '''
MAX_EPOCHS = 25
PATIENCE = 5
BATCH_SIZE = 64
NUM_WORKERS = 2

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Execution Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# === ROBUST PATH RESOLUTION (Exact Kaggle dataset path first) ===
def resolve_data_paths():
    search_dirs = [
        "/kaggle/datasets/yassinembaouj/bvmt-rc-gmu-data",
        "/kaggle/input/bvmt-rc-gmu-data",
        "/kaggle/input/bvmt-chart-reader-data",
        "data/processed"
    ]
    
    # Recursive search under /kaggle/input if present
    if os.path.exists("/kaggle/input"):
        for root, dirs, files in os.walk("/kaggle/input"):
            if "ml_dataset.parquet" in files:
                if root not in search_dirs:
                    search_dirs.insert(1, root)
                    
    resolved = {}
    required_files = {
        "ml": "ml_dataset.parquet",
        "bvmt": "bvmt_2010_2026.parquet",
        "tun": "tunindex_2010_2026.parquet"
    }
    
    for key, filename in required_files.items():
        found = None
        for d in search_dirs:
            p = os.path.join(d, filename)
            if os.path.exists(p):
                found = p
                break
        if found is None:
            raise FileNotFoundError(f"Required file '{filename}' not found in search paths: {search_dirs}")
        resolved[key] = found

    # Resolve resnet checkpoint
    model_dirs = [
        "/kaggle/datasets/yassinembaouj/bvmt-rc-gmu-data",
        "/kaggle/datasets/yassinembaouj/bvmt-rc-gmu-data/models",
        "/kaggle/input/bvmt-rc-gmu-data",
        "/kaggle/input/bvmt-rc-gmu-data/models",
        "models"
    ]
    if os.path.exists("/kaggle/input"):
        for root, dirs, files in os.walk("/kaggle/input"):
            if "resnet18_candlestick_8class.pth" in files:
                if root not in model_dirs:
                    model_dirs.insert(0, root)
                    
    ckpt_found = None
    for md in model_dirs:
        p = os.path.join(md, "resnet18_candlestick_8class.pth")
        if os.path.exists(p):
            ckpt_found = p
            break
    if ckpt_found is None:
        raise FileNotFoundError(f"ResNet checkpoint 'resnet18_candlestick_8class.pth' not found in: {model_dirs}")
    resolved["resnet_ckpt"] = ckpt_found
    
    # Output directory
    if os.path.exists("/kaggle/working"):
        out_dir = "/kaggle/working/nb03_out"
    else:
        out_dir = "results/nb03_dryrun" if DRY_RUN else "results/nb03_out"
    os.makedirs(out_dir, exist_ok=True)
    resolved["out_dir"] = out_dir
    return resolved

PATHS = resolve_data_paths()
print("Resolved Paths:")
for k, v in PATHS.items():
    print(f"  {k}: {v}")

STAGE3_JSON = os.path.join(PATHS["out_dir"], "stage3_unimodal.json")

def load_stage3_checkpoints():
    if os.path.exists(STAGE3_JSON):
        try:
            with open(STAGE3_JSON, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_stage3_checkpoint(model_name, seed, metrics_dict, config_dict):
    data = load_stage3_checkpoints()
    key = f"{model_name}_seed{seed}"
    cfg_hash = hashlib.md5(json.dumps(config_dict, sort_keys=True).encode()).hexdigest()[:8]
    data[key] = {
        "model_name": model_name,
        "seed": seed,
        "config_hash": cfg_hash,
        "metrics": metrics_dict,
        "timestamp": time.time()
    }
    with open(STAGE3_JSON, "w") as f:
        json.dump(data, f, indent=2)
    print(f"--> Saved checkpoint: {key} (hash: {cfg_hash})")

def is_checkpointed(model_name, seed):
    data = load_stage3_checkpoints()
    return f"{model_name}_seed{seed}" in data

TAB_COLS = [
    "ln_rv_c2c_1d_std", "ln_rv_c2c_5d_std", "ln_rv_c2c_22d_std",
    "ln_rv_yz_5d_std", "ln_rv_yz_22d_std",
    "atr_20_pct_std", "trade_freq_20d_std", "zero_vol_streak_std",
    "ln_amihud_20d_std", "log_dollar_vol_20d_std",
    "dd_20d_std", "dd_60d_std",
    "ret_5d_std", "ret_20d_std", "ret_60d_std", "rel_ret_20d_std",
    "tun_ln_vol_20d_std", "tun_vol_pct_exp_std", "tun_dd_60d_std"
]
'''))

    # Cell 2: Load & Verify Dataset
    cells.append(nbf.v4.new_code_cell('''# Cell 2: Load & Verify Dataset
print("\n=== LOADING AND VERIFYING DATASETS ===")
ml_df = pd.read_parquet(PATHS["ml"])
bvmt_df = pd.read_parquet(PATHS["bvmt"])
tun_df = pd.read_parquet(PATHS["tun"])

print(f"ml_df shape: {ml_df.shape}")
print(f"bvmt_df shape: {bvmt_df.shape}")
print(f"tun_df shape: {tun_df.shape}")

# Ensure Date is datetime64[ns]
ml_df["Date"] = pd.to_datetime(ml_df["Date"])
bvmt_df["Date"] = pd.to_datetime(bvmt_df["Date"])
tun_df["Date"] = pd.to_datetime(tun_df["Date"])

# Assertions on core columns
assert not ml_df["y_vol"].isna().any(), "y_vol has NaNs!"
assert not ml_df["y_dd"].isna().any(), "y_dd has NaNs!"
assert not ml_df["y_hat_HAR"].isna().any(), "y_hat_HAR has NaNs!"
for c in TAB_COLS:
    assert not ml_df[c].isna().any(), f"Tabular feature {c} has NaNs!"

split_counts = ml_df["split"].value_counts().to_dict()
print(f"Split counts: {split_counts}")

if DRY_RUN:
    print("--> DRY RUN MODE ACTIVE: Capping dataset to 128 TRAIN + 64 VAL + 64 LOCKED_TEST rows")
    N_SEEDS = 1
    MAX_EPOCHS = 1
    BATCH_SIZE = 16
    train_idx = ml_df[ml_df["split"] == "TRAIN"].index[:128]
    val_idx = ml_df[ml_df["split"] == "VAL"].index[:64]
    test_idx = ml_df[ml_df["split"] == "LOCKED_TEST"].index[:64]
    ml_df = ml_df.loc[train_idx.union(val_idx).union(test_idx)].copy().reset_index(drop=True)
elif SAMPLE_STRIDE > 1:
    print(f"--> Applying SAMPLE_STRIDE = {SAMPLE_STRIDE} on TRAIN only...")
    train_parts = []
    for tk, g in ml_df[ml_df["split"] == "TRAIN"].groupby("Ticker"):
        train_parts.append(g.iloc[::SAMPLE_STRIDE])
    train_strided = pd.concat(train_parts).sort_values(["Ticker", "Date"])
    val_part = ml_df[ml_df["split"] == "VAL"]
    test_part = ml_df[ml_df["split"] == "LOCKED_TEST"]
    ml_df = pd.concat([train_strided, val_part, test_part]).reset_index(drop=True)

print(f"Final working ml_df shape: {ml_df.shape} | Splits: {ml_df['split'].value_counts().to_dict()}")
'''))

    # Cell 3: Fast Pre-Rendered Chart Tensors & Matched Sequences
    cells.append(nbf.v4.new_code_cell('''# Cell 3: Fast Pre-Rendered 60-Day Chart Tensors (128x128x3, uint8) & Sequences (60x7, float32)
charts_cache_path = os.path.join(PATHS["out_dir"], "charts_128.npy")
seq_cache_path = os.path.join(PATHS["out_dir"], "seq_60x7.npy")
index_cache_path = os.path.join(PATHS["out_dir"], "index_map.parquet")

def build_or_load_tensors(ml_df, bvmt_df, tun_df):
    N = len(ml_df)
    if os.path.exists(charts_cache_path) and os.path.exists(seq_cache_path) and os.path.exists(index_cache_path):
        idx_df = pd.read_parquet(index_cache_path)
        if len(idx_df) == N:
            print(f"--> Reusing existing memmap cache from {PATHS['out_dir']} (N = {N})")
            charts_mm = np.memmap(charts_cache_path, dtype=np.uint8, mode='r', shape=(N, 128, 128, 3))
            seq_mm = np.memmap(seq_cache_path, dtype=np.float32, mode='r', shape=(N, 60, 7))
            return charts_mm, seq_mm, idx_df

    print(f"--> Pre-rendering {N} charts (128x128x3 uint8) & sequences (60x7 float32)...")
    charts_mm = np.memmap(charts_cache_path, dtype=np.uint8, mode='w+', shape=(N, 128, 128, 3))
    seq_mm = np.memmap(seq_cache_path, dtype=np.float32, mode='w+', shape=(N, 60, 7))

    # Pre-index bvmt and tunindex for instant slicing
    tun_map = tun_df.set_index("Date")["Close"].to_dict()
    
    # Group bvmt by ticker
    bvmt_dict = {}
    for tk, g in bvmt_df.groupby("Ticker"):
        g_sorted = g.sort_values("Date").reset_index(drop=True)
        # Array of dates
        d_arr = g_sorted["Date"].values
        o_arr = g_sorted["adj_open"].values.astype(np.float64)
        h_arr = g_sorted["adj_high"].values.astype(np.float64)
        l_arr = g_sorted["adj_low"].values.astype(np.float64)
        c_arr = g_sorted["adj_close"].values.astype(np.float64)
        v_arr = g_sorted["Volume"].values.astype(np.float64)
        tr_arr = g_sorted["is_traded"].values.astype(np.float64)
        
        # TUNINDEX close aligned to ticker dates
        tun_c_arr = np.array([tun_map.get(pd.Timestamp(dt), 1.0) for dt in d_arr], dtype=np.float64)
        
        bvmt_dict[tk] = {
            "dates": d_arr,
            "o": o_arr, "h": h_arr, "l": l_arr, "c": c_arr, "v": v_arr, "tr": tr_arr,
            "tun_c": tun_c_arr
        }

    # First pass: collect train sequences for sequence feature standardization
    train_mask = (ml_df["split"] == "TRAIN").values
    raw_seqs = np.zeros((N, 60, 7), dtype=np.float32)

    t0 = time.time()
    for i in range(N):
        row = ml_df.iloc[i]
        tk = row["Ticker"]
        dt = np.datetime64(row["Date"])
        b = bvmt_dict[tk]
        
        # Find index in ticker calendar
        idx = np.searchsorted(b["dates"], dt)
        if idx < 59:
            # Pad at start if window is too close to beginning
            idx_start = 0
            idx_end = idx + 1
            pad_len = 60 - (idx_end - idx_start)
            w_o = np.pad(b["o"][idx_start:idx_end], (pad_len, 0), mode='edge')
            w_h = np.pad(b["h"][idx_start:idx_end], (pad_len, 0), mode='edge')
            w_l = np.pad(b["l"][idx_start:idx_end], (pad_len, 0), mode='edge')
            w_c = np.pad(b["c"][idx_start:idx_end], (pad_len, 0), mode='edge')
            w_v = np.pad(b["v"][idx_start:idx_end], (pad_len, 0), mode='edge')
            w_tr = np.pad(b["tr"][idx_start:idx_end], (pad_len, 0), mode='edge')
            w_tun = np.pad(b["tun_c"][idx_start:idx_end], (pad_len, 0), mode='edge')
        else:
            idx_start = idx - 59
            idx_end = idx + 1
            w_o = b["o"][idx_start:idx_end]
            w_h = b["h"][idx_start:idx_end]
            w_l = b["l"][idx_start:idx_end]
            w_c = b["c"][idx_start:idx_end]
            w_v = b["v"][idx_start:idx_end]
            w_tr = b["tr"][idx_start:idx_end]
            w_tun = b["tun_c"][idx_start:idx_end]

        # --- 1. RENDER 128x128x3 CHART ---
        img = np.zeros((128, 128, 3), dtype=np.uint8)
        p_min = np.min(w_l)
        p_max = np.max(w_h)
        p_denom = max(p_max - p_min, 1e-6)
        
        # Y-mapping function (margin 5 to 123)
        # High price maps to y=5 (top), low maps to y=123 (bottom)
        y_o = np.clip(np.round(123.0 - ((w_o - p_min) / p_denom) * 118.0).astype(int), 0, 127)
        y_h = np.clip(np.round(123.0 - ((w_h - p_min) / p_denom) * 118.0).astype(int), 0, 127)
        y_l = np.clip(np.round(123.0 - ((w_l - p_min) / p_denom) * 118.0).astype(int), 0, 127)
        y_c = np.clip(np.round(123.0 - ((w_c - p_min) / p_denom) * 118.0).astype(int), 0, 127)

        # Ch0: Candlestick bars + 20-day MA
        for t in range(60):
            x = 4 + t * 2
            # Wick
            top_w = min(y_h[t], y_l[t])
            bot_w = max(y_h[t], y_l[t])
            img[top_w:bot_w + 1, x, 0] = 180
            # Body
            top_b = min(y_o[t], y_c[t])
            bot_b = max(y_o[t], y_c[t])
            val = 255 if w_c[t] >= w_o[t] else 120
            img[top_b:bot_b + 1, max(0, x):min(128, x + 2), 0] = val

        ma20 = np.convolve(w_c, np.ones(20) / 20.0, mode='valid')
        ma_norm = (ma20 - p_min) / p_denom
        y_ma = np.clip(np.round(123.0 - ma_norm * 118.0).astype(int), 0, 127)
        for mi in range(len(ma20)):
            mt = 19 + mi
            mx = 4 + mt * 2
            img[max(0, y_ma[mi] - 1):min(128, y_ma[mi] + 2), max(0, mx):min(128, mx + 2), 0] = 255

        # Ch1: Normalized log-volume bars + 20-day C2C volatility curve
        log_v = np.log1p(w_v)
        v_min, v_max = np.min(log_v), np.max(log_v)
        v_denom = max(v_max - v_min, 1e-6)
        v_h = np.clip(np.round(((log_v - v_min) / v_denom) * 118.0).astype(int), 0, 118)
        for t in range(60):
            x = 4 + t * 2
            top_v = 123 - v_h[t]
            img[top_v:124, max(0, x):min(128, x + 2), 1] = 160

        ret_series = np.diff(np.log(np.maximum(w_c, 1e-6)), prepend=np.log(max(w_c[0], 1e-6)))
        vol20 = np.array([np.std(ret_series[max(0, t - 19):t + 1]) for t in range(60)])
        vol_min, vol_max = np.min(vol20), np.max(vol20)
        vol_denom = max(vol_max - vol_min, 1e-6)
        y_vol = np.clip(np.round(123.0 - ((vol20 - vol_min) / vol_denom) * 118.0).astype(int), 0, 127)
        for t in range(19, 60):
            x = 4 + t * 2
            img[max(0, y_vol[t] - 1):min(128, y_vol[t] + 2), max(0, x):min(128, x + 2), 1] = 255

        # Ch2: 60-day Relative Strength curve (adj_close / TUNINDEX, normalized to 1.0 at start)
        rs = w_c / np.maximum(w_tun, 1e-6)
        rs_norm = rs / max(rs[0], 1e-6)
        rs_min, rs_max = np.min(rs_norm), np.max(rs_norm)
        rs_denom = max(rs_max - rs_min, 1e-6)
        y_rs = np.clip(np.round(123.0 - ((rs_norm - rs_min) / rs_denom) * 118.0).astype(int), 0, 127)
        for t in range(60):
            x = 4 + t * 2
            img[max(0, y_rs[t] - 1):min(128, y_rs[t] + 2), max(0, x):min(128, x + 2), 2] = 255

        charts_mm[i] = img

        # --- 2. BUILD 60x7 NUMERICAL SEQUENCE ---
        # Features:
        # 0: adj log-return
        # 1: Rogers-Satchell range proxy: ln(H/C)*ln(H/O) + ln(L/C)*ln(L/O)
        # 2: overnight gap: ln(O_t / C_{t-1})
        # 3: log-volume ratio: ln(1 + V_t) - mean(ln(1 + V))
        # 4: is_traded
        # 5: TUNINDEX log-return
        # 6: relative log-return: ret_stock - ret_tun
        
        c_safe = np.maximum(w_c, 1e-6)
        o_safe = np.maximum(w_o, 1e-6)
        h_safe = np.maximum(w_h, 1e-6)
        l_safe = np.maximum(w_l, 1e-6)
        tun_safe = np.maximum(w_tun, 1e-6)

        c_prev = np.roll(c_safe, 1)
        c_prev[0] = c_safe[0]
        tun_prev = np.roll(tun_safe, 1)
        tun_prev[0] = tun_safe[0]

        f0_ret = np.log(c_safe / c_prev)
        f1_rs = np.log(h_safe / c_safe) * np.log(h_safe / o_safe) + np.log(l_safe / c_safe) * np.log(l_safe / o_safe)
        f2_gap = np.log(o_safe / c_prev)
        f3_v = np.log1p(w_v) - np.mean(np.log1p(w_v))
        f4_tr = w_tr
        f5_tun = np.log(tun_safe / tun_prev)
        f6_rel = f0_ret - f5_tun

        raw_seqs[i, :, 0] = f0_ret
        raw_seqs[i, :, 1] = f1_rs
        raw_seqs[i, :, 2] = f2_gap
        raw_seqs[i, :, 3] = f3_v
        raw_seqs[i, :, 4] = f4_tr
        raw_seqs[i, :, 5] = f5_tun
        raw_seqs[i, :, 6] = f6_rel

        if (i + 1) % 10000 == 0 or (i + 1) == N:
            print(f"  Rendered {i + 1}/{N} windows in {time.time() - t0:.1f}s")

    # Standardize sequences strictly using TRAIN split mean and std
    print("--> Standardizing 60x7 sequence features using TRAIN mean/std...")
    train_seqs = raw_seqs[train_mask]
    means = np.mean(train_seqs, axis=(0, 1), keepdims=True)
    stds = np.std(train_seqs, axis=(0, 1), keepdims=True) + 1e-6
    
    seq_mm[:] = (raw_seqs - means) / stds
    charts_mm.flush()
    seq_mm.flush()

    idx_df = ml_df[["Ticker", "Date", "split"]].copy()
    idx_df.to_parquet(index_cache_path)
    print("--> Pre-rendering complete and cached successfully.")
    return charts_mm, seq_mm, idx_df

CHARTS_MM, SEQ_MM, INDEX_MAP = build_or_load_tensors(ml_df, bvmt_df, tun_df)
print(f"CHARTS_MM: shape {CHARTS_MM.shape}, dtype {CHARTS_MM.dtype}")
print(f"SEQ_MM: shape {SEQ_MM.shape}, dtype {SEQ_MM.dtype}")
'''))

    # Cell 4: Visual Sanity Check
    cells.append(nbf.v4.new_code_cell('''# Cell 4: Visual Sanity Check
import matplotlib.pyplot as plt

sanity_png_path = os.path.join(PATHS["out_dir"], "chart_sanity_check.png")
fig, axes = plt.subplots(4, 4, figsize=(14, 12))

sample_indices = [0, len(ml_df) // 4, len(ml_df) // 2, len(ml_df) - 1]
for row_idx, idx in enumerate(sample_indices):
    row_info = ml_df.iloc[idx]
    tk = row_info["Ticker"]
    dt = str(pd.to_datetime(row_info["Date"]).date())
    img = CHARTS_MM[idx]

    # Full RGB
    axes[row_idx, 0].imshow(img)
    axes[row_idx, 0].set_title(f"{tk} {dt}\\nFull RGB (128x128)", fontsize=9)
    axes[row_idx, 0].axis("off")

    # Ch0: Candlestick + MA20
    axes[row_idx, 1].imshow(img[:, :, 0], cmap="gray")
    axes[row_idx, 1].set_title(f"Ch0: Candle + MA20", fontsize=9)
    axes[row_idx, 1].axis("off")

    # Ch1: Log-Vol + Vol Band
    axes[row_idx, 2].imshow(img[:, :, 1], cmap="gray")
    axes[row_idx, 2].set_title(f"Ch1: Vol + Band", fontsize=9)
    axes[row_idx, 2].axis("off")

    # Ch2: Relative Strength
    axes[row_idx, 3].imshow(img[:, :, 2], cmap="gray")
    axes[row_idx, 3].set_title(f"Ch2: Relative Strength", fontsize=9)
    axes[row_idx, 3].axis("off")

plt.tight_layout()
plt.savefig(sanity_png_path, dpi=150)
plt.close()
print(f"Visual sanity check saved to: {sanity_png_path}")
'''))

    # Cell 5: Dataset, Encoders & Strict Candlestick Weight Loader
    cells.append(nbf.v4.new_code_cell('''# Cell 5: Dataset, Encoders & Strict Candlestick Weight Loader
class BVMTMultimodalDataset(Dataset):
    def __init__(self, ml_df, charts_mm, seq_mm, tab_cols=TAB_COLS):
        self.indices = np.arange(len(ml_df))
        self.charts = charts_mm
        self.seqs = seq_mm
        self.tab = ml_df[tab_cols].values.astype(np.float32)
        self.y_vol = ml_df["y_vol"].values.astype(np.float32)
        self.y_dd = ml_df["y_dd"].values.astype(np.float32)
        self.y_hat_har = ml_df["y_hat_HAR"].values.astype(np.float32)
        self.dates = ml_df["Date"].astype(str).values

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        # Image: (128, 128, 3) uint8 -> (3, 128, 128) float32 in [0, 1]
        img = torch.from_numpy(self.charts[idx]).permute(2, 0, 1).float() / 255.0
        seq = torch.from_numpy(self.seqs[idx]).float()
        tab = torch.from_numpy(self.tab[idx]).float()
        y_vol = torch.tensor(self.y_vol[idx], dtype=torch.float32)
        y_dd = torch.tensor(self.y_dd[idx], dtype=torch.float32)
        y_har = torch.tensor(self.y_hat_har[idx], dtype=torch.float32)
        return img, seq, tab, y_vol, y_dd, y_har, idx


# === ENCODERS ===

class VisionEncoder(nn.Module):
    def __init__(self, pretrained_type="imagenet", ckpt_path=None):
        super().__init__()
        self.pretrained_type = pretrained_type
        if pretrained_type == "imagenet":
            weights = models.ResNet18_Weights.DEFAULT
            base = models.resnet18(weights=weights)
        elif pretrained_type == "candlestick":
            base = models.resnet18(weights=None)
            if ckpt_path is None or not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"Candlestick checkpoint not found: {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location="cpu")
            if isinstance(ckpt, dict) and "state_dict" in ckpt:
                sd = ckpt["state_dict"]
            elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                sd = ckpt["model_state_dict"]
            else:
                sd = ckpt
            
            # Match non-fc keys
            model_sd = base.state_dict()
            non_fc_keys = [k for k in model_sd.keys() if not k.startswith("fc.")]
            loaded_sd = {}
            for k in non_fc_keys:
                if k in sd and sd[k].shape == model_sd[k].shape:
                    loaded_sd[k] = sd[k]
                elif f"backbone.{k}" in sd and sd[f"backbone.{k}"].shape == model_sd[k].shape:
                    loaded_sd[k] = sd[f"backbone.{k}"]
                    
            matched_ratio = len(loaded_sd) / len(non_fc_keys)
            print(f"  [Candlestick Loader] Matched keys: {len(loaded_sd)}/{len(non_fc_keys)} ({matched_ratio:.1%})")
            assert matched_ratio >= 0.90, f"Candlestick loading failed: matched ratio {matched_ratio:.1%} < 90%"
            base.load_state_dict(loaded_sd, strict=False)
        else:
            raise ValueError(f"Unknown pretrained_type: {pretrained_type}")

        base.fc = nn.Identity()
        self.backbone = base
        self.proj = nn.Sequential(
            nn.Linear(512, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.2)
        )

    def forward(self, x):
        h = self.backbone(x)
        return self.proj(h)


class SequenceTCN(nn.Module):
    def __init__(self, in_ch=7, d_model=64):
        super().__init__()
        # Dilated residual 1D-CNN blocks
        self.in_proj = nn.Conv1d(in_ch, d_model, kernel_size=1)
        self.b1 = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, dilation=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        self.b2 = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        self.b3 = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=4, dilation=4),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: (B, 60, 7) -> (B, 7, 60)
        h = self.in_proj(x.transpose(1, 2))
        h = h + self.b1(h)
        h = h + self.b2(h)
        h = h + self.b3(h)
        out = self.pool(h).squeeze(-1) # (B, d_model)
        return self.out_norm(out)


class TabularGRN(nn.Module):
    def __init__(self, in_dim=len(TAB_COLS), d_model=64):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, d_model)
        self.fc2 = nn.Linear(d_model, d_model)
        self.gate = nn.Linear(d_model, d_model)
        self.skip = nn.Linear(in_dim, d_model) if in_dim != d_model else nn.Identity()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        h = F.gelu(self.fc1(x))
        g = torch.sigmoid(self.gate(h))
        h2 = self.dropout(self.fc2(h))
        return self.norm(self.skip(x) + g * h2)


class UnimodalNet(nn.Module):
    def __init__(self, encoder, modality="vision"):
        super().__init__()
        self.encoder = encoder
        self.modality = modality
        self.vol_delta_head = nn.Linear(64, 1)
        self.dd_logit_head = nn.Linear(64, 1)

    def forward(self, img, seq, tab, y_har):
        if self.modality == "vision":
            e = self.encoder(img)
        elif self.modality == "sequence":
            e = self.encoder(seq)
        elif self.modality == "tabular":
            e = self.encoder(tab)
        else:
            raise ValueError(f"Unknown modality: {self.modality}")
            
        delta_vol = self.vol_delta_head(e).squeeze(-1)
        dd_logit = self.dd_logit_head(e).squeeze(-1)
        pred_vol = y_har + delta_vol
        return pred_vol, dd_logit


class KendallMultiTaskLoss(nn.Module):
    """Homoscedastic uncertainty-weighted multi-task loss."""
    def __init__(self):
        super().__init__()
        self.log_var_vol = nn.Parameter(torch.zeros(1))
        self.log_var_dd = nn.Parameter(torch.zeros(1))
        self.huber = nn.HuberLoss(delta=1.0)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, pred_vol, pred_dd_logit, y_vol, y_dd):
        loss_vol = self.huber(pred_vol, y_vol)
        loss_dd = self.bce(pred_dd_logit, y_dd)
        
        prec_vol = torch.exp(-self.log_var_vol)
        prec_dd = torch.exp(-self.log_var_dd)
        
        total_loss = (0.5 * prec_vol * loss_vol + 0.5 * self.log_var_vol +
                      prec_dd * loss_dd + 0.5 * self.log_var_dd)
        return total_loss.squeeze(), loss_vol.item(), loss_dd.item()
'''))

    # Cell 6: Training, Calibration & Evaluation Engine
    cells.append(nbf.v4.new_code_cell('''# Cell 6: Training, Calibration & Evaluation Engine
def block_bootstrap_ci(y_true, y_pred, dates, metric_fn, n_boot=500, block_size=20, seed=42):
    rng = np.random.RandomState(seed)
    unique_dates = np.unique(dates)
    n_dates = len(unique_dates)
    n_blocks = int(np.ceil(n_dates / block_size))
    
    date_to_idx = {}
    for idx, d in enumerate(dates):
        date_to_idx.setdefault(d, []).append(idx)
        
    scores = []
    for _ in range(n_boot):
        boot_indices = []
        for _ in range(n_blocks):
            start_d_idx = rng.randint(0, max(1, n_dates - block_size + 1))
            block_dates = unique_dates[start_d_idx:start_d_idx + block_size]
            for bd in block_dates:
                boot_indices.extend(date_to_idx.get(bd, []))
        if len(boot_indices) == 0:
            continue
        boot_idx = np.array(boot_indices)
        try:
            s = metric_fn(y_true[boot_idx], y_pred[boot_idx])
            if not np.isnan(s):
                scores.append(s)
        except Exception:
            pass
    if len(scores) < 10:
        return [float('nan'), float('nan')]
    return [float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))]


def train_eval_unimodal(model_name, seed, ml_df, charts_mm, seq_mm, config):
    # Set seeds
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_df = ml_df[ml_df["split"] == "TRAIN"].reset_index(drop=True)
    val_df = ml_df[ml_df["split"] == "VAL"].reset_index(drop=True)

    train_ds = BVMTMultimodalDataset(train_df, charts_mm[ml_df["split"] == "TRAIN"], seq_mm[ml_df["split"] == "TRAIN"])
    val_ds = BVMTMultimodalDataset(val_df, charts_mm[ml_df["split"] == "VAL"], seq_mm[ml_df["split"] == "VAL"])

    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True,
                              num_workers=config["num_workers"], pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False,
                            num_workers=config["num_workers"], pin_memory=(device.type == "cuda"))

    # Instantiate encoder
    if model_name == "Vision_ImageNet_ResNet18":
        enc = VisionEncoder(pretrained_type="imagenet")
        net = UnimodalNet(enc, modality="vision")
        is_vision = True
    elif model_name == "Vision_Candlestick_ResNet18":
        enc = VisionEncoder(pretrained_type="candlestick", ckpt_path=PATHS["resnet_ckpt"])
        net = UnimodalNet(enc, modality="vision")
        is_vision = True
    elif model_name == "Sequence_TCN":
        enc = SequenceTCN(in_ch=7, d_model=64)
        net = UnimodalNet(enc, modality="sequence")
        is_vision = False
    elif model_name == "Tabular_GRN":
        enc = TabularGRN(in_dim=len(TAB_COLS), d_model=64)
        net = UnimodalNet(enc, modality="tabular")
        is_vision = False
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    net = net.to(device)
    criterion = KendallMultiTaskLoss().to(device)

    # Optimizer with differential learning rates
    if is_vision:
        backbone_params = list(net.encoder.backbone.parameters())
        head_params = (list(net.encoder.proj.parameters()) +
                       list(net.vol_delta_head.parameters()) +
                       list(net.dd_logit_head.parameters()) +
                       list(criterion.parameters()))
        optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": 1e-4},
            {"params": head_params, "lr": 1e-3}
        ], weight_decay=1e-2)
    else:
        optimizer = torch.optim.AdamW(list(net.parameters()) + list(criterion.parameters()),
                                      lr=1e-3, weight_decay=1e-2)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["max_epochs"])
    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    patience_ctr = 0
    best_val_preds = None

    print(f"\n---> Training {model_name} (Seed {seed}) | Epochs: {config['max_epochs']} | Device: {device}")
    for epoch in range(1, config["max_epochs"] + 1):
        # Freeze backbone in epochs 1-3 for ResNet
        if is_vision:
            if epoch <= 3:
                for p in net.encoder.backbone.parameters():
                    p.requires_grad = False
            else:
                for p in net.encoder.backbone.parameters():
                    p.requires_grad = True

        net.train()
        criterion.train()
        train_loss = 0.0

        for img, seq, tab, y_vol, y_dd, y_har, _ in train_loader:
            img = img.to(device)
            seq = seq.to(device)
            tab = tab.to(device)
            y_vol = y_vol.to(device)
            y_dd = y_dd.to(device)
            y_har = y_har.to(device)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                pred_vol, pred_dd_logit = net(img, seq, tab, y_har)
                loss, _, _ = criterion(pred_vol, pred_dd_logit, y_vol, y_dd)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * len(y_vol)

        train_loss /= len(train_ds)
        scheduler.step()

        # Validation loop
        net.eval()
        criterion.eval()
        val_loss = 0.0
        val_v_preds, val_dd_logits = [], []
        val_v_true, val_dd_true = [], []

        with torch.no_grad():
            for img, seq, tab, y_vol, y_dd, y_har, _ in val_loader:
                img = img.to(device)
                seq = seq.to(device)
                tab = tab.to(device)
                y_vol = y_vol.to(device)
                y_dd = y_dd.to(device)
                y_har = y_har.to(device)

                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    pred_vol, pred_dd_logit = net(img, seq, tab, y_har)
                    loss, _, _ = criterion(pred_vol, pred_dd_logit, y_vol, y_dd)

                val_loss += loss.item() * len(y_vol)
                val_v_preds.extend(pred_vol.cpu().numpy().tolist())
                val_dd_logits.extend(pred_dd_logit.cpu().numpy().tolist())
                val_v_true.extend(y_vol.cpu().numpy().tolist())
                val_dd_true.extend(y_dd.cpu().numpy().tolist())

        val_loss /= len(val_ds)
        val_r2 = r2_score(val_v_true, val_v_preds)

        if epoch % 5 == 0 or epoch == config["max_epochs"] or DRY_RUN:
            print(f"  Epoch {epoch:2d}/{config['max_epochs']} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Vol R2: {val_r2:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_ctr = 0
            best_val_preds = (np.array(val_v_true), np.array(val_v_preds),
                              np.array(val_dd_true), np.array(val_dd_logits))
        else:
            patience_ctr += 1
            if patience_ctr >= config["patience"] and not DRY_RUN:
                print(f"  Early stopping triggered at epoch {epoch}")
                break

    # Evaluate best predictions on VAL
    v_true, v_pred, dd_true, dd_logits = best_val_preds
    vol_r2 = float(r2_score(v_true, v_pred))
    vol_rmse = float(np.sqrt(mean_squared_error(v_true, v_pred)))
    
    # Platt scaling on VAL logits
    calibrator = LogisticRegression(C=1.0, solver="lbfgs")
    calibrator.fit(dd_logits.reshape(-1, 1), dd_true)
    dd_prob = calibrator.predict_proba(dd_logits.reshape(-1, 1))[:, 1]
    
    dd_auc = float(roc_auc_score(dd_true, dd_prob)) if len(np.unique(dd_true)) > 1 else 0.5
    dd_brier = float(brier_score_loss(dd_true, dd_prob))

    # CIs via block-bootstrap
    val_dates = val_df["Date"].astype(str).values
    vol_r2_ci = block_bootstrap_ci(v_true, v_pred, val_dates, r2_score, n_boot=200 if DRY_RUN else 500)
    dd_auc_ci = block_bootstrap_ci(dd_true, dd_prob, val_dates, roc_auc_score, n_boot=200 if DRY_RUN else 500)

    metrics = {
        "vol_r2": round(vol_r2, 4),
        "vol_rmse": round(vol_rmse, 4),
        "vol_r2_ci": [round(c, 4) for c in vol_r2_ci],
        "dd_auc": round(dd_auc, 4),
        "dd_auc_ci": [round(c, 4) for c in dd_auc_ci],
        "dd_brier": round(dd_brier, 4)
    }
    return metrics
'''))

    # Cell 7: Execute All 4 Models x N_SEEDS & Save Summary
    cells.append(nbf.v4.new_code_cell('''# Cell 7: Execute All 4 Unimodal Models x N_SEEDS & Save Summary
MODELS_TO_RUN = [
    "Vision_ImageNet_ResNet18",
    "Vision_Candlestick_ResNet18",
    "Sequence_TCN",
    "Tabular_GRN"
]

config = {
    "max_epochs": MAX_EPOCHS,
    "patience": PATIENCE,
    "batch_size": BATCH_SIZE,
    "num_workers": NUM_WORKERS,
    "dry_run": DRY_RUN
}

print(f"\n==================================================================")
print(f"RUNNING {len(MODELS_TO_RUN)} UNIMODAL MODELS x {N_SEEDS} SEEDS (DRY_RUN={DRY_RUN})")
print(f"==================================================================")

for model_name in MODELS_TO_RUN:
    for seed in range(42, 42 + N_SEEDS):
        if is_checkpointed(model_name, seed):
            print(f"--> Skipping {model_name} seed {seed} (already checkpointed)")
            continue
        metrics = train_eval_unimodal(model_name, seed, ml_df, CHARTS_MM, SEQ_MM, config)
        save_stage3_checkpoint(model_name, seed, metrics, config)

# Print Summary Table
all_results = load_stage3_checkpoints()
summary_rows = []
for model_name in MODELS_TO_RUN:
    m_runs = [v["metrics"] for k, v in all_results.items() if v["model_name"] == model_name]
    if len(m_runs) == 0:
        continue
    r2_vals = [r["vol_r2"] for r in m_runs]
    rmse_vals = [r["vol_rmse"] for r in m_runs]
    auc_vals = [r["dd_auc"] for r in m_runs]
    brier_vals = [r["dd_brier"] for r in m_runs]
    
    summary_rows.append({
        "Model": model_name,
        "Seeds": len(m_runs),
        "Vol R2 (mean)": f"{np.mean(r2_vals):.4f}",
        "Vol RMSE (mean)": f"{np.mean(rmse_vals):.4f}",
        "DD AUC (mean)": f"{np.mean(auc_vals):.4f}",
        "DD Brier (mean)": f"{np.mean(brier_vals):.4f}",
        "Sample 95% CI (R2)": f"[{m_runs[0]['vol_r2_ci'][0]:.4f}, {m_runs[0]['vol_r2_ci'][1]:.4f}]"
    })

sum_df = pd.DataFrame(summary_rows)
print("\n=== FINAL STAGE 3 UNIMODAL ENCODERS SUMMARY TABLE ===")
print(sum_df.to_string(index=False))
print(f"\nAll checkpoint records saved to: {STAGE3_JSON}")
'''))

    nb.cells = cells
    return nb

if __name__ == "__main__":
    nb = create_notebook_03(dry_run=False)
    out_file = "notebooks/03_unimodal_deep_encoders.ipynb"
    with open(out_file, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Generated {out_file} with {len(nb.cells)} cells.")
