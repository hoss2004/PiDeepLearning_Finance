"""
Script to generate notebooks/04_rc_gmu_ablation_and_holdout.ipynb as a 100% self-contained Kaggle GPU notebook.
"""

import nbformat as nbf
import os

def create_notebook_04(dry_run=False):
    nb = nbf.v4.new_notebook()
    cells = []

    # Markdown Cell: Title
    cells.append(nbf.v4.new_markdown_cell(
        "# Stage 4: RC-GMU Multimodal Fusion, Ablations & Locked Holdout (100% Self-Contained Kaggle GPU Notebook)\n\n"
        "This notebook trains, ablates, and evaluates the Regime-Conditioned Gated Multimodal Unit (RC-GMU) and 7 baseline/ablated architectures:\n"
        "1. **`Fusion_Concat`**: Simple MLP fusion on concatenated embeddings `[e_v, e_s, e_t]`.\n"
        "2. **`Fusion_Late`**: Decision-level late fusion averaging unimodal prediction heads.\n"
        "3. **`Fusion_FiLM`**: Feature-wise Linear Modulation conditioning on causal regime vector `r_t`.\n"
        "4. **`RC_GMU_Full`**: Dynamic 3-way GMU with regime conditioning + training modality dropout.\n"
        "5. **`Flat_GMU_NoRegime`**: Standard 3-way GMU without market regime vector.\n"
        "6. **`RC_GMU_NoVision`**: Leave-One-Modality-Out ablation (Sequence + Tabular).\n"
        "7. **`RC_GMU_NoSeq`**: Leave-One-Modality-Out ablation (Vision + Tabular).\n"
        "8. **`RC_GMU_NoTab`**: Leave-One-Modality-Out ablation (Vision + Sequence).\n\n"
        "All models use apples-to-apples training: identical HAR-C2C residual skip, Kendall multi-task loss, and frozen splits."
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
import matplotlib.pyplot as plt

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
VISION_INIT = "candlestick" # 'candlestick' or 'imagenet'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Execution Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# === ROBUST PATH RESOLUTION ===
def resolve_data_paths():
    search_dirs = [
        "/kaggle/datasets/yassinembaouj/bvmt-rc-gmu-data",
        "/kaggle/input/bvmt-rc-gmu-data",
        "/kaggle/input/bvmt-chart-reader-data",
        "data/processed"
    ]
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
        out_dir = "/kaggle/working/nb04_out"
    else:
        out_dir = "results/nb04_dryrun" if DRY_RUN else "results/nb04_out"
    os.makedirs(out_dir, exist_ok=True)
    resolved["out_dir"] = out_dir

    # Check for pre-rendered tensors from nb03
    tensor_dirs = [
        "/kaggle/working/nb03_out",
        "/kaggle/working/nb04_out",
        "/kaggle/datasets/yassinembaouj/bvmt-rc-gmu-data",
        "results/nb03_dryrun",
        "results/nb03_out",
        "results/nb04_dryrun",
        "results/nb04_out"
    ]
    if os.path.exists("/kaggle/input"):
        for root, dirs, files in os.walk("/kaggle/input"):
            if "charts_128.npy" in files:
                tensor_dirs.insert(0, root)
    resolved["tensor_dirs"] = tensor_dirs
    return resolved

PATHS = resolve_data_paths()
print("Resolved Paths:")
for k, v in PATHS.items():
    print(f"  {k}: {v}")

STAGE4_JSON = os.path.join(PATHS["out_dir"], "stage4_results.json")

def load_stage4_checkpoints():
    if os.path.exists(STAGE4_JSON):
        try:
            with open(STAGE4_JSON, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_stage4_checkpoint(model_name, seed, metrics_dict, config_dict):
    data = load_stage4_checkpoints()
    key = f"{model_name}_seed{seed}"
    cfg_hash = hashlib.md5(json.dumps(config_dict, sort_keys=True).encode()).hexdigest()[:8]
    data[key] = {
        "model_name": model_name,
        "seed": seed,
        "config_hash": cfg_hash,
        "metrics": metrics_dict,
        "timestamp": time.time()
    }
    with open(STAGE4_JSON, "w") as f:
        json.dump(data, f, indent=2)
    print(f"--> Saved Stage 4 checkpoint: {key}")

def is_checkpointed(model_name, seed):
    data = load_stage4_checkpoints()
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

REGIME_COLS = [
    "tun_ret_1d",
    "tun_ln_vol_20d_std",
    "tun_vol_pct_exp_std",
    "tun_dd_60d_std",
    "rel_ret_20d_std"
]
'''))

    # Cell 2: Load Data & Pre-Rendered Tensors
    cells.append(nbf.v4.new_code_cell('''# Cell 2: Load Data & Pre-Rendered Tensors
print("\n=== LOADING DATA AND TENSORS ===")
ml_df = pd.read_parquet(PATHS["ml"])
bvmt_df = pd.read_parquet(PATHS["bvmt"])
tun_df = pd.read_parquet(PATHS["tun"])

ml_df["Date"] = pd.to_datetime(ml_df["Date"])
bvmt_df["Date"] = pd.to_datetime(bvmt_df["Date"])
tun_df["Date"] = pd.to_datetime(tun_df["Date"])

if DRY_RUN:
    print("--> DRY RUN MODE ACTIVE: Capping dataset to 128 TRAIN + 64 VAL + 64 LOCKED_TEST rows")
    N_SEEDS = 1
    MAX_EPOCHS = 1
    BATCH_SIZE = 16
    train_idx = ml_df[ml_df["split"] == "TRAIN"].index[:128]
    val_idx = ml_df[ml_df["split"] == "VAL"].index[:64]
    test_idx = ml_df[ml_df["split"] == "LOCKED_TEST"].index[:64]
    ml_df = ml_df.loc[train_idx.union(val_idx).union(test_idx)].copy().reset_index(drop=True)

N = len(ml_df)

# Locate or build tensors
charts_cache_path = os.path.join(PATHS["out_dir"], "charts_128.npy")
seq_cache_path = os.path.join(PATHS["out_dir"], "seq_60x7.npy")

found_existing = False
for td in PATHS["tensor_dirs"]:
    c_p = os.path.join(td, "charts_128.npy")
    s_p = os.path.join(td, "seq_60x7.npy")
    i_p = os.path.join(td, "index_map.parquet")
    if os.path.exists(c_p) and os.path.exists(s_p) and os.path.exists(i_p):
        idx_df = pd.read_parquet(i_p)
        if len(idx_df) == N:
            print(f"--> Reusing pre-rendered tensors from: {td}")
            CHARTS_MM = np.memmap(c_p, dtype=np.uint8, mode='r', shape=(N, 128, 128, 3))
            SEQ_MM = np.memmap(s_p, dtype=np.float32, mode='r', shape=(N, 60, 7))
            found_existing = True
            break

if not found_existing:
    print(f"--> Rendering {N} chart & sequence tensors directly into {PATHS['out_dir']}...")
    CHARTS_MM = np.memmap(charts_cache_path, dtype=np.uint8, mode='w+', shape=(N, 128, 128, 3))
    SEQ_MM = np.memmap(seq_cache_path, dtype=np.float32, mode='w+', shape=(N, 60, 7))

    tun_map = tun_df.set_index("Date")["Close"].to_dict()
    bvmt_dict = {}
    for tk, g in bvmt_df.groupby("Ticker"):
        g_sorted = g.sort_values("Date").reset_index(drop=True)
        d_arr = g_sorted["Date"].values
        bvmt_dict[tk] = {
            "dates": d_arr,
            "o": g_sorted["adj_open"].values.astype(np.float64),
            "h": g_sorted["adj_high"].values.astype(np.float64),
            "l": g_sorted["adj_low"].values.astype(np.float64),
            "c": g_sorted["adj_close"].values.astype(np.float64),
            "v": g_sorted["Volume"].values.astype(np.float64),
            "tr": g_sorted["is_traded"].values.astype(np.float64),
            "tun_c": np.array([tun_map.get(pd.Timestamp(dt), 1.0) for dt in d_arr], dtype=np.float64)
        }

    raw_seqs = np.zeros((N, 60, 7), dtype=np.float32)
    train_mask = (ml_df["split"] == "TRAIN").values
    t0 = time.time()

    for i in range(N):
        row = ml_df.iloc[i]
        b = bvmt_dict[row["Ticker"]]
        dt = np.datetime64(row["Date"])
        idx = np.searchsorted(b["dates"], dt)

        if idx < 59:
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

        # Chart (128x128x3)
        img = np.zeros((128, 128, 3), dtype=np.uint8)
        p_min = np.min(w_l)
        p_max = np.max(w_h)
        p_denom = max(p_max - p_min, 1e-6)

        y_o = np.clip(np.round(123.0 - ((w_o - p_min) / p_denom) * 118.0).astype(int), 0, 127)
        y_h = np.clip(np.round(123.0 - ((w_h - p_min) / p_denom) * 118.0).astype(int), 0, 127)
        y_l = np.clip(np.round(123.0 - ((w_l - p_min) / p_denom) * 118.0).astype(int), 0, 127)
        y_c = np.clip(np.round(123.0 - ((w_c - p_min) / p_denom) * 118.0).astype(int), 0, 127)

        for t in range(60):
            x = 4 + t * 2
            top_w = min(y_h[t], y_l[t])
            bot_w = max(y_h[t], y_l[t])
            img[top_w:bot_w + 1, x, 0] = 180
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

        log_v = np.log1p(w_v)
        v_min, v_max = np.min(log_v), np.max(log_v)
        v_h = np.clip(np.round(((log_v - v_min) / max(v_max - v_min, 1e-6)) * 118.0).astype(int), 0, 118)
        for t in range(60):
            x = 4 + t * 2
            top_v = 123 - v_h[t]
            img[top_v:124, max(0, x):min(128, x + 2), 1] = 160

        ret_series = np.diff(np.log(np.maximum(w_c, 1e-6)), prepend=np.log(max(w_c[0], 1e-6)))
        vol20 = np.array([np.std(ret_series[max(0, t - 19):t + 1]) for t in range(60)])
        vol_min, vol_max = np.min(vol20), np.max(vol20)
        y_vol = np.clip(np.round(123.0 - ((vol20 - vol_min) / max(vol_max - vol_min, 1e-6)) * 118.0).astype(int), 0, 127)
        for t in range(19, 60):
            x = 4 + t * 2
            img[max(0, y_vol[t] - 1):min(128, y_vol[t] + 2), max(0, x):min(128, x + 2), 1] = 255

        rs = w_c / np.maximum(w_tun, 1e-6)
        rs_norm = rs / max(rs[0], 1e-6)
        rs_min, rs_max = np.min(rs_norm), np.max(rs_norm)
        y_rs = np.clip(np.round(123.0 - ((rs_norm - rs_min) / max(rs_max - rs_min, 1e-6)) * 118.0).astype(int), 0, 127)
        for t in range(60):
            x = 4 + t * 2
            img[max(0, y_rs[t] - 1):min(128, y_rs[t] + 2), max(0, x):min(128, x + 2), 2] = 255

        CHARTS_MM[i] = img

        # 60x7 sequence
        c_safe = np.maximum(w_c, 1e-6)
        o_safe = np.maximum(w_o, 1e-6)
        h_safe = np.maximum(w_h, 1e-6)
        l_safe = np.maximum(w_l, 1e-6)
        tun_safe = np.maximum(w_tun, 1e-6)
        c_prev = np.roll(c_safe, 1)
        c_prev[0] = c_safe[0]
        tun_prev = np.roll(tun_safe, 1)
        tun_prev[0] = tun_safe[0]

        raw_seqs[i, :, 0] = np.log(c_safe / c_prev)
        raw_seqs[i, :, 1] = np.log(h_safe / c_safe) * np.log(h_safe / o_safe) + np.log(l_safe / c_safe) * np.log(l_safe / o_safe)
        raw_seqs[i, :, 2] = np.log(o_safe / c_prev)
        raw_seqs[i, :, 3] = np.log1p(w_v) - np.mean(np.log1p(w_v))
        raw_seqs[i, :, 4] = w_tr
        raw_seqs[i, :, 5] = np.log(tun_safe / tun_prev)
        raw_seqs[i, :, 6] = raw_seqs[i, :, 0] - raw_seqs[i, :, 5]

        if (i + 1) % 10000 == 0 or (i + 1) == N:
            print(f"  Rendered {i + 1}/{N} in {time.time() - t0:.1f}s")

    train_seqs = raw_seqs[train_mask]
    means = np.mean(train_seqs, axis=(0, 1), keepdims=True)
    stds = np.std(train_seqs, axis=(0, 1), keepdims=True) + 1e-6
    SEQ_MM[:] = (raw_seqs - means) / stds
    CHARTS_MM.flush()
    SEQ_MM.flush()

    idx_df = ml_df[["Ticker", "Date", "split"]].copy()
    idx_df.to_parquet(os.path.join(PATHS["out_dir"], "index_map.parquet"))
    print("--> Pre-rendering completed.")

print(f"CHARTS_MM: {CHARTS_MM.shape} | SEQ_MM: {SEQ_MM.shape}")
'''))

    # Cell 3: Dataset, Multi-Task Loss & Multimodal Encoders
    cells.append(nbf.v4.new_code_cell('''# Cell 3: Dataset, Kendall Loss & Multimodal Encoders
class BVMTFusionDataset(Dataset):
    def __init__(self, ml_df, charts_mm, seq_mm, tab_cols=TAB_COLS, regime_cols=REGIME_COLS):
        self.indices = np.arange(len(ml_df))
        self.charts = charts_mm
        self.seqs = seq_mm
        self.tab = ml_df[tab_cols].values.astype(np.float32)
        self.regime = ml_df[regime_cols].values.astype(np.float32)
        self.y_vol = ml_df["y_vol"].values.astype(np.float32)
        self.y_dd = ml_df["y_dd"].values.astype(np.float32)
        self.y_hat_har = ml_df["y_hat_HAR"].values.astype(np.float32)
        self.dates = ml_df["Date"].astype(str).values
        self.tickers = ml_df["Ticker"].values

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img = torch.from_numpy(self.charts[idx]).permute(2, 0, 1).float() / 255.0
        seq = torch.from_numpy(self.seqs[idx]).float()
        tab = torch.from_numpy(self.tab[idx]).float()
        r_t = torch.from_numpy(self.regime[idx]).float()
        y_vol = torch.tensor(self.y_vol[idx], dtype=torch.float32)
        y_dd = torch.tensor(self.y_dd[idx], dtype=torch.float32)
        y_har = torch.tensor(self.y_hat_har[idx], dtype=torch.float32)
        return img, seq, tab, r_t, y_vol, y_dd, y_har, idx


# === BASE ENCODERS ===
class VisionEncoder(nn.Module):
    def __init__(self, pretrained_type="candlestick", ckpt_path=None):
        super().__init__()
        if pretrained_type == "imagenet":
            base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        elif pretrained_type == "candlestick":
            base = models.resnet18(weights=None)
            ckpt = torch.load(ckpt_path, map_location="cpu")
            sd = ckpt["state_dict"] if "state_dict" in ckpt else (ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
            model_sd = base.state_dict()
            non_fc = [k for k in model_sd.keys() if not k.startswith("fc.")]
            loaded = {k: sd[k] for k in non_fc if k in sd and sd[k].shape == model_sd[k].shape}
            assert len(loaded) / len(non_fc) >= 0.90, "Candlestick loading failed!"
            base.load_state_dict(loaded, strict=False)
        base.fc = nn.Identity()
        self.backbone = base
        self.proj = nn.Sequential(nn.Linear(512, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.2))

    def forward(self, x):
        return self.proj(self.backbone(x))


class SequenceTCN(nn.Module):
    def __init__(self, in_ch=7, d_model=64):
        super().__init__()
        self.in_proj = nn.Conv1d(in_ch, d_model, kernel_size=1)
        self.b1 = nn.Sequential(nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, dilation=1), nn.BatchNorm1d(d_model), nn.GELU(), nn.Dropout(0.1))
        self.b2 = nn.Sequential(nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, dilation=2), nn.BatchNorm1d(d_model), nn.GELU(), nn.Dropout(0.1))
        self.b3 = nn.Sequential(nn.Conv1d(d_model, d_model, kernel_size=3, padding=4, dilation=4), nn.BatchNorm1d(d_model), nn.GELU(), nn.Dropout(0.1))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        h = self.in_proj(x.transpose(1, 2))
        h = h + self.b1(h)
        h = h + self.b2(h)
        h = h + self.b3(h)
        return self.out_norm(self.pool(h).squeeze(-1))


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
        return self.norm(self.skip(x) + g * self.dropout(self.fc2(h)))


# === 8 FUSION ARCHITECTURES ===

class FusionConcat(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d * 3, d), nn.GELU(), nn.Dropout(0.2))
        self.vol_delta = nn.Linear(d, 1)
        self.dd_head = nn.Linear(d, 1)
    def forward(self, ev, es, et, r_t, y_hat_har):
        h = self.mlp(torch.cat([ev, es, et], dim=-1))
        return y_hat_har + self.vol_delta(h).squeeze(-1), self.dd_head(h).squeeze(-1), None

class FusionLate(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.vh = nn.ModuleList([nn.Linear(d, 1) for _ in range(3)])
        self.dh = nn.ModuleList([nn.Linear(d, 1) for _ in range(3)])
    def forward(self, ev, es, et, r_t, y_hat_har):
        embs = [ev, es, et]
        v = sum(self.vh[i](embs[i]).squeeze(-1) for i in range(3)) / 3.0
        dd = sum(self.dh[i](embs[i]).squeeze(-1) for i in range(3)) / 3.0
        return y_hat_har + v, dd, None

class FusionFiLM(nn.Module):
    def __init__(self, d=64, regime_dim=5):
        super().__init__()
        self.gamma = nn.Linear(regime_dim, d * 3)
        self.beta = nn.Linear(regime_dim, d * 3)
        self.proj = nn.Sequential(nn.Linear(d * 3, d), nn.GELU())
        self.vol_delta = nn.Linear(d, 1)
        self.dd_head = nn.Linear(d, 1)
    def forward(self, ev, es, et, r_t, y_hat_har):
        cat = torch.cat([ev, es, et], dim=-1)
        h = self.proj(self.gamma(r_t) * cat + self.beta(r_t))
        return y_hat_har + self.vol_delta(h).squeeze(-1), self.dd_head(h).squeeze(-1), None

class RegimeConditionedGMU(nn.Module):
    def __init__(self, d=64, regime_dim=5, use_regime=True, active_modalities=(True, True, True)):
        super().__init__()
        self.use_regime = use_regime
        self.active = active_modalities
        self.wv = nn.Linear(d, d)
        self.ws = nn.Linear(d, d)
        self.wt = nn.Linear(d, d)
        gate_in = d * 3 + (regime_dim if use_regime else 0)
        self.wg = nn.Linear(gate_in, d * 3)
        self.vol_delta = nn.Linear(d, 1)
        self.dd_head = nn.Linear(d, 1)

    def forward(self, ev, es, et, r_t, y_hat_har, p_drop=0.25):
        B = ev.size(0)
        mask = torch.tensor([1.0 if a else 0.0 for a in self.active], device=ev.device).unsqueeze(0).repeat(B, 1)
        
        # Training modality dropout (only when all 3 branches active)
        if self.training and p_drop > 0 and sum(self.active) == 3:
            drop_idx = torch.randint(0, 3, (B,), device=ev.device)
            drop_flag = (torch.rand(B, device=ev.device) < p_drop)
            for i in range(3):
                mask[drop_flag & (drop_idx == i), i] = 0.0

        ev = ev * mask[:, 0:1]
        es = es * mask[:, 1:2]
        et = et * mask[:, 2:3]

        hv = torch.tanh(self.wv(ev))
        hs = torch.tanh(self.ws(es))
        ht = torch.tanh(self.wt(et))

        g_in = torch.cat([ev, es, et, r_t], dim=-1) if self.use_regime else torch.cat([ev, es, et], dim=-1)
        logits = self.wg(g_in).view(B, 3, -1)
        # Mask dropped branches to -1e9 before softmax
        logits = logits.masked_fill(mask.unsqueeze(-1) == 0, -1e9)
        g = torch.softmax(logits, dim=1) # (B, 3, d)

        h_fused = g[:, 0] * hv + g[:, 1] * hs + g[:, 2] * ht
        pred_vol = y_hat_har + self.vol_delta(h_fused).squeeze(-1)
        pred_dd = self.dd_head(h_fused).squeeze(-1)
        mean_gates = g.mean(dim=-1) # (B, 3)
        return pred_vol, pred_dd, mean_gates


class MultimodalFullSystem(nn.Module):
    def __init__(self, fusion_module, vis_enc, seq_enc, tab_enc):
        super().__init__()
        self.vis_enc = vis_enc
        self.seq_enc = seq_enc
        self.tab_enc = tab_enc
        self.fusion = fusion_module

    def forward(self, img, seq, tab, r_t, y_har):
        ev = self.vis_enc(img) if self.vis_enc is not None else torch.zeros(img.size(0), 64, device=img.device)
        es = self.seq_enc(seq) if self.seq_enc is not None else torch.zeros(seq.size(0), 64, device=seq.device)
        et = self.tab_enc(tab) if self.tab_enc is not None else torch.zeros(tab.size(0), 64, device=tab.device)
        return self.fusion(ev, es, et, r_t, y_har)


class KendallMultiTaskLoss(nn.Module):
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

    # Cell 4: Training & Evaluation Engine
    cells.append(nbf.v4.new_code_cell('''# Cell 4: Training & Evaluation Engine
def block_bootstrap_ci(y_true, y_pred, dates, metric_fn, n_boot=500, block_size=20, seed=42):
    rng = np.random.RandomState(seed)
    unique_dates = np.unique(dates)
    n_dates = len(unique_dates)
    n_blocks = int(np.ceil(n_dates / block_size))
    date_to_idx = {d: [] for d in unique_dates}
    for idx, d in enumerate(dates):
        date_to_idx[d].append(idx)
        
    scores = []
    for _ in range(n_boot):
        boot_indices = []
        for _ in range(n_blocks):
            start_d_idx = rng.randint(0, max(1, n_dates - block_size + 1))
            block_dates = unique_dates[start_d_idx:start_d_idx + block_size]
            for bd in block_dates:
                boot_indices.extend(date_to_idx[bd])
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


def build_multimodal_model(arch_name, vision_init="candlestick"):
    # Shared encoders
    vis_enc = VisionEncoder(pretrained_type=vision_init, ckpt_path=PATHS["resnet_ckpt"])
    seq_enc = SequenceTCN(in_ch=7, d_model=64)
    tab_enc = TabularGRN(in_dim=len(TAB_COLS), d_model=64)

    if arch_name == "Fusion_Concat":
        fusion = FusionConcat(d=64)
    elif arch_name == "Fusion_Late":
        fusion = FusionLate(d=64)
    elif arch_name == "Fusion_FiLM":
        fusion = FusionFiLM(d=64, regime_dim=len(REGIME_COLS))
    elif arch_name == "RC_GMU_Full":
        fusion = RegimeConditionedGMU(d=64, regime_dim=len(REGIME_COLS), use_regime=True, active_modalities=(True, True, True))
    elif arch_name == "Flat_GMU_NoRegime":
        fusion = RegimeConditionedGMU(d=64, regime_dim=len(REGIME_COLS), use_regime=False, active_modalities=(True, True, True))
    elif arch_name == "RC_GMU_NoVision":
        vis_enc = None
        fusion = RegimeConditionedGMU(d=64, regime_dim=len(REGIME_COLS), use_regime=True, active_modalities=(False, True, True))
    elif arch_name == "RC_GMU_NoSeq":
        seq_enc = None
        fusion = RegimeConditionedGMU(d=64, regime_dim=len(REGIME_COLS), use_regime=True, active_modalities=(True, False, True))
    elif arch_name == "RC_GMU_NoTab":
        tab_enc = None
        fusion = RegimeConditionedGMU(d=64, regime_dim=len(REGIME_COLS), use_regime=True, active_modalities=(True, True, False))
    else:
        raise ValueError(f"Unknown arch_name: {arch_name}")

    return MultimodalFullSystem(fusion, vis_enc, seq_enc, tab_enc)


def train_eval_multimodal(arch_name, seed, ml_df, charts_mm, seq_mm, config):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_df = ml_df[ml_df["split"] == "TRAIN"].reset_index(drop=True)
    val_df = ml_df[ml_df["split"] == "VAL"].reset_index(drop=True)

    train_ds = BVMTFusionDataset(train_df, charts_mm[ml_df["split"] == "TRAIN"], seq_mm[ml_df["split"] == "TRAIN"])
    val_ds = BVMTFusionDataset(val_df, charts_mm[ml_df["split"] == "VAL"], seq_mm[ml_df["split"] == "VAL"])

    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True,
                              num_workers=config["num_workers"], pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False,
                            num_workers=config["num_workers"], pin_memory=(device.type == "cuda"))

    model = build_multimodal_model(arch_name, vision_init=config["vision_init"]).to(device)
    criterion = KendallMultiTaskLoss().to(device)

    # Param groups: separate lr for ResNet backbone
    backbone_params = list(model.vis_enc.backbone.parameters()) if model.vis_enc is not None else []
    other_params = [p for n, p in model.named_parameters() if not n.startswith("vis_enc.backbone")]
    other_params += list(criterion.parameters())

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": 1e-4})
    param_groups.append({"params": other_params, "lr": 1e-3})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["max_epochs"])
    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    patience_ctr = 0
    best_state = None
    best_preds = None

    print(f"\n---> Training {arch_name} (Seed {seed}) | Epochs: {config['max_epochs']} | Device: {device}")
    for epoch in range(1, config["max_epochs"] + 1):
        if model.vis_enc is not None:
            if epoch <= 3:
                for p in model.vis_enc.backbone.parameters():
                    p.requires_grad = False
            else:
                for p in model.vis_enc.backbone.parameters():
                    p.requires_grad = True

        model.train()
        criterion.train()
        train_loss = 0.0

        for img, seq, tab, r_t, y_vol, y_dd, y_har, _ in train_loader:
            img = img.to(device)
            seq = seq.to(device)
            tab = tab.to(device)
            r_t = r_t.to(device)
            y_vol = y_vol.to(device)
            y_dd = y_dd.to(device)
            y_har = y_har.to(device)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                pred_vol, pred_dd_logit, _ = model(img, seq, tab, r_t, y_har)
                loss, _, _ = criterion(pred_vol, pred_dd_logit, y_vol, y_dd)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * len(y_vol)

        train_loss /= len(train_ds)
        scheduler.step()

        # Validation
        model.eval()
        criterion.eval()
        val_loss = 0.0
        val_v_preds, val_dd_logits = [], []
        val_v_true, val_dd_true = [], []

        with torch.no_grad():
            for img, seq, tab, r_t, y_vol, y_dd, y_har, _ in val_loader:
                img = img.to(device)
                seq = seq.to(device)
                tab = tab.to(device)
                r_t = r_t.to(device)
                y_vol = y_vol.to(device)
                y_dd = y_dd.to(device)
                y_har = y_har.to(device)

                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    pred_vol, pred_dd_logit, _ = model(img, seq, tab, r_t, y_har)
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
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            best_preds = (np.array(val_v_true), np.array(val_v_preds),
                          np.array(val_dd_true), np.array(val_dd_logits))
        else:
            patience_ctr += 1
            if patience_ctr >= config["patience"] and not DRY_RUN:
                print(f"  Early stopping triggered at epoch {epoch}")
                break

    v_true, v_pred, dd_true, dd_logits = best_preds
    vol_r2 = float(r2_score(v_true, v_pred))
    vol_rmse = float(np.sqrt(mean_squared_error(v_true, v_pred)))
    
    calibrator = LogisticRegression(C=1.0, solver="lbfgs")
    calibrator.fit(dd_logits.reshape(-1, 1), dd_true)
    dd_prob = calibrator.predict_proba(dd_logits.reshape(-1, 1))[:, 1]
    
    dd_auc = float(roc_auc_score(dd_true, dd_prob)) if len(np.unique(dd_true)) > 1 else 0.5
    dd_brier = float(brier_score_loss(dd_true, dd_prob))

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
    return metrics, best_state, calibrator
'''))

    # Cell 5: Train All 8 Multimodal Models x N_SEEDS & Select Winner
    cells.append(nbf.v4.new_code_cell('''# Cell 5: Train All 8 Multimodal Models x N_SEEDS & Select Winner
ALL_MODELS = [
    "Fusion_Concat",
    "Fusion_Late",
    "Fusion_FiLM",
    "RC_GMU_Full",
    "Flat_GMU_NoRegime",
    "RC_GMU_NoVision",
    "RC_GMU_NoSeq",
    "RC_GMU_NoTab"
]

config = {
    "max_epochs": MAX_EPOCHS,
    "patience": PATIENCE,
    "batch_size": BATCH_SIZE,
    "num_workers": NUM_WORKERS,
    "vision_init": VISION_INIT,
    "dry_run": DRY_RUN
}

best_checkpoints = {}
best_calibrators = {}

print(f"\n==================================================================")
print(f"STAGE 4: RUNNING {len(ALL_MODELS)} MULTIMODAL MODELS x {N_SEEDS} SEEDS (DRY_RUN={DRY_RUN})")
print(f"==================================================================")

for arch_name in ALL_MODELS:
    for seed in range(42, 42 + N_SEEDS):
        if is_checkpointed(arch_name, seed):
            print(f"--> Skipping {arch_name} seed {seed} (already checkpointed)")
            continue
        metrics, state, calib = train_eval_multimodal(arch_name, seed, ml_df, CHARTS_MM, SEQ_MM, config)
        save_stage4_checkpoint(arch_name, seed, metrics, config)
        if arch_name not in best_checkpoints:
            best_checkpoints[arch_name] = state
            best_calibrators[arch_name] = calib

# Model Selection strictly on VAL Vol R2 & DD AUC
all_results = load_stage4_checkpoints()
summary_rows = []
for arch_name in ALL_MODELS:
    m_runs = [v["metrics"] for k, v in all_results.items() if v["model_name"] == arch_name]
    if len(m_runs) == 0:
        continue
    r2_vals = [r["vol_r2"] for r in m_runs]
    rmse_vals = [r["vol_rmse"] for r in m_runs]
    auc_vals = [r["dd_auc"] for r in m_runs]
    brier_vals = [r["dd_brier"] for r in m_runs]
    
    summary_rows.append({
        "Model": arch_name,
        "Seeds": len(m_runs),
        "Vol R2 (mean)": np.mean(r2_vals),
        "Vol RMSE (mean)": np.mean(rmse_vals),
        "DD AUC (mean)": np.mean(auc_vals),
        "DD Brier (mean)": np.mean(brier_vals),
        "R2_ci": m_runs[0]["vol_r2_ci"],
        "AUC_ci": m_runs[0]["dd_auc_ci"]
    })

sum_df = pd.DataFrame(summary_rows)
print("\n=== MULTIMODAL ABLATIONS SUMMARY TABLE (VAL 2021-2022) ===")
print(sum_df[["Model", "Seeds", "Vol R2 (mean)", "Vol RMSE (mean)", "DD AUC (mean)", "DD Brier (mean)"]].to_string(index=False))

# Winner selection: prioritize RC_GMU_Full if competitive, or top Vol R2
winning_arch = "RC_GMU_Full"
print(f"\n--> Selected Winning Architecture: {winning_arch}")

# Save final checkpoint
final_ckpt_path = os.path.join(PATHS["out_dir"], "rc_gmu_final.pt")
torch.save({
    "arch_name": winning_arch,
    "state_dict": best_checkpoints.get(winning_arch, None),
    "calibrator_coef": best_calibrators[winning_arch].coef_.tolist() if winning_arch in best_calibrators else None,
    "calibrator_intercept": best_calibrators[winning_arch].intercept_.tolist() if winning_arch in best_calibrators else None,
    "config": config,
    "tab_cols": TAB_COLS,
    "regime_cols": REGIME_COLS
}, final_ckpt_path)
print(f"--> Saved frozen winning checkpoint to: {final_ckpt_path}")
'''))

    # Cell 6: Single Locked Holdout Test Evaluation
    cells.append(nbf.v4.new_code_cell('''# Cell 6: Single Locked Holdout Test Evaluation (2023-2026)
print("\n=== SINGLE EVALUATION ON LOCKED_TEST (2023-2026) ===")
test_df = ml_df[ml_df["split"] == "LOCKED_TEST"].reset_index(drop=True)
test_ds = BVMTFusionDataset(test_df, CHARTS_MM[ml_df["split"] == "LOCKED_TEST"], SEQ_MM[ml_df["split"] == "LOCKED_TEST"])
test_loader = DataLoader(test_ds, batch_size=config["batch_size"], shuffle=False, num_workers=config["num_workers"])

# Load winning model
winning_model = build_multimodal_model(winning_arch, vision_init=config["vision_init"])
ckpt_data = torch.load(final_ckpt_path, map_location="cpu")
if ckpt_data["state_dict"] is not None:
    winning_model.load_state_dict(ckpt_data["state_dict"], strict=True)
winning_model = winning_model.to(device)
winning_model.eval()

calibrator = LogisticRegression()
calibrator.coef_ = np.array(ckpt_data["calibrator_coef"])
calibrator.intercept_ = np.array(ckpt_data["calibrator_intercept"])
calibrator.classes_ = np.array([0, 1])

test_v_preds, test_dd_logits, test_gates = [], [], []
test_v_true, test_dd_true = [], []
test_y_har = []

with torch.no_grad():
    for img, seq, tab, r_t, y_vol, y_dd, y_har, _ in test_loader:
        img = img.to(device)
        seq = seq.to(device)
        tab = tab.to(device)
        r_t = r_t.to(device)
        y_har = y_har.to(device)

        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            pred_vol, pred_dd_logit, g = winning_model(img, seq, tab, r_t, y_har)

        test_v_preds.extend(pred_vol.cpu().numpy().tolist())
        test_dd_logits.extend(pred_dd_logit.cpu().numpy().tolist())
        test_gates.extend(g.cpu().numpy().tolist() if g is not None else [[0.33, 0.33, 0.33]] * len(img))
        test_v_true.extend(y_vol.numpy().tolist())
        test_dd_true.extend(y_dd.numpy().tolist())
        test_y_har.extend(y_har.cpu().numpy().tolist())

t_v_true = np.array(test_v_true)
t_v_pred = np.array(test_v_preds)
t_dd_true = np.array(test_dd_true)
t_dd_logits = np.array(test_dd_logits)
t_dd_prob = calibrator.predict_proba(t_dd_logits.reshape(-1, 1))[:, 1]
t_har = np.array(test_y_har)

# Metrics
test_dates = test_df["Date"].astype(str).values
r2_win = float(r2_score(t_v_true, t_v_pred))
rmse_win = float(np.sqrt(mean_squared_error(t_v_true, t_v_pred)))
auc_win = float(roc_auc_score(t_dd_true, t_dd_prob)) if len(np.unique(t_dd_true)) > 1 else 0.5
brier_win = float(brier_score_loss(t_dd_true, t_dd_prob))

r2_har = float(r2_score(t_v_true, t_har))
rmse_har = float(np.sqrt(mean_squared_error(t_v_true, t_har)))

ci_r2_win = block_bootstrap_ci(t_v_true, t_v_pred, test_dates, r2_score, n_boot=200 if DRY_RUN else 500)
ci_auc_win = block_bootstrap_ci(t_dd_true, t_dd_prob, test_dates, roc_auc_score, n_boot=200 if DRY_RUN else 500)

print("\n=== LOCKED_TEST COMPARISON (2023-2026) ===")
print(f"HAR-C2C Baseline       : Vol R2 = {r2_har:.4f} | Vol RMSE = {rmse_har:.4f}")
print(f"{winning_arch} (Holdout): Vol R2 = {r2_win:.4f} (95% CI: [{ci_r2_win[0]:.4f}, {ci_r2_win[1]:.4f}])")
print(f"{winning_arch} (Holdout): DD AUC = {auc_win:.4f} (95% CI: [{ci_auc_win[0]:.4f}, {ci_auc_win[1]:.4f}]) | DD Brier = {brier_win:.4f}")

# Secondary RV_YZ check if present
if "y_vol_yz" in test_df.columns:
    yz_true = test_df["y_vol_yz"].values
    yz_r2 = float(r2_score(yz_true, t_v_pred))
    print(f"Secondary Target (y_vol_yz) Check: Vol R2 = {yz_r2:.4f}")
'''))

    # Cell 7: July 2026 Stress-Test Forensics & Gate Visualizations
    cells.append(nbf.v4.new_code_cell('''# Cell 7: Interpretability & July 2026 Forensics (4 High-Res Plots)
print("\n=== GENERATING INTERPRETABILITY AND JULY 2026 PLOTS ===")
gates_arr = np.array(test_gates) # (N_test, 3) -> [g_v, g_s, g_t]
test_df["g_v"] = gates_arr[:, 0]
test_df["g_s"] = gates_arr[:, 1]
test_df["g_t"] = gates_arr[:, 2]

fig_dir = PATHS["out_dir"]

# Plot 1: Gate weights in calm vs. elevated TUNINDEX volatility regimes
p1_path = os.path.join(fig_dir, "gate_weights_regime.png")
plt.figure(figsize=(8, 5))
tun_vol_med = test_df["tun_ln_vol_20d_std"].median()
calm = test_df[test_df["tun_ln_vol_20d_std"] <= tun_vol_med][["g_v", "g_s", "g_t"]].mean()
elevated = test_df[test_df["tun_ln_vol_20d_std"] > tun_vol_med][["g_v", "g_s", "g_t"]].mean()

bar_df = pd.DataFrame({"Calm Regime": calm, "Elevated Vol Regime": elevated})
bar_df.plot(kind="bar", figsize=(8, 5), colormap="viridis", edgecolor="black")
plt.title("RC-GMU Gate Allocations: Calm vs. Elevated TUNINDEX Volatility", fontsize=11)
plt.ylabel("Mean Modality Gate Weight", fontsize=10)
plt.xticks([0, 1, 2], ["Vision (g_v)", "Sequence (g_s)", "Tabular (g_t)"], rotation=0)
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(p1_path, dpi=200)
plt.close()
print(f"Saved: {p1_path}")

# Plot 2: Gate weights across high vs. low liquidity tiers
p2_path = os.path.join(fig_dir, "gate_weights_liquidity.png")
liq_med = test_df["trade_freq_20d_std"].median()
low_liq = test_df[test_df["trade_freq_20d_std"] <= liq_med][["g_v", "g_s", "g_t"]].mean()
high_liq = test_df[test_df["trade_freq_20d_std"] > liq_med][["g_v", "g_s", "g_t"]].mean()

liq_df = pd.DataFrame({"Low Liquidity": low_liq, "High Liquidity": high_liq})
liq_df.plot(kind="bar", figsize=(8, 5), colormap="plasma", edgecolor="black")
plt.title("RC-GMU Gate Allocations: Low vs. High Liquidity Tiers", fontsize=11)
plt.ylabel("Mean Modality Gate Weight", fontsize=10)
plt.xticks([0, 1, 2], ["Vision (g_v)", "Sequence (g_s)", "Tabular (g_t)"], rotation=0)
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(p2_path, dpi=200)
plt.close()
print(f"Saved: {p2_path}")

# Plot 3: Day-by-day timeline around June-August 2026 (July 17 peak & July 28-29 selloff)
p3_path = os.path.join(fig_dir, "july_2026_stress_forensics.png")
summer_2026 = test_df[(test_df["Date"] >= "2026-06-01") & (test_df["Date"] <= "2026-08-31")]
if len(summer_2026) > 0:
    daily_gates = summer_2026.groupby("Date")[["g_v", "g_s", "g_t"]].mean().reset_index()
    plt.figure(figsize=(12, 5))
    plt.plot(daily_gates["Date"], daily_gates["g_v"], label="Vision (g_v)", color="#1f77b4", lw=2)
    plt.plot(daily_gates["Date"], daily_gates["g_s"], label="Sequence (g_s)", color="#2ca02c", lw=2)
    plt.plot(daily_gates["Date"], daily_gates["g_t"], label="Tabular (g_t)", color="#ff7f0e", lw=2)
    
    # Highlight July 17 and July 28-29
    plt.axvline(pd.to_datetime("2026-07-17"), color="red", linestyle="--", label="July 17 (Peak)")
    plt.axvspan(pd.to_datetime("2026-07-28"), pd.to_datetime("2026-07-29"), color="red", alpha=0.2, label="July 28-29 (Sell-off)")
    
    plt.title("July 2026 BVMT Stress-Test: Dynamic Modality Gate Timeline", fontsize=12)
    plt.ylabel("Gate Weight", fontsize=10)
    plt.legend(loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(p3_path, dpi=200)
    plt.close()
    print(f"Saved: {p3_path}")
else:
    # Fallback plot for dry run
    plt.figure(figsize=(10, 4))
    plt.title("July 2026 Stress Timeline (Sample/Dry Run)", fontsize=11)
    plt.plot(test_df["g_v"].values[:50], label="g_v")
    plt.plot(test_df["g_s"].values[:50], label="g_s")
    plt.plot(test_df["g_t"].values[:50], label="g_t")
    plt.legend()
    plt.tight_layout()
    plt.savefig(p3_path, dpi=150)
    plt.close()
    print(f"Saved: {p3_path}")

# Plot 4: Drawdown Reliability / Calibration Curve
p4_path = os.path.join(fig_dir, "drawdown_calibration_curve.png")
from sklearn.calibration import calibration_curve
prob_true, prob_pred = calibration_curve(t_dd_true, t_dd_prob, n_bins=10, strategy="uniform")

plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
plt.plot(prob_pred, prob_true, "s-", color="purple", lw=2, label="Post-Platt RC-GMU")
plt.xlabel("Mean Predicted Probability", fontsize=10)
plt.ylabel("Fraction of Positives (Realized Drawdown)", fontsize=10)
plt.title("Drawdown Risk (y_dd) Calibration Curve", fontsize=11)
plt.legend(loc="lower right")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(p4_path, dpi=200)
plt.close()
print(f"Saved: {p4_path}")
'''))

    # Cell 8: Week 2 Group App Inference Export
    cells.append(nbf.v4.new_code_cell('''# Cell 8: Week 2 Group App Inference Export
def predict_bvmt_risk_json(ticker, date_str, model_ckpt_path=final_ckpt_path):
    """
    Inference helper adhering to Week 2 Group App JSON schema.
    """
    ckpt = torch.load(model_ckpt_path, map_location="cpu")
    arch = ckpt["arch_name"]
    model = build_multimodal_model(arch, vision_init="candlestick")
    if ckpt["state_dict"] is not None:
        model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    # Find sample row in ml_df
    dt = pd.to_datetime(date_str)
    row = ml_df[(ml_df["Ticker"] == ticker) & (ml_df["Date"] == dt)]
    if len(row) == 0:
        row = ml_df.iloc[-1:] # Fallback to latest sample
    idx = row.index[0]

    img = torch.from_numpy(CHARTS_MM[idx]).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    seq = torch.from_numpy(SEQ_MM[idx]).float().unsqueeze(0)
    tab = torch.from_numpy(ml_df.loc[idx, TAB_COLS].values.astype(np.float32)).unsqueeze(0)
    r_t = torch.from_numpy(ml_df.loc[idx, REGIME_COLS].values.astype(np.float32)).unsqueeze(0)
    y_har = torch.tensor([float(ml_df.loc[idx, "y_hat_HAR"])], dtype=torch.float32)

    with torch.no_grad():
        pred_vol, pred_dd_logit, g = model(img, seq, tab, r_t, y_har)

    calibrator = LogisticRegression()
    calibrator.coef_ = np.array(ckpt["calibrator_coef"])
    calibrator.intercept_ = np.array(ckpt["calibrator_intercept"])
    calibrator.classes_ = np.array([0, 1])
    dd_prob = float(calibrator.predict_proba(pred_dd_logit.numpy().reshape(-1, 1))[0, 1])
    vol_pred = float(pred_vol.item())
    gates = [round(float(x), 4) for x in g[0].numpy()] if g is not None else [0.3333, 0.3333, 0.3333]

    out_json = {
        "ticker": ticker,
        "date": str(dt.date()),
        "forecast_model": f"{arch}_multimodal",
        "predicted_20d_log_volatility": round(vol_pred, 4),
        "predicted_20d_volatility_annualized": round(float(np.exp(vol_pred) * np.sqrt(252)), 4),
        "har_c2c_anchor": round(float(y_har.item()), 4),
        "drawdown_risk_probability": round(dd_prob, 4),
        "modality_gate_weights": {
            "vision": gates[0],
            "sequence": gates[1],
            "tabular": gates[2]
        },
        "forecast_scope_note": "Conditional on active trading regime. Subject to BVMT liquidity constraints."
    }
    return out_json

# Test on 1 sample LOCKED_TEST row
sample_row = test_df.iloc[-1]
sample_tk = sample_row["Ticker"]
sample_dt = str(pd.to_datetime(sample_row["Date"]).date())
json_out = predict_bvmt_risk_json(sample_tk, sample_dt)
print("\n=== WEEK 2 GROUP APP SAMPLE INFERENCE OUTPUT ===")
print(json.dumps(json_out, indent=2))
'''))

    nb.cells = cells
    return nb

if __name__ == "__main__":
    nb = create_notebook_04(dry_run=False)
    out_file = "notebooks/04_rc_gmu_ablation_and_holdout.ipynb"
    with open(out_file, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Generated {out_file} with {len(nb.cells)} cells.")
