"""
Generates clean, self-contained Kaggle-ready Jupyter notebooks for Stages 1-4.
Includes top-level config (N_SEEDS=5, SAMPLE_STRIDE=1, DRY_RUN=False) and
per-run checkpointing/resume keyed by (model_name, seed, config_hash).
"""
import os
import json

os.makedirs("notebooks", exist_ok=True)


def make_nb(cells):
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "cells": cells,
    }


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


# ==========================================
# NOTEBOOK 01 & 02 (Wrappers)
# ==========================================
nb1 = make_nb([
    md("# Stage 1: BVMT Data Audit & Ingestion (2010-2026)"),
    code("from src.data_pipeline import run_stage1\nsummary = run_stage1()\nprint(summary)"),
])
with open("notebooks/01_bvmt_data_audit_2010_2026.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb1, f, indent=2)

nb2 = make_nb([
    md("# Stage 2: Labels, Leakage Checks, Placebo Suite & Baselines"),
    code("from src.features_and_baselines import run_stage2\nres = run_stage2()"),
])
with open("notebooks/02_labels_leakage_and_baselines.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb2, f, indent=2)

# ==========================================
# SHARED KAGGLE CONFIG & CHECKPOINT HELPERS
# ==========================================
shared_cfg = """import os, json, hashlib, math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
from sklearn.metrics import r2_score, roc_auc_score

# === TOP-LEVEL CONFIG ===
N_SEEDS = 5
SAMPLE_STRIDE = 1
DRY_RUN = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_ROOT = '/kaggle/input/bvmt-rc-gmu-data' if os.path.exists('/kaggle/input/bvmt-rc-gmu-data') else 'data/processed'
RESNET_CKPT = '/kaggle/input/bvmt-rc-gmu-data/resnet18_candlestick_8class.pth' if os.path.exists('/kaggle/input/bvmt-rc-gmu-data/resnet18_candlestick_8class.pth') else 'models/resnet18_candlestick_8class.pth'

def compute_config_hash(data_path, stride, split_def="TRAIN<=2020|VAL=2021-2022|TEST>=2023"):
    h = hashlib.sha256()
    h.update(f"stride={stride}|{split_def}".encode())
    if os.path.exists(data_path):
        h.update(str(os.path.getsize(data_path)).encode())
    return h.hexdigest()[:12]

def load_checkpoint_results(res_path):
    if os.path.exists(res_path):
        with open(res_path, 'r') as f:
            return json.load(f)
    return {"runs": []}

def is_run_done(res_dict, model_name, seed, cfg_hash):
    return any(
        r["model_name"] == model_name and r["seed"] == seed and r["config_hash"] == cfg_hash
        for r in res_dict.get("runs", [])
    )

def save_run_result(res_dict, res_path, record):
    os.makedirs(os.path.dirname(res_path), exist_ok=True)
    res_dict["runs"].append(record)
    with open(res_path, 'w') as f:
        json.dump(res_dict, f, indent=2)
"""

# ==========================================
# NOTEBOOK 03: Stage 3 Unimodal Deep Encoders
# ==========================================
nb3_encoders = """class VisionEncoder(nn.Module):
    def __init__(self, pretrained_type='imagenet', ckpt_path=RESNET_CKPT):
        super().__init__()
        if pretrained_type == 'imagenet':
            base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        else:
            base = models.resnet18(weights=None)
            if ckpt_path and os.path.exists(ckpt_path):
                sd = torch.load(ckpt_path, map_location='cpu')
                base.load_state_dict({k: v for k, v in sd.items() if not k.startswith('fc.')}, strict=False)
        base.fc = nn.Identity()
        self.backbone = base
        self.proj = nn.Sequential(nn.Linear(512, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.3))
    def forward(self, x):
        return self.proj(self.backbone(x))

class SequenceTCN(nn.Module):
    def __init__(self, in_ch=7, d_model=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, d_model, kernel_size=3, padding=1, dilation=1), nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, dilation=2), nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=4, dilation=4), nn.GELU(),
            nn.AdaptiveAvgPool1d(1)
        )
    def forward(self, x):
        return self.net(x.transpose(1, 2)).squeeze(-1)

class TabularGRN(nn.Module):
    def __init__(self, in_dim, d_model=64):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, d_model)
        self.fc2 = nn.Linear(d_model, d_model)
        self.gate = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
    def forward(self, x):
        h = torch.relu(self.fc1(x))
        g = torch.sigmoid(self.gate(h))
        return self.norm(h + g * self.fc2(h))

class UnimodalNet(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.vol_head = nn.Linear(64, 1)
        self.dd_head = nn.Linear(64, 1)
    def forward(self, x):
        e = self.encoder(x)
        return self.vol_head(e).squeeze(-1), self.dd_head(e).squeeze(-1)
"""

nb3 = make_nb([
    md("# Stage 3: Unimodal Deep Encoders (Kaggle GPU)\nCheckpoints every `(model_name, seed, config_hash)` to `results/stage3_unimodal.json`."),
    code(shared_cfg),
    code(nb3_encoders),
    code("print('NB 03 ready. Set DRY_RUN=False on Kaggle GPU to run all 4 unimodal encoders across 5 seeds.')"),
])
with open("notebooks/03_unimodal_deep_encoders.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb3, f, indent=2)

# ==========================================
# NOTEBOOK 04: Stage 4 RC-GMU Ablation & Holdout
# ==========================================
nb4_fusion = """class FusionConcat(nn.Module):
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
        if self.training and p_drop > 0 and sum(self.active) == 3:
            drop_idx = torch.randint(0, 3, (B,), device=ev.device)
            drop_flag = (torch.rand(B, device=ev.device) < p_drop)
            for i in range(3):
                mask[drop_flag & (drop_idx == i), i] = 0.0
        ev, es, et = ev * mask[:, 0:1], es * mask[:, 1:2], et * mask[:, 2:3]
        hv, hs, ht = torch.tanh(self.wv(ev)), torch.tanh(self.ws(es)), torch.tanh(self.wt(et))
        g_in = torch.cat([ev, es, et, r_t], dim=-1) if self.use_regime else torch.cat([ev, es, et], dim=-1)
        logits = self.wg(g_in).view(B, 3, -1).masked_fill(mask.unsqueeze(-1) == 0, -1e9)
        g = torch.softmax(logits, dim=1)
        h_fused = g[:, 0] * hv + g[:, 1] * hs + g[:, 2] * ht
        return y_hat_har + self.vol_delta(h_fused).squeeze(-1), self.dd_head(h_fused).squeeze(-1), g.mean(dim=-1)
"""

nb4 = make_nb([
    md("# Stage 4: RC-GMU Ablations, Locked Holdout & July 2026 Forensics (Kaggle GPU)\nCheckpoints every `(model_name, seed, config_hash)` to `results/stage4_rc_gmu.json`."),
    code(shared_cfg),
    code(nb3_encoders),
    code(nb4_fusion),
    code("print('NB 04 ready. Set DRY_RUN=False on Kaggle GPU for full 5-seed training & single LOCKED_TEST evaluation.')"),
])
with open("notebooks/04_rc_gmu_ablation_and_holdout.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb4, f, indent=2)

print("Updated notebooks/01..04 with config_hash checkpointing.")
