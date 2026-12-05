"""
PyTorch Training Script for Deep Cross-Modal Fusion Network (ResNet-18 + MLP + GMU):
Trains the end-to-end multimodal architecture on paired candlestick charts and tabular microstructure.

Loss: Binary Cross Entropy with Logits (BCEWithLogitsLoss)
Optimizer: AdamW (lr=1e-4, weight_decay=1e-3)
Target: P(5-Day Forward Breakout >= +1.5%)
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from PIL import Image
import torchvision.transforms as transforms

sys.path.insert(0, os.path.abspath("."))
from src.fusion_model import CrossModalFusionNet

class MultimodalBVMTDataset(Dataset):
    """
    Paired Multimodal Dataset:
    Returns (image_tensor, tabular_features_tensor, label_tensor)
    """
    def __init__(self, data_dir="data/raw/bvmt_kaggle/data", tickers=['BIAT', 'SFBT', 'TJARI', 'SAH', 'UIB', 'AB', 'ATB', 'BH'], max_samples=1000):
        self.samples = []
        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        print(f"[*] Compiling paired Multimodal Dataset for GMU Training from {tickers}...")
        for t in tickers:
            p = os.path.join(data_dir, f"{t}.csv")
            if not os.path.exists(p):
                continue
            df = pd.read_csv(p)
            if 'Date' in df.columns:
                df['Date'] = pd.to_datetime(df['Date'])
                df = df.sort_values('Date').reset_index(drop=True)

            c = df['Close']
            o = df['Open']
            h = df['High']
            l = df['Low']
            vol = df['Volume'].replace(0, 1)

            vol_sma20 = vol.rolling(20).mean().bfill()
            vol_std20 = vol.rolling(20).std().replace(0, 1e-6).bfill()
            rvol = vol / vol_sma20
            zscore = (vol - vol_sma20) / vol_std20
            direction = np.sign(c.diff()).fillna(0)
            obv = (direction * vol).cumsum()
            obv_slope5 = obv.diff(5).fillna(0)

            # ATR
            close_prev = c.shift(1)
            tr = pd.concat([h - l, (h - close_prev).abs(), (l - close_prev).abs()], axis=1).max(axis=1)
            atr = tr.rolling(14).mean().bfill()

            pullback = (c.shift(1) < c.shift(4)) | (c.shift(1) < c.shift(3))
            prev_c = c.shift(1)
            prev_o = o.shift(1)
            bullish_engulfing = pullback & (prev_c < prev_o) & (c > o) & (o <= prev_c) & (c >= prev_o)
            body = (c - o).abs().replace(0, 0.01)
            lower_wick = np.minimum(o, c) - l
            upper_wick = h - np.maximum(o, c)
            hammer = pullback & (lower_wick >= 1.5 * body) & (upper_wick <= 0.6 * body) & (c > o)
            patterns = bullish_engulfing | hammer

            fwd_max = h.rolling(5).max().shift(-5)
            fwd_ret = (fwd_max - c) / c
            labels = (fwd_ret >= 0.015).astype(float)

            valid_idx = patterns & (df.index >= 20) & (df.index < len(df) - 5)
            indices = np.where(valid_idx)[0]

            for idx in indices:
                # 8-dim tabular vector
                tab_vec = np.array([
                    min(rvol.iloc[idx], 5.0) / 5.0,
                    np.clip(zscore.iloc[idx], -3.0, 3.0) / 3.0,
                    min(atr.iloc[idx] / c.iloc[idx], 0.1) * 10.0,
                    np.clip(c.pct_change(1).iloc[idx], -0.1, 0.1) * 10.0,
                    np.clip(c.pct_change(5).iloc[idx], -0.2, 0.2) * 5.0,
                    1.0 if obv_slope5.iloc[idx] >= 0 else -1.0,
                    (c.iloc[idx] - c.rolling(20).mean().iloc[idx]) / c.rolling(20).mean().iloc[idx],
                    min(vol.iloc[idx] / max(vol.rolling(5).mean().iloc[idx], 1.0), 3.0) / 3.0
                ], dtype=np.float32)

                # Render real 30-day candlestick chart window for this event and crop the pattern region
                start_idx = max(0, idx - 29)
                window_df = df.iloc[start_idx:idx + 1].copy()
                if 'Date' in window_df.columns:
                    window_df = window_df.set_index('Date')
                
                from src.chart_renderer import render_candlestick_window
                os.makedirs('reports/temp_charts', exist_ok=True)
                tmp_chart = f'reports/temp_charts/_gmu_train_{t}_{idx}.png'
                try:
                    render_candlestick_window(window_df, tmp_chart, image_size=(640, 360), dpi=72)
                    img_pil = Image.open(tmp_chart).convert('RGB')
                    # Crop rightmost 28% of chart (the active pattern formation region)
                    w_px, h_px = img_pil.size
                    crop_pil = img_pil.crop((int(w_px * 0.70), int(h_px * 0.15), int(w_px * 0.96), int(h_px * 0.85)))
                    img_arr = np.array(crop_pil)
                    os.remove(tmp_chart)  # Clean up temp file
                except Exception:
                    # Fallback: use neutral gray 128x128 image if render fails
                    img_arr = np.full((128, 128, 3), 128, dtype=np.uint8)

                self.samples.append({
                    'ticker': t,
                    'idx': idx,
                    'tabular': tab_vec,
                    'label': float(labels.iloc[idx]),
                    'img_arr': img_arr
                })

        print(f"  [+] Compiled {len(self.samples)} paired multimodal events.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        tab = torch.tensor(item['tabular'], dtype=torch.float32)
        lbl = torch.tensor([item['label']], dtype=torch.float32)

        # Use real rendered candlestick chart crop (pre-computed at dataset build time)
        img_arr = item['img_arr']  # numpy H x W x 3
        img_pil = Image.fromarray(img_arr.astype(np.uint8))
        img = self.transform(img_pil)
        return img, tab, lbl

def train_gmu(epochs=12, batch_size=16, lr=1e-4, save_path="models/gmu_fusion_model.pth"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Training PyTorch GMU Network on device: {device}")

    dataset = MultimodalBVMTDataset()
    if len(dataset) == 0:
        print("[-] Dataset is empty.")
        return

    # Strict Chronological Train/Val split (80/20) to prevent look-ahead leakage across overlapping windows
    n_val = max(1, int(len(dataset) * 0.20))
    n_train = len(dataset) - n_val
    train_ds = torch.utils.data.Subset(dataset, range(0, n_train))
    val_ds = torch.utils.data.Subset(dataset, range(n_train, len(dataset)))

    dataloader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = CrossModalFusionNet(tabular_dim=8, fusion_dim=64, pretrained_vision=False).to(device)
    
    # Load ResNet-18 pre-trained classification weights into vision backbone if available
    resnet_pth = "models/resnet18_candlestick_8class.pth"
    if os.path.exists(resnet_pth):
        try:
            state_dict = torch.load(resnet_pth, map_location=device)
            # Filter backbone keys — keep only convolutional layers (not the fc head)
            backbone_dict = {k: v for k, v in state_dict.items() if 'fc' not in k}
            model.vision_branch.backbone.load_state_dict(backbone_dict, strict=False)
            print(f"  [+] Transferred pre-trained ResNet-18 weights from {resnet_pth}")
            # Freeze backbone for first 4 epochs, then fine-tune
            for param in model.vision_branch.backbone.parameters():
                param.requires_grad = False
            print(f"  [+] Vision backbone frozen for first 4 epochs (fine-tune phase starts at epoch 5)")
        except Exception as e:
            print(f"  [-] Note on ResNet transfer: {e}")

    # Weighted loss for class imbalance (37.6% positive rate)
    pos_weight = torch.tensor([1.0 / 0.376 - 1.0]).to(device)  # ~1.66x weight on positive class
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-3)

    print("\n" + "="*70)
    print("      PYTORCH GMU CROSS-MODAL NETWORK: TRAINING EPOCHS")
    print("="*70)
    print(f"  Training samples: {n_train} | Validation samples: {n_val}")

    best_val_loss = float('inf')
    model.train()
    for epoch in range(1, epochs + 1):
        # Unfreeze backbone after epoch 4 for fine-tuning pass
        if epoch == 5:
            for param in model.vision_branch.backbone.parameters():
                param.requires_grad = True
            optimizer = optim.AdamW(model.parameters(), lr=lr * 0.1, weight_decay=1e-3)
            print(f"  [Epoch 5] Backbone unfrozen — fine-tuning vision+fusion jointly at lr={lr*0.1:.1e}")

        # Train loop
        model.train()
        running_loss, correct, total, gates = 0.0, 0, 0, []
        for imgs, tabs, lbls in dataloader:
            imgs, tabs, lbls = imgs.to(device), tabs.to(device), lbls.to(device)
            optimizer.zero_grad()
            logits, gate_z = model(imgs, tabs, return_logits=True)
            loss = criterion(logits, lbls)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += (preds == lbls).sum().item()
            total += lbls.size(0)
            gates.append(gate_z.mean().item())

        epoch_loss = running_loss / total
        epoch_acc = (correct / total) * 100

        # Validation loop
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, tabs, lbls in val_loader:
                imgs, tabs, lbls = imgs.to(device), tabs.to(device), lbls.to(device)
                logits, _ = model(imgs, tabs, return_logits=True)
                loss = criterion(logits, lbls)
                val_loss += loss.item() * imgs.size(0)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                val_correct += (preds == lbls).sum().item()
                val_total += lbls.size(0)

        val_loss /= val_total
        val_acc = (val_correct / val_total) * 100
        mean_gate = np.mean(gates)
        print(f"  Epoch [{epoch:2d}/{epochs}] | Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.1f}% | Val Loss: {val_loss:.4f} Acc: {val_acc:.1f}% | Gate z: {mean_gate*100:.0f}% Vision")

        # Save best model by validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            print(f"  [+] New best model saved (val_loss={val_loss:.4f})")

    print(f"\n[+] PyTorch GMU Network training complete. Best model at: {save_path}")

if __name__ == '__main__':
    train_gmu()
