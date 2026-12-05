"""
Academic Benchmark Runner for Candlestick Pattern Recognition
Smart Investment Challenge (BVMT) - Chart & Volume Reader

Compares 3 Deep Learning Architectures:
1. Custom Baseline CNN (from scratch) (~0.91M params)
2. MobileNet-V3 Small (Transfer Learning) (~1.53M params)
3. ResNet-18 (Transfer Learning) (~11.18M params)
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.vision_model import build_vision_model
from src.pattern_engine import CLASSES, CLASS_MAP

class CandlestickPatternDataset(Dataset):
    def __init__(self, root_dir, split="train", transform=None, max_samples=None):
        self.images_dir = os.path.join(root_dir, "images", split)
        self.labels_dir = os.path.join(root_dir, "labels", split)
        self.transform = transform
        self.samples = []

        if not os.path.exists(self.images_dir):
            raise FileNotFoundError(f"Missing image split directory: {self.images_dir}")

        valid_fnames = [f for f in os.listdir(self.images_dir) if f.endswith('.png')]
        for fname in valid_fnames:
            lbl_fname = fname.replace('.png', '.txt')
            lbl_path = os.path.join(self.labels_dir, lbl_fname)
            if os.path.exists(lbl_path):
                with open(lbl_path, 'r') as f:
                    lines = [l.strip().split() for l in f if l.strip()]
                if lines:
                    lines.sort(key=lambda x: float(x[1]))
                    latest_class_id = int(lines[-1][0])
                    if 0 <= latest_class_id < len(CLASSES):
                        img_path = os.path.join(self.images_dir, fname)
                        self.samples.append((img_path, latest_class_id))

        if max_samples and len(self.samples) > max_samples:
            np.random.seed(42)
            indices = np.random.choice(len(self.samples), max_samples, replace=False)
            self.samples = [self.samples[i] for i in indices]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, class_id = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, class_id

def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val_tf = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return train_tf, val_tf

def compute_class_weights(train_dataset, device):
    train_targets = [sample[1] for sample in train_dataset.samples]
    class_counts = torch.bincount(torch.tensor(train_targets), minlength=len(CLASSES)).float()
    class_weights = 1.0 / (class_counts + 1e-5)
    class_weights = (class_weights / class_weights.sum()) * len(CLASSES)
    return class_weights.to(device)

def benchmark_latency(model, device, num_runs=100):
    model.eval()
    dummy = torch.randn(1, 3, 128, 128).to(device)
    # Warmup
    for _ in range(20):
        with torch.no_grad():
            _ = model(dummy)
    if device.type == 'cuda':
        torch.cuda.synchronize()

    times = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(dummy)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(times))
    throughput = 1000.0 / mean_ms
    return mean_ms, throughput

def evaluate_model(model, loader, device):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for imgs, targets in loader:
            imgs = imgs.to(device)
            outs = model(imgs)
            _, preds = torch.max(outs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.numpy())

    acc = accuracy_score(all_targets, all_preds) * 100
    macro_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0) * 100
    weighted_f1 = f1_score(all_targets, all_preds, average='weighted', zero_division=0) * 100
    macro_prec = precision_score(all_targets, all_preds, average='macro', zero_division=0) * 100
    macro_rec = recall_score(all_targets, all_preds, average='macro', zero_division=0) * 100
    cm = confusion_matrix(all_targets, all_preds)
    return {
        'acc': acc,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'macro_prec': macro_prec,
        'macro_rec': macro_rec,
        'cm': cm,
        'preds': all_preds,
        'targets': all_targets
    }

def main():
    parser = argparse.ArgumentParser(description="Run Academic Deep Learning Model Benchmark")
    parser.add_argument('--data-dir', default='data/pattern_dataset', type=str)
    parser.add_argument('--epochs', default=8, type=int)
    parser.add_argument('--batch-size', default=64, type=int)
    parser.add_argument('--max-samples', default=4000, type=int)
    parser.add_argument('--eval-only', action='store_true', help="Evaluate pre-trained weights without training")
    parser.add_argument('--device', default=None, type=str)
    parser.add_argument('--out-dir', default='reports', type=str)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs('models', exist_ok=True)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Benchmark Running on Device: {device}")

    train_tf, val_tf = get_transforms()
    test_dataset = CandlestickPatternDataset(args.data_dir, split="test", transform=val_tf)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    print(f"[*] Loaded Test Dataset: {len(test_dataset):,} samples")

    models_config = [
        ('custom_cnn', 'Custom Baseline CNN', 'models/custom_cnn_8class.pth'),
        ('mobilenet_v3_small', 'MobileNet-V3 Small', 'models/mobilenet_v3_small_8class.pth'),
        ('resnet18', 'ResNet-18', 'models/resnet18_candlestick_8class.pth')
    ]

    benchmark_summary = []

    for model_key, display_name, ckpt_path in models_config:
        print(f"\n{'='*70}\n[Architecture: {display_name}]\n{'='*70}")
        model = build_vision_model(model_name=model_key, num_classes=len(CLASSES), pretrained=True)
        tot_params = sum(p.numel() for p in model.parameters())

        # Check for pre-existing checkpoint
        loaded = False
        if os.path.exists(ckpt_path):
            try:
                model.load_state_dict(torch.load(ckpt_path, map_location=device))
                print(f"  -> Loaded existing weights from {ckpt_path}")
                loaded = True
            except Exception as e:
                print(f"  -> Warning: Could not load {ckpt_path}: {e}")

        model = model.to(device)
        model_size_mb = (tot_params * 4) / (1024 * 1024) # Approximate FP32 size

        train_time_s = 0.0
        if not loaded and not args.eval_only:
            # Training required
            print(f"  -> Training {display_name} for {args.epochs} epochs...")
            train_dataset = CandlestickPatternDataset(args.data_dir, split="train", transform=train_tf, max_samples=args.max_samples)
            train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
            class_weights = compute_class_weights(train_dataset, device)
            
            criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
            
            t_start = time.time()
            for ep in range(1, args.epochs + 1):
                model.train()
                for imgs, targets in train_loader:
                    imgs, targets = imgs.to(device), targets.to(device)
                    optimizer.zero_grad()
                    outs = model(imgs)
                    loss = criterion(outs, targets)
                    loss.backward()
                    optimizer.step()
                scheduler.step()
            train_time_s = time.time() - t_start
            torch.save(model.state_dict(), ckpt_path)
            print(f"  -> Saved weights to {ckpt_path} (Elapsed: {train_time_s:.1f}s)")

        # Latency
        mean_lat_ms, fps = benchmark_latency(model, device)
        # Evaluation
        eval_metrics = evaluate_model(model, test_loader, device)

        print(f"  * Test Accuracy:  {eval_metrics['acc']:.2f}%")
        print(f"  * Macro F1-Score: {eval_metrics['macro_f1']:.2f}%")
        print(f"  * Latency:        {mean_lat_ms:.2f} ms ({fps:.1f} FPS)")

        benchmark_summary.append({
            'Model Architecture': display_name,
            'Parameters (M)': f"{tot_params/1e6:.2f}M",
            'Model Size (MB)': f"{model_size_mb:.1f} MB",
            'Inference Latency': f"{mean_lat_ms:.2f} ms",
            'Throughput (FPS)': f"{fps:.1f}",
            'Test Accuracy': f"{eval_metrics['acc']:.2f}%",
            'Macro F1': f"{eval_metrics['macro_f1']:.2f}%",
            'Weighted F1': f"{eval_metrics['weighted_f1']:.2f}%",
            'acc_raw': eval_metrics['acc'],
            'macro_f1_raw': eval_metrics['macro_f1'],
            'lat_raw': mean_lat_ms,
            'params_raw': tot_params / 1e6,
            'size_raw': model_size_mb,
            'cm': eval_metrics['cm']
        })

    # Summary DataFrame
    df = pd.DataFrame(benchmark_summary)
    cols_to_print = ['Model Architecture', 'Parameters (M)', 'Model Size (MB)', 'Inference Latency', 'Throughput (FPS)', 'Test Accuracy', 'Macro F1', 'Weighted F1']
    print("\n" + "="*85)
    print("                    ACADEMIC MODEL BENCHMARK TABLE")
    print("="*85)
    print(df[cols_to_print].to_markdown(index=False))

    # Save Markdown Table
    md_path = os.path.join(args.out_dir, 'benchmark_summary_table.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write("# Academic Deep Learning Benchmark: Candlestick Pattern Recognition\n\n")
        f.write(df[cols_to_print].to_markdown(index=False))
        f.write("\n")
    print(f"\n[+] Saved Markdown table to: {md_path}")

    # Save LaTeX Table
    tex_path = os.path.join(args.out_dir, 'benchmark_summary_table.tex')
    with open(tex_path, 'w', encoding='utf-8') as f:
        f.write(df[cols_to_print].to_latex(index=False, caption="Comparative Benchmark of Deep Learning Architectures for BVMT Candlestick Pattern Recognition", label="tab:model_benchmark"))
    print(f"[+] Saved LaTeX table to: {tex_path}")

if __name__ == '__main__':
    main()
