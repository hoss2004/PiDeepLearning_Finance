"""Chronos-Bolt zero-shot on log1p(value), every calib+test origin.
Appends a third model to the preds_* contract. Run: python run_chronos.py
API verified against chronos-forecasting 2.3.2: predict_quantiles(inputs=...).
"""
import json
import numpy as np, pandas as pd, torch
import chronos
from chronos import ChronosBoltPipeline
from scipy.stats import spearmanr
from config import ROOT, HORIZONS, SEED

torch.manual_seed(SEED)
df = pd.read_csv(ROOT / "data" / "processed" / "train_frame.csv", parse_dates=["date"])
pipe = ChronosBoltPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cpu")
versions = {"chronos": getattr(chronos, "__version__", "?"), "torch": torch.__version__}
(ROOT / "outputs").mkdir(exist_ok=True)
(ROOT / "outputs" / "versions.json").write_text(json.dumps(versions, indent=2))
print("versions:", versions)

series = {t: g.sort_values("date").logv.to_numpy() for t, g in df.groupby("ticker")}
pos = {t: {d: i for i, d in enumerate(g.sort_values("date").date)}
       for t, g in df.groupby("ticker")}

rows = []
for split in ("calib", "test"):
    orig = df[df.split == split][["date", "ticker"]].drop_duplicates()
    ctxs, keys = [], []
    for row in orig.itertuples(index=False):
        t, d = row.ticker, row.date          # named access: order-proof
        i = pos[t][d]
        ctxs.append(torch.tensor(series[t][max(0, i - 512):i], dtype=torch.float32))
        keys.append((t, d))
    for b in range(0, len(ctxs), 256):
        q, _mean = pipe.predict_quantiles(
            inputs=ctxs[b:b + 256], prediction_length=max(HORIZONS),
            quantile_levels=[0.1, 0.5, 0.9])
        q = q.numpy()                        # [batch, H, 3]
        for j, (t, d) in enumerate(keys[b:b + 256]):
            path = q[j]
            for h in HORIZONS:
                rows.append({"date": d, "ticker": t, "h": h,
                             "pred_chronos": float(path[:h, 1].mean()),
                             "ch_q10": float(path[:h, 0].mean()),
                             "ch_q90": float(path[:h, 2].mean())})
        print(split, "batch", b // 256 + 1, "/", (len(ctxs) + 255) // 256, flush=True)
ch = pd.DataFrame(rows)
ch.to_csv(ROOT / "outputs" / "chronos_preds.csv", index=False)

out = []
for h in HORIZONS:
    te = pd.read_csv(ROOT / "outputs" / f"preds_test_h{h}.csv", parse_dates=["date"])
    te = te.merge(ch[ch.h == h], on=["date", "ticker"], how="left")
    for name, col in [("persistence", "pred_persist"), ("lgbm", "pred_lgbm"),
                      ("chronos", "pred_chronos")]:
        mae = (te[col] - te[f"y{h}"]).abs().mean()
        daily = te.groupby("date").apply(
            lambda x: spearmanr(x[col], x[f"y{h}"]).statistic
            if len(x) > 5 and x[col].nunique() > 2 else np.nan).mean()
        out.append({"h": h, "model": name, "MAE_log": round(mae, 4),
                    "sp_daily": round(daily, 4)})
print(pd.DataFrame(out).to_string(index=False))