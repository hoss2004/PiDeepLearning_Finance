"""Rung 0 (persistence) vs rung 1 (LightGBM on log1p traded value).
Run: python train_value.py  -> paste the metrics table.
"""
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import spearmanr
from config import ROOT, HORIZONS, SEED

(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "outputs").mkdir(exist_ok=True)
FEAT = ["lv_ma5", "lv_ma10", "lv_ma20", "zr5", "zr10", "zr20",
        "vol10", "vol20", "lag1", "lag5"]
df = pd.read_csv(ROOT / "data" / "processed" / "train_frame.csv", parse_dates=["date"])
rows = []
for h in HORIZONS:
    d = df.dropna(subset=FEAT + [f"y{h}"])
    fit, es, cal, te = (d[d.split == s].copy() for s in ("fit", "es", "calib", "test"))
    m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=31,
                          min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
                          random_state=SEED)
    m.fit(fit[FEAT], fit[f"y{h}"], eval_set=[(es[FEAT], es[f"y{h}"])],
          callbacks=[lgb.early_stopping(50, verbose=False)])
    for name, frame in [("calib", cal), ("test", te)]:
        frame["pred_lgbm"] = m.predict(frame[FEAT])
        frame["pred_persist"] = frame["lv_ma20"]      # rung 0
        frame[["date", "ticker", f"y{h}", "pred_lgbm", "pred_persist"]].to_csv(
            ROOT / "outputs" / f"preds_{name}_h{h}.csv", index=False)
    for name, col in [("persistence", "pred_persist"), ("lgbm", "pred_lgbm")]:
        mae = (te[col] - te[f"y{h}"]).abs().mean()
        sp = spearmanr(te[col], te[f"y{h}"]).statistic
        daily = te.groupby("date").apply(
            lambda x: spearmanr(x[col], x[f"y{h}"]).statistic
            if len(x) > 5 and x[col].nunique() > 2 else np.nan).mean()
        rows.append({"h": h, "model": name, "MAE_log": round(mae, 4),
                     "sp_pooled": round(sp, 4), "sp_daily": round(daily, 4)})
    m.booster_.save_model(str(ROOT / "models" / f"lgbm_h{h}.txt"))
    print(f"h={h}: fit={len(fit)} test={len(te)} best_iter={m.best_iteration_}")
print(pd.DataFrame(rows).to_string(index=False))