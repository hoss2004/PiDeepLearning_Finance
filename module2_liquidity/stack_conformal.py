"""Stacker (LightGBM meta-learner) + split conformal prediction intervals.
Stacker trained on 2021-H1, conformal calibrated on untouched 2021-H2,
evaluated on 2022 test. Run: python stack_conformal.py
"""
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import spearmanr
from config import ROOT, HORIZONS, SEED

(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "outputs").mkdir(exist_ok=True)

FEAT = ["pred_persist", "pred_lgbm", "pred_chronos"]
rows = []
for h in HORIZONS:
    # Load calib (2021) predictions from all three models
    cal = pd.read_csv(ROOT / "outputs" / f"preds_calib_h{h}.csv", parse_dates=["date"])
    ch = pd.read_csv(ROOT / "outputs" / "chronos_preds.csv", parse_dates=["date"])
    cal = cal.merge(ch[ch.h == h], on=["date", "ticker"], how="left")
    
    # Split calib temporally: 2021-H1 for stacker training, 2021-H2 for conformal calibration
    mid = cal.date.median()
    stack_train = cal[cal.date <= mid].copy()
    conformal_calib = cal[cal.date > mid].copy()
    print(f"h={h}: stack_train={len(stack_train)}, conformal_calib={len(conformal_calib)}, mid={mid.date()}")
    
    # Train stacker (LightGBM meta-learner) on 2021-H1
    m = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=15,
                          min_child_samples=50, random_state=SEED)
    m.fit(stack_train[FEAT], stack_train[f"y{h}"])
    m.booster_.save_model(str(ROOT / "models" / f"stacker_h{h}.txt"))
    
    # Apply stacker to conformal_calib and test
    for split_name, frame in [("conformal_calib", conformal_calib), 
                               ("test", pd.read_csv(ROOT / "outputs" / f"preds_test_h{h}.csv", 
                                                    parse_dates=["date"]).merge(
                                   ch[ch.h == h], on=["date", "ticker"], how="left"))]:
        frame["pred_stack"] = m.predict(frame[FEAT])
        frame["abs_err"] = (frame[f"y{h}"] - frame["pred_stack"]).abs()  # BEFORE to_csv
        frame.to_csv(ROOT / "outputs" / f"preds_{split_name}_h{h}_stacked.csv", index=False)
    
    # Split conformal: q̂ = (n+1)(1-α)/n quantile of |y - pred| on untouched 2021-H2
    conformal_calib = pd.read_csv(ROOT / "outputs" / f"preds_conformal_calib_h{h}_stacked.csv", 
                                   parse_dates=["date"])
    residuals = conformal_calib["abs_err"].values
    n = len(residuals)
    q80 = np.quantile(residuals, min(1.0, (n + 1) * 0.80 / n))
    q90 = np.quantile(residuals, min(1.0, (n + 1) * 0.90 / n))
    print(f"  conformal radii: q80={q80:.3f}, q90={q90:.3f}")
    
    # Apply conformal intervals to test set
    test = pd.read_csv(ROOT / "outputs" / f"preds_test_h{h}_stacked.csv", parse_dates=["date"])
    test["lo80"] = test["pred_stack"] - q80
    test["hi80"] = test["pred_stack"] + q80
    test["lo90"] = test["pred_stack"] - q90
    test["hi90"] = test["pred_stack"] + q90
    test.to_csv(ROOT / "outputs" / f"preds_test_h{h}_stacked.csv", index=False)
    
    # Empirical coverage on test
    cov80 = ((test[f"y{h}"] >= test["lo80"]) & (test[f"y{h}"] <= test["hi80"])).mean()
    cov90 = ((test[f"y{h}"] >= test["lo90"]) & (test[f"y{h}"] <= test["hi90"])).mean()
    
    # Metrics for stacked model
    mae = test["abs_err"].mean()
    sp = spearmanr(test["pred_stack"], test[f"y{h}"]).statistic
    daily = test.groupby("date").apply(
        lambda x: spearmanr(x["pred_stack"], x[f"y{h}"]).statistic
        if len(x) > 5 and x["pred_stack"].nunique() > 2 else np.nan).mean()
    rows.append({"h": h, "model": "stacked", "MAE_log": round(mae, 4),
                 "sp_daily": round(daily, 4), "cov80": round(cov80, 3), "cov90": round(cov90, 3)})
    
    # Chronos-native interval coverage (ablation: does conformal add value?)
    test_ch = test.copy()
    test_ch["ch_lo"] = test_ch["ch_q10"]
    test_ch["ch_hi"] = test_ch["ch_q90"]
    ch_cov80 = ((test_ch[f"y{h}"] >= test_ch["ch_lo"]) & (test_ch[f"y{h}"] <= test_ch["ch_hi"])).mean()
    rows.append({"h": h, "model": "chronos_native", "MAE_log": np.nan,
                 "sp_daily": np.nan, "cov80": round(ch_cov80, 3), "cov90": np.nan})

print("\n=== STACKED + CONFORMAL RESULTS ===")
print(pd.DataFrame(rows).to_string(index=False))