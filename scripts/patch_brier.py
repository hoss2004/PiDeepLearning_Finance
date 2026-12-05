with open("scripts/generate_nb05.py", "r", encoding="utf-8") as f:
    text = f.read()

old_fn = """def eval_and_record(name, pv, pd_prob):
    r2 = float(r2_score(yv_test, pv))
    rmse = float(np.sqrt(mean_squared_error(yv_test, pv)))
    auc = float(roc_auc_score(yd_test, pd_prob)) if len(np.unique(yd_test)) > 1 else 0.5
    brier = float(brier_score_loss(yd_test, pd_prob))"""

new_fn = """def eval_and_record(name, pv, pd_prob):
    r2 = float(r2_score(yv_test, pv))
    rmse = float(np.sqrt(mean_squared_error(yv_test, pv)))
    pd_prob_clipped = np.clip(pd_prob, 0.0, 1.0)
    auc = float(roc_auc_score(yd_test, pd_prob_clipped)) if len(np.unique(yd_test)) > 1 else 0.5
    brier = float(brier_score_loss(yd_test, pd_prob_clipped))"""

assert old_fn in text, "old_fn not found!"
text = text.replace(old_fn, new_fn)

text = text.replace("brier_val = float(brier_score_loss(yd_val, prob_val))",
                    "brier_val = float(brier_score_loss(yd_val, np.clip(prob_val, 0.0, 1.0)))")
text = text.replace('brier_score_loss(val_df["y_dd"], prob_anc)',
                    'brier_score_loss(val_df["y_dd"], np.clip(prob_anc, 0.0, 1.0))')
text = text.replace('brier_score_loss(test_df["y_dd"], grn_prob)',
                    'brier_score_loss(test_df["y_dd"], np.clip(grn_prob, 0.0, 1.0))')
text = text.replace('brier_score_loss(test_df["y_dd"], prob_ca)',
                    'brier_score_loss(test_df["y_dd"], np.clip(prob_ca, 0.0, 1.0))')

with open("scripts/generate_nb05.py", "w", encoding="utf-8") as f:
    f.write(text)

print("Fixed brier probability clipping in generate_nb05.py successfully.")
