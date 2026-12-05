"""
Rigorous Audit & Placebo Verification Suite
Implements all 6 skepticism checks:
1. Trivial Baseline (Past 20-day return momentum).
2. Base rate analysis (% Up days vs Majority Class Accuracy).
3. Out-of-sample AUC broken down by calendar year.
4. Placebo tests (Shifted label +40d and 20-day block-shuffled label).
5. Pipeline leakage verification (gap=20, strictly causal features).
6. Complete distribution across ALL 45 liquid stocks.
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, accuracy_score
import warnings
warnings.filterwarnings('ignore')

data_dir = 'data/raw/bvmt_kaggle/data'
files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]

# Filter 45 liquid stocks (>1000 trading sessions and avg volume > 5000)
valid_tickers = []
for f in files:
    df_temp = pd.read_csv(os.path.join(data_dir, f))
    if len(df_temp) >= 1000 and df_temp['Volume'].mean() > 5000:
        valid_tickers.append(f.replace('.csv', ''))

valid_tickers.sort()
print(f"Total Liquid Stocks in Universe: {len(valid_tickers)}")

# Storage for comprehensive reporting
stock_results = []
year_results = []
placebo_shift_aucs = []
placebo_block_aucs = []

feature_names = ['ret_1d', 'ret_5d', 'ret_10d', 'ret_20d', 'sma_10', 'sma_50', 'rvol', 'vol_z', 'dist_52w']

for ticker in valid_tickers:
    fpath = os.path.join(data_dir, f"{ticker}.csv")
    df = pd.read_csv(fpath)
    df['Date_dt'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date_dt']).sort_values('Date_dt').reset_index(drop=True)
    
    c = pd.to_numeric(df['Close'], errors='coerce')
    v = pd.to_numeric(df['Volume'], errors='coerce')
    
    # 5. Strict causal feature engineering (strictly t and past)
    feat_df = pd.DataFrame(index=df.index)
    feat_df['ret_1d'] = c.pct_change(1)
    feat_df['ret_5d'] = c.pct_change(5)
    feat_df['ret_10d'] = c.pct_change(10)
    feat_df['ret_20d'] = c.pct_change(20)  # Key trivial baseline feature
    feat_df['sma_10'] = c.rolling(10, min_periods=10).mean() / c - 1.0
    feat_df['sma_50'] = c.rolling(50, min_periods=50).mean() / c - 1.0
    feat_df['rvol'] = v / (v.rolling(10, min_periods=10).mean() + 1e-6)
    feat_df['vol_z'] = (v - v.rolling(20, min_periods=20).mean()) / (v.rolling(20, min_periods=20).std() + 1e-6)
    feat_df['dist_52w'] = c / c.rolling(250, min_periods=50).max() - 1.0
    
    # Target: 20-day forward return > 0
    fwd_ret_20 = (c.shift(-20) - c) / c
    y_true = (fwd_ret_20 > 0).astype(int)
    
    # Placebo 1: Shift label 40 days into the future (predicting noise 40 days later)
    fwd_ret_placebo = (c.shift(-40) - c.shift(-20)) / c.shift(-20)
    y_placebo_shift = (fwd_ret_placebo > 0).astype(int)
    
    # Placebo 2: Block shuffle labels in 20-day chunks (destroys temporal association with features)
    # Chunking into 20-day blocks and shuffling the blocks
    y_block_shuffled = np.array(y_true.values, copy=True)
    block_size = 20
    n_blocks = len(y_block_shuffled) // block_size
    if n_blocks > 1:
        rng = np.random.RandomState(42)
        block_indices = np.arange(n_blocks)
        shuffled_blocks = rng.permutation(block_indices)
        for i, target_b in enumerate(shuffled_blocks):
            y_block_shuffled[i*block_size : (i+1)*block_size] = y_true.values[target_b*block_size : (target_b+1)*block_size]
            
    dataset = pd.concat([
        df[['Date_dt']].copy(),
        feat_df,
        y_true.rename('y'),
        y_placebo_shift.rename('y_placebo_shift'),
        pd.Series(y_block_shuffled, name='y_block_shuffled')
    ], axis=1).dropna().reset_index(drop=True)
    
    if len(dataset) < 800:
        continue
        
    dataset['Year'] = dataset['Date_dt'].dt.year
    base_rate = dataset['y'].mean()
    naive_majority_acc = max(base_rate, 1.0 - base_rate)
    
    # Strictly causal walk-forward with gap=20
    tscv = TimeSeriesSplit(n_splits=5, gap=20)
    
    model_aucs, model_accs = [], []
    baseline_mom_aucs, baseline_mom_accs = [], []
    stock_placebo_shift_aucs = []
    stock_placebo_block_aucs = []
    
    # For yearly breakdown
    test_predictions = []
    
    for tr_idx, te_idx in tscv.split(dataset):
        tr = dataset.iloc[tr_idx]
        te = dataset.iloc[te_idx].copy()
        
        X_tr = tr[feature_names].values
        y_tr = tr['y'].values
        X_te = te[feature_names].values
        y_te = te['y'].values
        
        # ML Model (HistGradientBoosting, no data scaling needed, strictly fit on train)
        m = HistGradientBoostingClassifier(max_iter=100, max_depth=3, min_samples_leaf=20, l2_regularization=2.0, random_state=42)
        m.fit(X_tr, y_tr)
        te['prob'] = m.predict_proba(X_te)[:, 1]
        te['pred'] = (te['prob'] > 0.5).astype(int)
        
        model_aucs.append(roc_auc_score(y_te, te['prob']))
        model_accs.append(accuracy_score(y_te, te['pred']))
        
        # 1. Trivial Baseline: Past 20-day return (ret_20d)
        mom_score = te['ret_20d'].values
        baseline_mom_aucs.append(roc_auc_score(y_te, mom_score))
        baseline_mom_accs.append(accuracy_score(y_te, (mom_score > 0).astype(int)))
        
        # 4. Placebo Tests
        # (a) Shifted target
        if len(np.unique(te['y_placebo_shift'])) > 1:
            m_shift = HistGradientBoostingClassifier(max_iter=100, max_depth=3, min_samples_leaf=20, random_state=42)
            m_shift.fit(X_tr, tr['y_placebo_shift'].values)
            p_shift = m_shift.predict_proba(X_te)[:, 1]
            stock_placebo_shift_aucs.append(roc_auc_score(te['y_placebo_shift'], p_shift))
            
        # (b) Block shuffled target
        if len(np.unique(te['y_block_shuffled'])) > 1:
            m_block = HistGradientBoostingClassifier(max_iter=100, max_depth=3, min_samples_leaf=20, random_state=42)
            m_block.fit(X_tr, tr['y_block_shuffled'].values)
            p_block = m_block.predict_proba(X_te)[:, 1]
            stock_placebo_block_aucs.append(roc_auc_score(te['y_block_shuffled'], p_block))
            
        test_predictions.append(te)
        
    stock_df_preds = pd.concat(test_predictions, ignore_index=True)
    
    # Store yearly breakdown
    for yr, y_grp in stock_df_preds.groupby('Year'):
        if len(y_grp) >= 30 and len(np.unique(y_grp['y'])) > 1:
            yr_auc = roc_auc_score(y_grp['y'], y_grp['prob'])
            yr_acc = accuracy_score(y_grp['y'], y_grp['pred'])
            yr_base = y_grp['y'].mean()
            year_results.append({'Year': yr, 'Ticker': ticker, 'AUC': yr_auc, 'Acc': yr_acc, 'BaseRate': yr_base})
            
    m_auc = np.mean(model_aucs)
    b_auc = np.mean(baseline_mom_aucs)
    m_acc = np.mean(model_accs)
    b_acc = np.mean(baseline_mom_accs)
    
    stock_results.append({
        'ticker': ticker,
        'sessions': len(dataset),
        'base_rate': base_rate,
        'majority_acc': naive_majority_acc,
        'model_acc': m_acc,
        'baseline_mom_acc': b_acc,
        'model_auc': m_auc,
        'baseline_mom_auc': b_auc,
        'auc_lift_over_mom': m_auc - b_auc
    })
    
    placebo_shift_aucs.extend(stock_placebo_shift_aucs)
    placebo_block_aucs.extend(stock_placebo_block_aucs)

res_df = pd.DataFrame(stock_results)
yr_df = pd.DataFrame(year_results)

# Save results for artifact or deep review
res_df.to_csv('scratch/all_45_stocks_audit_results.csv', index=False)
yr_df.to_csv('scratch/yearly_breakdown_audit.csv', index=False)

print("\n" + "="*80)
print(f"AUDIT SUMMARY ACROSS ALL {len(res_df)} LIQUID STOCKS")
print("="*80)
print(f"Mean Base Rate (% Up Days)       : {res_df['base_rate'].mean():.2%}")
print(f"Naive Majority Class Accuracy   : {res_df['majority_acc'].mean():.2%}")
print(f"Model Mean Accuracy             : {res_df['model_acc'].mean():.2%}")
print(f"Trivial Momentum Mean Accuracy  : {res_df['baseline_mom_acc'].mean():.2%}")
print(f"---")
print(f"Model Mean ROC-AUC              : {res_df['model_auc'].mean():.4f}")
print(f"Trivial Momentum Mean ROC-AUC   : {res_df['baseline_mom_auc'].mean():.4f}")
print(f"Mean AUC Lift (Model - Momentum): {res_df['auc_lift_over_mom'].mean():+.4f}")
print(f"% Stocks where Model beats Mom  : {(res_df['auc_lift_over_mom'] > 0).mean():.2%}")
print(f"---")
print(f"Placebo Test 1 (Shift +40d) AUC : {np.mean(placebo_shift_aucs):.4f}")
print(f"Placebo Test 2 (Block Shuffle)  : {np.mean(placebo_block_aucs):.4f}")

print("\n" + "="*80)
print("DISTRIBUTION OF AUC ACROSS ALL 45 STOCKS:")
print("="*80)
desc = res_df[['model_auc', 'baseline_mom_auc', 'base_rate', 'model_acc']].describe()
print(desc.round(4).to_string())

print("\n" + "="*80)
print("YEAR-BY-YEAR MEAN AUC (REGIME STABILITY CHECK):")
print("="*80)
yr_summary = yr_df.groupby('Year').agg(
    Stocks=('Ticker', 'nunique'),
    Mean_AUC=('AUC', 'mean'),
    Std_AUC=('AUC', 'std'),
    Mean_Acc=('Acc', 'mean'),
    Mean_BaseRate=('BaseRate', 'mean')
).reset_index()
print(yr_summary.to_string(index=False))

print("\n" + "="*80)
print("TOP 10 AND BOTTOM 10 STOCKS BY AUC:")
print("="*80)
sorted_df = res_df.sort_values('model_auc', ascending=False)
print("Top 10 Stocks:")
print(sorted_df[['ticker', 'base_rate', 'model_acc', 'baseline_mom_acc', 'model_auc', 'baseline_mom_auc']].head(10).to_string(index=False))
print("\nBottom 10 Stocks:")
print(sorted_df[['ticker', 'base_rate', 'model_acc', 'baseline_mom_acc', 'model_auc', 'baseline_mom_auc']].tail(10).to_string(index=False))
