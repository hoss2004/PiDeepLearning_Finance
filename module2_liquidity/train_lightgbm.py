# train_lightgbm.py
import pandas as pd
import numpy as np
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

Path("outputs").mkdir(exist_ok=True)

print(" Loading Kaggle Data...")
df = pd.read_csv("data/kaggle/ALL_DATA.csv")
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values(['Ticker', 'Date'])

print(f"\n EDA Summary:")
print(f"Date Range: {df['Date'].min().date()} to {df['Date'].max().date()}")
print(f"Total Tickers: {df['Ticker'].nunique()}")

# Calculate basic metrics per ticker for EDA
ticker_stats = df.groupby('Ticker').agg(
    total_volume=('Volume', 'sum'),
    avg_close=('Close', 'mean'),
    trading_days=('Date', 'count')
).reset_index()
ticker_stats['avg_daily_value'] = ticker_stats['total_volume'] * ticker_stats['avg_close'] / ticker_stats['trading_days']

print(f"\n Top 10 Most Liquid Stocks (by avg daily value):")
print(ticker_stats.sort_values('avg_daily_value', ascending=False).head(10)[['Ticker', 'avg_daily_value']].round(0).to_string(index=False))

# --- FEATURE ENGINEERING ---
print("\n Engineering Features...")

# Calculate daily returns and Amihud
df['Return'] = df.groupby('Ticker')['Close'].pct_change()
df['Abs_Return'] = df['Return'].abs()
df['Value'] = df['Volume'] * df['Close']  # Volume (shares) * Price = Traded Value

# Amihud: |Return| / Value. If Value == 0, set to a large penalty (1.0)
df['Amihud'] = np.where(df['Value'] > 0, df['Abs_Return'] / df['Value'], 1.0)
df['Log_Amihud'] = np.log10(df['Amihud'].clip(lower=1e-12))

# Moving averages (rolling windows of 10 and 20 days)
for window in [10, 20]:
    df[f'Vol_MA{window}'] = df.groupby('Ticker')['Volume'].transform(lambda x: x.rolling(window).mean())
    df[f'Vol_Std{window}'] = df.groupby('Ticker')['Volume'].transform(lambda x: x.rolling(window).std())
    df[f'Ret_Std{window}'] = df.groupby('Ticker')['Return'].transform(lambda x: x.rolling(window).std())
    df[f'Amihud_MA{window}'] = df.groupby('Ticker')['Log_Amihud'].transform(lambda x: x.rolling(window).mean())
    
    # Zero volume ratio (Crucial for BVMT thin stocks)
    df[f'Zero_Vol_Ratio{window}'] = df.groupby('Ticker')['Volume'].transform(
        lambda x: (x == 0).rolling(window).mean()
    )

# TARGET: Mean Log Amihud over the NEXT 4 weeks (20 trading days)
# We shift it backwards by 1 to 20 days so today's features predict the future 20 days.
df['Target_Future_Amihud'] = df.groupby('Ticker')['Log_Amihud'].transform(
    lambda x: x.shift(-1).rolling(20).mean()
)

# Drop NaNs created by rolling windows and shifts
features = ['Vol_MA10', 'Vol_MA20', 'Vol_Std20', 'Ret_Std20', 'Amihud_MA10', 'Amihud_MA20', 'Zero_Vol_Ratio10', 'Zero_Vol_Ratio20']
df_model = df.dropna(subset=['Target_Future_Amihud'] + features).copy()

print(f" Feature Engineering Complete. Dataset shape: {df_model.shape}")

# --- WALK-FORWARD SPLIT (Strictly Time-Ordered to prevent look-ahead bias) ---
print("\n Training LightGBM (Walk-Forward)...")
# Train on everything before 2021, Validate on 2021-2022
train = df_model[df_model['Date'] < '2021-01-01']
val = df_model[df_model['Date'] >= '2021-01-01']

X_train, y_train = train[features], train['Target_Future_Amihud']
X_val, y_val = val[features], val['Target_Future_Amihud']

# Train Model
model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, random_state=42, verbosity=-1)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(30)])

# Evaluate
preds = model.predict(X_val)
corr, _ = spearmanr(y_val, preds)
print(f" Validation Rank Correlation (Spearman): {corr:.4f}")

# --- SHAP EXPLAINABILITY ---
print("\n Generating SHAP Explanations...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_val)

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_val, plot_type="bar", show=False)
plt.title("Feature Importance for Next-4-Week Illiquidity (LightGBM + SHAP)")
plt.tight_layout()
plt.savefig("outputs/shap_feature_importance.png")
print(" Saved SHAP plot to outputs/shap_feature_importance.png")