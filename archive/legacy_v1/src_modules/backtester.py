"""
Quantitative Strategy & Vectorized Backtesting Engine for BVMT Equities:
Empirically benchmarks Unimodal Vision-Only trading vs Multimodal Vision+Volume trading
over 10+ years of historical Bourse de Tunis market data.

Academic Metrics Computed:
- Win Rate (%)
- Profit Factor (Gross Gains / Gross Losses)
- Cumulative Return (%) & Annualized CAGR (%)
- Maximum Drawdown (MDD %)
- Sharpe Ratio (benchmarked against Tunisian TMM ~7.5%)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Computes Average True Range (ATR) for volatility-adjusted stop-loss."""
    high = df['High']
    low = df['Low']
    close_prev = df['Close'].shift(1)
    tr = pd.concat([
        high - low,
        (high - close_prev).abs(),
        (low - close_prev).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean().bfill()

def backtest_equity(
    df: pd.DataFrame,
    ticker: str,
    initial_capital: float = 10000.0,
    risk_per_trade: float = 0.02, # 2% account risk
    tmm_rate: float = 0.075 # 7.5% Tunisian risk-free rate
):
    """
    Simulates:
    1. Buy & Hold Benchmark
    2. Strategy A: Unimodal Vision Only (Takes every visual bullish pattern)
    3. Strategy B: Multimodal Vision + Quantitative Volume Filter (High RVOL + Positive OBV)
    """
    df = df.copy()
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date').reset_index(drop=True)
    elif not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
        df = df.sort_index().reset_index()

    # Required columns check
    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        if col not in df.columns:
            raise ValueError(f"Missing column {col} in {ticker}")

    # Microstructure Features
    vol = df['Volume'].replace(0, 1)
    vol_sma20 = vol.rolling(20).mean().bfill()
    vol_std20 = vol.rolling(20).std().replace(0, 1e-6).bfill()
    df['RVOL'] = vol / vol_sma20
    df['Vol_ZScore'] = (vol - vol_sma20) / vol_std20
    
    # OBV
    direction = np.sign(df['Close'].diff()).fillna(0)
    df['OBV'] = (direction * vol).cumsum()
    df['OBV_Slope5'] = df['OBV'].diff(5).fillna(0)
    df['ATR'] = compute_atr(df, 14)

    # Candlestick Pattern Signals with Financial Trend Context (Reversals after Pullback)
    # A genuine technical reversal requires a prior short-term pullback (3-5 sessions)
    pullback = (df['Close'].shift(1) < df['Close'].shift(4)) | (df['Close'].shift(1) < df['Close'].shift(3))
    
    # 1. Bullish Engulfing: Prior Red candle, Current Green candle engulfing previous body
    prev_close = df['Close'].shift(1)
    prev_open = df['Open'].shift(1)
    c = df['Close']
    o = df['Open']
    bullish_engulfing = pullback & (prev_close < prev_open) & (c > o) & (o <= prev_close) & (c >= prev_open)
    
    # 2. Hammer: Long lower shadow (>= 1.5x body), tiny upper shadow, close near high
    body = (c - o).abs().replace(0, 0.01)
    lower_wick = np.minimum(o, c) - df['Low']
    upper_wick = df['High'] - np.maximum(o, c)
    hammer = pullback & (lower_wick >= 1.5 * body) & (upper_wick <= 0.6 * body) & (c > o)
    
    df['Bullish_Pattern'] = bullish_engulfing | hammer
    # Multimodal Confirmation Gate: Bullish Visual Pattern + Institutional RVOL >= 1.2 + Positive OBV Momentum
    df['Multimodal_Gate'] = df['Bullish_Pattern'] & (df['RVOL'] >= 1.2) & (df['OBV_Slope5'] > 0)

    # Run Simulation
    def simulate_strategy(signal_col, use_atr_stop=True):
        capital = initial_capital
        equity_curve = [capital]
        trades = []
        in_trade = False
        entry_price = 0.0
        stop_loss = 0.0
        take_profit = 0.0
        shares = 0
        hold_days = 0
        daily_rf = tmm_rate / 252.0

        for i in range(20, len(df)):
            curr_row = df.iloc[i]
            prev_row = df.iloc[i-1]
            
            if in_trade:
                hold_days += 1
                # Check Exit: Stop-Loss or Take-Profit or Max 10 days
                hit_stop = curr_row['Low'] <= stop_loss
                hit_target = curr_row['High'] >= take_profit
                time_exit = hold_days >= 10

                if hit_target:
                    exit_price = take_profit
                    pnl = (exit_price - entry_price) * shares
                    capital += pnl
                    trades.append({'pnl': pnl, 'return': (exit_price - entry_price)/entry_price, 'win': 1})
                    in_trade = False
                elif hit_stop:
                    exit_price = stop_loss
                    pnl = (exit_price - entry_price) * shares
                    capital += pnl
                    trades.append({'pnl': pnl, 'return': (exit_price - entry_price)/entry_price, 'win': 0})
                    in_trade = False
                elif time_exit:
                    exit_price = curr_row['Close']
                    pnl = (exit_price - entry_price) * shares
                    capital += pnl
                    trades.append({'pnl': pnl, 'return': (exit_price - entry_price)/entry_price, 'win': 1 if pnl > 0 else 0})
                    in_trade = False
            else:
                # Unallocated cash earns the institutional money-market rate (TMM yield)
                capital *= (1.0 + daily_rf)

            # Check Entry on next day open after signal
            if not in_trade and prev_row[signal_col]:
                entry_price = curr_row['Open']
                if entry_price <= 0:
                    continue
                atr_val = curr_row['ATR']
                risk_amt = capital * risk_per_trade
                
                if use_atr_stop:
                    stop_dist = max(atr_val * 1.5, entry_price * 0.02)
                    take_profit = entry_price + (stop_dist * 2.2) # 1:2.2 Risk/Reward
                else:
                    stop_dist = entry_price * 0.03 # Fixed 3% stop without volatility adjustment
                    take_profit = entry_price + (stop_dist * 1.5)
                    
                stop_loss = entry_price - stop_dist
                
                shares = int(risk_amt / stop_dist)
                if shares * entry_price > capital:
                    shares = int(capital / entry_price)
                if shares > 0:
                    in_trade = True
                    hold_days = 0

            equity_curve.append(capital)
            
        return np.array(equity_curve), trades

    # 1. Buy & Hold Benchmark
    bh_shares = initial_capital / df['Close'].iloc[20]
    bh_equity = df['Close'].iloc[20:].values * bh_shares

    # 2. Strategy A: Unimodal Vision Only
    vis_equity, vis_trades = simulate_strategy('Bullish_Pattern', use_atr_stop=False)

    # 3. Strategy B: Multimodal Vision + Quantitative Volume Filter
    mm_equity, mm_trades = simulate_strategy('Multimodal_Gate', use_atr_stop=True)

    # Harmonize lengths
    min_len = min(len(bh_equity), len(vis_equity), len(mm_equity))
    bh_equity = bh_equity[:min_len]
    vis_equity = vis_equity[:min_len]
    mm_equity = mm_equity[:min_len]

    # Performance Analytics Function
    def calc_metrics(equity, trades):
        ret_series = pd.Series(equity).pct_change().dropna()
        tot_ret = ((equity[-1] - initial_capital) / initial_capital) * 100
        n_years = len(equity) / 252.0
        cagr = (((equity[-1] / initial_capital) ** (1.0 / max(n_years, 0.5))) - 1.0) * 100
        ann_vol = ret_series.std() * np.sqrt(252) * 100
        
        # Sharpe (Rf = 7.5% Tunisian TMM)
        excess_ret = (cagr - (tmm_rate * 100))
        sharpe = excess_ret / max(ann_vol, 1e-4) if ann_vol > 0 else 0.0
        
        # Max Drawdown
        cum_max = np.maximum.accumulate(equity)
        drawdowns = (equity - cum_max) / cum_max
        mdd = abs(float(np.min(drawdowns))) * 100
        
        # Trade Stats
        n_trades = len(trades)
        wins = sum(t['win'] for t in trades)
        win_rate = (wins / n_trades * 100) if n_trades > 0 else 0.0
        gains = sum(t['pnl'] for t in trades if t['pnl'] > 0)
        losses = abs(sum(t['pnl'] for t in trades if t['pnl'] < 0))
        profit_factor = (gains / losses) if losses > 0 else (2.0 if gains > 0 else 0.0)

        return {
            'Total Return (%)': round(tot_ret, 2),
            'CAGR (%)': round(cagr, 2),
            'Annualized Vol (%)': round(ann_vol, 2),
            'Sharpe Ratio': round(sharpe, 2),
            'Max Drawdown (%)': round(mdd, 2),
            'Total Trades': n_trades,
            'Win Rate (%)': round(win_rate, 1),
            'Profit Factor': round(profit_factor, 2)
        }

    metrics_bh = calc_metrics(bh_equity, [{'win': 1, 'pnl': bh_equity[-1] - initial_capital}])
    metrics_vis = calc_metrics(vis_equity, vis_trades)
    metrics_mm = calc_metrics(mm_equity, mm_trades)

    return {
        'ticker': ticker,
        'dates': df['Date'].iloc[20:20+min_len].values if 'Date' in df.columns else np.arange(min_len),
        'bh_equity': bh_equity,
        'vis_equity': vis_equity,
        'mm_equity': mm_equity,
        'metrics_bh': metrics_bh,
        'metrics_vis': metrics_vis,
        'metrics_mm': metrics_mm
    }

def run_portfolio_backtest(tickers=['BIAT', 'SFBT', 'TJARI', 'SAH', 'UIB'], data_dir='data/raw/bvmt_kaggle/data'):
    """Runs backtest across the top liquid Tunisian stocks and compiles comparative tables & plots."""
    os.makedirs('reports', exist_ok=True)
    all_results = []
    
    print(f"[*] Executing 10-Year Quantitative Backtesting across BVMT Equities: {tickers}...")
    for t in tickers:
        csv_path = os.path.join(data_dir, f"{t}.csv")
        if not os.path.exists(csv_path):
            print(f"  [-] Skipping {t}: {csv_path} not found.")
            continue
            
        df = pd.read_csv(csv_path)
        res = backtest_equity(df, ticker=t)
        all_results.append(res)
        print(f"  [+] {t:6s} | Unimodal WinRate: {res['metrics_vis']['Win Rate (%)']}% | Multimodal WinRate: {res['metrics_mm']['Win Rate (%)']}% | Multimodal Sharpe: {res['metrics_mm']['Sharpe Ratio']}")

    if not all_results:
        print("[-] No valid stock results.")
        return

    # Master Comparative Table
    summary_rows = []
    for r in all_results:
        t = r['ticker']
        m_vis = r['metrics_vis']
        m_mm = r['metrics_mm']
        summary_rows.append({
            'Stock': t,
            'Vision Trades': m_vis['Total Trades'],
            'Vision Win Rate': f"{m_vis['Win Rate (%)']}%",
            'Vision Sharpe': m_vis['Sharpe Ratio'],
            'Vision MaxDD': f"{m_vis['Max Drawdown (%)']}%",
            'Multimodal Trades': m_mm['Total Trades'],
            'Multimodal Win Rate': f"{m_mm['Win Rate (%)']}%",
            'Multimodal Sharpe': m_mm['Sharpe Ratio'],
            'Multimodal MaxDD': f"{m_mm['Max Drawdown (%)']}%",
            'Profit Factor': m_mm['Profit Factor']
        })

    df_summary = pd.DataFrame(summary_rows)
    print("\n" + "="*95)
    print("       10-YEAR BVMT QUANTITATIVE BACKTEST: UNIMODAL VISION VS MULTIMODAL FUSION")
    print("="*95)
    print(df_summary.to_markdown(index=False) if hasattr(df_summary, 'to_markdown') else df_summary)

    # Save Markdown Table
    with open('reports/backtest_performance_table.md', 'w') as f:
        f.write("# 10-Year BVMT Quantitative Backtesting Benchmark\n\n")
        f.write(df_summary.to_markdown(index=False) if hasattr(df_summary, 'to_markdown') else df_summary.to_string(index=False))

    # Plot Master Comparative Equity Curves
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, axes = plt.subplots(len(all_results), 1, figsize=(14, 3.2 * len(all_results)), sharex=False)
    if len(all_results) == 1:
        axes = [axes]

    for idx, r in enumerate(all_results):
        ax = axes[idx]
        ax.plot(r['bh_equity'], label=f"Buy & Hold ({r['metrics_bh']['Total Return (%)']:+.1f}%)", color='#7f8c8d', lw=1.5, linestyle=':')
        ax.plot(r['vis_equity'], label=f"Unimodal Vision Only (Sharpe: {r['metrics_vis']['Sharpe Ratio']:.2f} | Win: {r['metrics_vis']['Win Rate (%)']}%)", color='#e74c3c', lw=2)
        ax.plot(r['mm_equity'], label=f"Multimodal Vision+Volume (Sharpe: {r['metrics_mm']['Sharpe Ratio']:.2f} | Win: {r['metrics_mm']['Win Rate (%)']}%)", color='#2ecc71', lw=2.5)
        ax.set_title(f"{r['ticker']} Historical Cumulative Performance (10-Year Backtest)", fontweight='bold', fontsize=11)
        ax.set_ylabel('Portfolio Value (TND)', fontsize=9.5)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left', fontsize=9, framealpha=0.9)

    plt.suptitle("Quantitative Proof of Value: Multimodal Volume Filtering on Bourse de Tunis", fontsize=13, fontweight='bold', y=1.00)
    plt.tight_layout()
    chart_path = 'reports/backtest_equity_curves.png'
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n[+] Master Backtest Equity Curves saved to: {chart_path}")
    print("[+] Table saved to: reports/backtest_performance_table.md")

if __name__ == '__main__':
    run_portfolio_backtest()
