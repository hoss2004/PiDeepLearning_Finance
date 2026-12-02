"""Deterministic, local evaluation; no LLM or network calls.

Target definition: y5 is the arithmetic mean of natural-log daily turnover,
1/5 * sum(log(1 + value_tnd[t+j])) for the next five Kaggle trading sessions
(j=1..5); a zero-turnover session contributes log(1)=0. Thus mae_log is the
mean absolute error in natural-log TND turnover against y5, not a price MAE.
The hurdle event is any trade in those five sessions; conditional value is the
mean log(1+value_tnd) over only traded days in that horizon.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from config import ROOT, SEED

HORIZON = 5
BASE_FEATURES = ["pred_lgbm", "pred_persist", "pred_chronos"]
OUTPUT = ROOT / "outputs" / "v3" / "eval_2026.json"


def future_hurdle_labels(values: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Return any-trade and conditional mean-log-value labels for future rows."""
    trades = np.isfinite(values) & (values > 0)
    log_values = np.full(len(values), np.nan, dtype=float)
    log_values[trades] = np.log1p(values[trades])
    any_trade = np.full(len(values), np.nan, dtype=float)
    conditional = np.full(len(values), np.nan, dtype=float)
    for i in range(max(0, len(values) - horizon)):
        future_trade = trades[i + 1 : i + horizon + 1]
        any_trade[i] = float(future_trade.any())
        if future_trade.any():
            conditional[i] = float(log_values[i + 1 : i + horizon + 1][future_trade].mean())
    return any_trade, conditional


def block_bootstrap_ci(
    date_rates: np.ndarray, block_size: int = 5, n_boot: int = 1000, seed: int = SEED
) -> list[float] | None:
    """Circular moving-block bootstrap CI over date-level coverage rates."""
    rates = np.asarray(date_rates, dtype=float)
    rates = rates[np.isfinite(rates)]
    if not len(rates):
        return None
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(len(rates) / block_size))
    offsets = np.arange(block_size)
    means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        starts = rng.integers(0, len(rates), size=n_blocks)
        indices = ((starts[:, None] + offsets) % len(rates)).ravel()[: len(rates)]
        means[b] = rates[indices].mean()
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def _conditional_rolling(values: np.ndarray, traded: np.ndarray, window: int) -> np.ndarray:
    recent: deque[float] = deque(maxlen=window)
    result = np.full(len(values), np.nan, dtype=float)
    for i, (value, is_traded) in enumerate(zip(values, traded)):
        if is_traded and np.isfinite(value):
            recent.append(float(value))
        if recent:
            result[i] = float(np.mean(recent))
    return result


def _prepare_history(path: Path) -> pd.DataFrame:
    usecols = ["ticker", "date", "value_tnd", "logv", "zero", "lv_ma5", "lv_ma20", "vol20"]
    history = pd.read_csv(path, usecols=usecols, parse_dates=["date"])
    history["ticker"] = history["ticker"].astype(str).str.strip().str.upper()
    history = history.sort_values(["ticker", "date"]).reset_index(drop=True)
    history["traded"] = history["value_tnd"].gt(0)
    if history["value_tnd"].isna().any():
        raise ValueError("Historical value_tnd has missing values; evaluation will not impute them")
    history["ewma_logv"] = history.groupby("ticker", sort=False)["logv"].transform(
        lambda s: s.ewm(span=20, adjust=False, min_periods=1).mean()
    )
    trade_float = history["traded"].astype(float)
    history["p_trade_persistence"] = trade_float
    history["p_trade_mean5"] = trade_float.groupby(history["ticker"], sort=False).transform(
        lambda s: s.rolling(5, min_periods=1).mean()
    )
    history["p_trade_ma20"] = trade_float.groupby(history["ticker"], sort=False).transform(
        lambda s: s.rolling(20, min_periods=1).mean()
    )
    history["p_trade_ewma"] = trade_float.groupby(history["ticker"], sort=False).transform(
        lambda s: s.ewm(span=20, adjust=False, min_periods=1).mean()
    )

    conditional = {
        name: np.full(len(history), np.nan, dtype=float)
        for name in ("cond_persistence", "cond_mean5", "cond_ma20", "cond_ewma")
    }
    for ticker, group in history.groupby("ticker", sort=False):
        indexes = group.index.to_numpy()
        values = group["logv"].to_numpy(dtype=float)
        traded = group["traded"].to_numpy(dtype=bool)
        trade_values = np.where(traded, values, np.nan)
        conditional["cond_persistence"][indexes] = pd.Series(trade_values).ffill().to_numpy()
        conditional["cond_mean5"][indexes] = _conditional_rolling(values, traded, 5)
        conditional["cond_ma20"][indexes] = _conditional_rolling(values, traded, 20)
        conditional["cond_ewma"][indexes] = pd.Series(trade_values).ewm(
            span=20, adjust=False, min_periods=1
        ).mean().to_numpy()
    for column, values in conditional.items():
        history[column] = values

    future_trade = np.full(len(history), np.nan, dtype=float)
    future_conditional = np.full(len(history), np.nan, dtype=float)
    for ticker, group in history.groupby("ticker", sort=False):
        indexes = group.index.to_numpy()
        any_trade, cond_value = future_hurdle_labels(
            group["value_tnd"].to_numpy(dtype=float), HORIZON
        )
        future_trade[indexes] = any_trade
        future_conditional[indexes] = cond_value
    history["future_trade"] = future_trade
    history["future_cond_logv"] = future_conditional
    return history


def _merge_features(predictions: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    predictions = predictions.copy()
    predictions["date"] = pd.to_datetime(predictions["date"])
    predictions["ticker"] = predictions["ticker"].astype(str).str.strip().str.upper()
    keys = ["date", "ticker"]
    columns = keys + [
        "logv", "lv_ma5", "lv_ma20", "ewma_logv", "vol20", "future_trade",
        "future_cond_logv", "p_trade_persistence", "p_trade_mean5",
        "p_trade_ma20", "p_trade_ewma", "cond_persistence", "cond_mean5",
        "cond_ma20", "cond_ewma",
    ]
    merged = predictions.merge(history[columns], on=keys, how="inner", validate="one_to_one")
    if merged.empty:
        raise ValueError("Forecast rows did not match historical ticker/date rows")
    return merged


def _fit_ridge(train: pd.DataFrame, predict: pd.DataFrame) -> tuple[np.ndarray, dict]:
    x_train = train[BASE_FEATURES].to_numpy(dtype=float)
    y_train = train["y5"].to_numpy(dtype=float)
    if not np.isfinite(x_train).all() or not np.isfinite(y_train).all():
        raise ValueError("Stacker training data contains non-finite values")
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale < 1e-8] = 1.0
    x = np.column_stack([np.ones(len(x_train)), (x_train - mean) / scale])
    penalty = np.eye(x.shape[1]) * 10.0
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(x.T @ x + penalty, x.T @ y_train)
    x_predict = predict[BASE_FEATURES].to_numpy(dtype=float)
    if not np.isfinite(x_predict).all():
        raise ValueError("Stacker prediction data contains non-finite values")
    xp = np.column_stack([np.ones(len(x_predict)), (x_predict - mean) / scale])
    return xp @ weights, {"train_rows": len(train), "weights": weights.tolist()}


def _mae(prediction: pd.Series | np.ndarray, target: pd.Series | np.ndarray) -> float | None:
    pred = np.asarray(prediction, dtype=float)
    truth = np.asarray(target, dtype=float)
    valid = np.isfinite(pred) & np.isfinite(truth)
    return float(np.mean(np.abs(pred[valid] - truth[valid]))) if valid.any() else None


def _hurdle_metrics(frame: pd.DataFrame, p_col: str, conditional_col: str) -> dict:
    prob = frame[p_col].to_numpy(dtype=float)
    event = frame["future_trade"].to_numpy(dtype=float)
    valid = np.isfinite(prob) & np.isfinite(event)
    if valid.any():
        clipped = np.clip(prob[valid], 1e-6, 1 - 1e-6)
        truth = event[valid]
        brier = float(np.mean((clipped - truth) ** 2))
        log_loss = float(-np.mean(truth * np.log(clipped) + (1 - truth) * np.log(1 - clipped)))
    else:
        brier = log_loss = None
    return {
        "brier": brier,
        "log_loss": log_loss,
        "n_probability": int(valid.sum()),
        "conditional_mae_log": _mae(
            frame.loc[frame["future_trade"] == 1, conditional_col],
            frame.loc[frame["future_trade"] == 1, "future_cond_logv"],
        ),
        "n_traded_horizons": int((frame["future_trade"] == 1).sum()),
    }


def _date_gap(calendar: list[pd.Timestamp], left: pd.Timestamp, right: pd.Timestamp) -> int:
    between = [date for date in calendar if left < date < right]
    return len(between)


def _rolling_conformal(
    calib: pd.DataFrame, test: pd.DataFrame, prediction_col: str
) -> tuple[pd.DataFrame, dict]:
    calendar = sorted(pd.to_datetime(pd.concat([calib["date"], test["date"]]).unique()))
    index = {date: i for i, date in enumerate(calendar)}
    out = test.copy()
    out["q80"] = np.nan
    out["regime"] = "unavailable"
    out["calibration_n"] = 0
    calibration_dates = sorted(pd.to_datetime(calib["date"].unique()))
    for test_date, test_rows in out.groupby("date", sort=True):
        eligible_dates = [
            d for d in calibration_dates
            if index[pd.Timestamp(d)] <= index[pd.Timestamp(test_date)] - HORIZON - 1
        ][-60:]
        if not eligible_dates:
            continue
        eligible = calib[calib["date"].isin(eligible_dates)]
        threshold = float(eligible["vol20"].median())
        high = eligible[eligible["vol20"] >= threshold]
        low = eligible[eligible["vol20"] < threshold]
        q_by_regime = {}
        n_by_regime = {}
        for name, same in (("high_volatility", high), ("low_volatility", low)):
            source = same if len(same) >= 20 else eligible
            errors = np.abs(source["y5"].to_numpy(dtype=float) - source[prediction_col].to_numpy(dtype=float))
            n = len(errors)
            q_by_regime[name] = float(
                np.quantile(errors, min(1.0, np.ceil((n + 1) * 0.80) / n), method="higher")
            )
            n_by_regime[name] = n
        loc = test_rows.index
        high_mask = test_rows["vol20"].ge(threshold)
        out.loc[loc, "regime"] = np.where(high_mask, "high_volatility", "low_volatility")
        out.loc[loc, "q80"] = np.where(
            high_mask, q_by_regime["high_volatility"], q_by_regime["low_volatility"]
        )
        out.loc[loc, "calibration_n"] = np.where(
            high_mask, n_by_regime["high_volatility"], n_by_regime["low_volatility"]
        )
    out["covered80"] = (
        (out["y5"] >= out[prediction_col] - out["q80"])
        & (out["y5"] <= out[prediction_col] + out["q80"])
    )
    by_date = out.groupby("date")["covered80"].mean()
    cov = float(out["covered80"].mean()) if len(out) else None
    return out, {
        "method": "rolling split-conformal, 80% target, high/low trailing-volatility regimes",
        "calibration_window_dates": 60,
        "minimum_regime_calibration_rows": 20,
        "coverage": cov,
        "date_block_bootstrap_95ci": block_bootstrap_ci(by_date.to_numpy(), block_size=5),
        "bootstrap_block_days": 5,
        "bootstrap_seed": SEED,
    }


def run_evaluation() -> dict:
    history_path = ROOT / "data" / "processed" / "train_frame.csv"
    base_cal_path = ROOT / "outputs" / "preds_calib_h5.csv"
    chronos_path = ROOT / "outputs" / "chronos_preds.csv"
    test_path = ROOT / "outputs" / "preds_test_h5_stacked.csv"
    for path in (history_path, base_cal_path, chronos_path, test_path):
        if not path.exists():
            raise FileNotFoundError(f"Required local evaluation input missing: {path}")

    history = _prepare_history(history_path)
    base_cal = pd.read_csv(base_cal_path, parse_dates=["date"])
    chronos = pd.read_csv(chronos_path, parse_dates=["date"])
    chronos = chronos[chronos["h"] == HORIZON][["date", "ticker", "pred_chronos"]]
    base_cal = base_cal.merge(chronos, on=["date", "ticker"], how="inner", validate="one_to_one")
    test = pd.read_csv(test_path, parse_dates=["date"])
    base_cal["ticker"] = base_cal["ticker"].astype(str).str.upper()
    test["ticker"] = test["ticker"].astype(str).str.upper()

    cal_dates = sorted(pd.to_datetime(base_cal["date"].unique()))
    if len(cal_dates) < 3 * HORIZON + 20:
        raise ValueError("Insufficient calibration dates for train/calib/test with embargo")
    midpoint = len(cal_dates) // 2
    train_dates = cal_dates[: midpoint - HORIZON]
    calib_dates = cal_dates[midpoint + HORIZON : -HORIZON]
    train = base_cal[base_cal["date"].isin(train_dates)].copy()
    calib = base_cal[base_cal["date"].isin(calib_dates)].copy()
    test_dates = sorted(pd.to_datetime(test["date"].unique()))
    test = test[test["date"].isin(test_dates)].copy()

    # Confirm label-window separation against the full Kaggle trading calendar.
    calendar = sorted(pd.to_datetime(history["date"].unique()))
    train_end, calib_start = max(train_dates), min(calib_dates)
    calib_end, test_start = max(calib_dates), min(test_dates)
    gap_train_calib = _date_gap(calendar, train_end, calib_start)
    gap_calib_test = _date_gap(calendar, calib_end, test_start)
    if gap_train_calib < HORIZON or gap_calib_test < HORIZON:
        raise ValueError(
            f"Embargo is shorter than H={HORIZON} sessions: "
            f"train/calib={gap_train_calib}, calib/test={gap_calib_test}"
        )

    train["date"] = pd.to_datetime(train["date"])
    calib["date"] = pd.to_datetime(calib["date"])
    test["date"] = pd.to_datetime(test["date"])
    stack_prediction, stack_meta = _fit_ridge(train, pd.concat([calib, test], ignore_index=True))
    predictions = pd.concat([calib, test], ignore_index=True).copy()
    predictions["pred_strict_stack"] = stack_prediction
    calib_scored = predictions[predictions["date"].isin(calib_dates)].copy()
    test_scored = predictions[predictions["date"].isin(test_dates)].copy()

    calib_scored = _merge_features(calib_scored, history)
    test_scored = _merge_features(test_scored, history)
    baseline_predictions = {
        "persistence": ("logv", "p_trade_persistence", "cond_persistence"),
        "mean_last_5": ("lv_ma5", "p_trade_mean5", "cond_mean5"),
        "MA20": ("lv_ma20", "p_trade_ma20", "cond_ma20"),
        "EWMA": ("ewma_logv", "p_trade_ewma", "cond_ewma"),
    }

    model_metrics = []
    for name, (value_col, p_col, cond_col) in baseline_predictions.items():
        model_metrics.append(
            {
                "model": name,
                "mae_log": _mae(test_scored[value_col], test_scored["y5"]),
                "n_test": int(test_scored[value_col].notna().sum()),
                "hurdle": _hurdle_metrics(test_scored, p_col, cond_col),
            }
        )
    model_metrics.append(
        {
            "model": "kaggle_stacker",
            "implementation": "ridge meta-stack over archived LightGBM, persistence and Chronos forecasts",
            "mae_log": _mae(test_scored["pred_strict_stack"], test_scored["y5"]),
            "n_test": int(test_scored["pred_strict_stack"].notna().sum()),
            "hurdle": {
                "status": "not_available",
                "reason": "The stored regression forecasts do not provide P(trade) or conditional-value forecasts.",
            },
        }
    )

    test_scored["pred_strict_stack"] = test_scored["pred_strict_stack"]
    conformal_rows, conformal = _rolling_conformal(
        calib_scored, test_scored, "pred_strict_stack"
    )
    conformal["n_test_rows"] = len(conformal_rows)

    legacy_ablation_path = ROOT / "outputs" / "multimodal_ablation.json"
    legacy_ablation = (
        json.loads(legacy_ablation_path.read_text(encoding="utf-8"))
        if legacy_ablation_path.exists()
        else {}
    )
    legacy_metrics = {
        row.get("model"): row
        for row in legacy_ablation.get("metrics", [])
        if isinstance(row, dict) and row.get("model")
    }
    legacy_stack = legacy_metrics.get("kaggle_stacker", {}).get("mae_log")
    legacy_fused = legacy_metrics.get("multimodal_fused", {}).get("mae_log")
    fusion_legacy_conclusion = None
    if legacy_stack is not None and legacy_fused is not None:
        fusion_legacy_conclusion = (
            "Legacy multimodal_fused did not beat kaggle_stacker."
            if legacy_fused >= legacy_stack
            else "Legacy multimodal_fused beat kaggle_stacker; result is not validated by this strict evaluation."
        )

    panel_path = ROOT / "data" / "processed" / "v3" / "daily_panel.csv"
    panel = pd.read_csv(panel_path) if panel_path.exists() else pd.DataFrame()
    verified_dates = int(panel.loc[panel.get("row_verified", pd.Series(dtype=bool)).eq(True), "date"].nunique()) if len(panel) else 0
    ctx_cols = legacy_ablation.get("ctx_features_used", [])
    page2_cols = [c for c in ctx_cols if c.startswith("mkt_")]
    flows = [c for c in ctx_cols if "opcvm" in c.lower() or "foreign" in c.lower()]
    chart = [c for c in ctx_cols if "chart" in c.lower() or "vlm" in c.lower()]
    current_fusion_status = (
        "not_trained_insufficient_verified_dates"
        if verified_dates < 3 * HORIZON
        else "not_run"
    )

    return {
        "evaluation": "historical Kaggle H=5 reference; separate 2026 v3-data sufficiency check",
        "target": {
            "name": "y5",
            "definition": "mean(log(1 + value_tnd)) over the next 5 trading sessions; zero-turnover days contribute 0",
            "mae_log": "mean absolute error in natural-log TND turnover against y5",
            "hurdle_event": "at least one traded day in the next 5 trading sessions",
            "conditional_target": "mean(log(1 + value_tnd)) over only traded days in the next 5 sessions",
        },
        "protocol": {
            "horizon_sessions": HORIZON,
            "train_end": str(pd.Timestamp(train_end).date()),
            "calib_start": str(pd.Timestamp(calib_start).date()),
            "calib_end": str(pd.Timestamp(calib_end).date()),
            "test_start": str(pd.Timestamp(test_start).date()),
            "train_to_calib_embargo_sessions": gap_train_calib,
            "calib_to_test_embargo_sessions": gap_calib_test,
            "embargo_minimum_sessions": HORIZON,
            "test_tuning": False,
            "fixed_seed": SEED,
            "stacker_fit": stack_meta,
        },
        "models": model_metrics + [
            {
                "model": "ts_adapter",
                "status": "not_evaluated",
                "reason": "No row-level predictions are available for the strict time-ordered split.",
            },
            {
                "model": "multimodal_fused",
                "status": current_fusion_status,
                "reason": f"Only {verified_dates} gate-passing dates with row_verified observations are available; insufficient for an embargoed H=5 train/calib/test evaluation.",
                "hurdle": "not_evaluated",
            },
        ],
        "hurdle_evaluation": "P(trade) uses past-only trade rates; conditional value is scored only when the future horizon contains a trade.",
        "conformal": conformal,
        "ablation": {
            "page2_numeric_aggregates_used_in_legacy_run": page2_cols,
            "investor_flows_used": flows,
            "vlm_chart_features_used": chart,
            "conclusion": (
                "Only page-2 numeric aggregates were used; no investor-flow or VLM chart ablation is available, "
                "so no multimodal gain can be claimed."
            ),
        },
        "legacy_multimodal_snapshot": {
            "metrics": list(legacy_metrics.values()),
            "fusion_conclusion": fusion_legacy_conclusion,
            "valid_for_strict_comparison": False,
            "reason": "Archived ablation did not train the fused model only on row_verified rows or apply the requested embargo.",
        },
        "current_2026_data": {
            "gate_passing_dates": int(panel["date"].nunique()) if len(panel) else 0,
            "row_verified_dates": verified_dates,
            "fused_model_trained_only_on_row_verified": False,
            "reason": "Current v3 panel is too short for a leakage-safe five-session 2026 evaluation.",
        },
    }


def main() -> None:
    result = run_evaluation()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"wrote {OUTPUT}; strict Kaggle test rows="
        f"{next(m['n_test'] for m in result['models'] if m['model'] == 'kaggle_stacker')}; "
        f"2026 fusion={result['current_2026_data']['reason']}"
    )


if __name__ == "__main__":
    main()
