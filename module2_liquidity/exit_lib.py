"""Deterministic exit-risk math shared by infer_2026.py and cli_ladder.py."""
import numpy as np

def sample_value(pred_log1p, residuals, n=2000, seed=7):
    rng = np.random.default_rng(seed)
    eps = rng.choice(residuals, size=n)
    return np.expm1(pred_log1p + eps).clip(min=0.0)

def exit_card(X, v, sigma_d, amihud_hat, cap=0.15, z=1.65, freq=1.0):
    """v: bootstrap value samples on OBSERVED trading days.
    freq: share of the last 20 sessions the stock actually traded.
    sessions = integer CALENDAR sessions = ceil(ceil(X/(cap*v)) / freq)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        s_obs = np.ceil(X / (cap * v))
        s = np.ceil(s_obs / max(freq, 1e-6))
    s = np.where(np.isfinite(s), s, np.inf)
    p50, p90 = np.quantile(s, [0.5, 0.9])
    return {
        "sessions_p50": None if not np.isfinite(p50) else int(p50),
        "sessions_p90": None if not np.isfinite(p90) else int(p90),
        "p_trapped": float(np.mean(np.isinf(s))),
        "impact_tnd": float(amihud_hat * X) if np.isfinite(amihud_hat) else None,
        "horizon_risk_tnd": float(z * sigma_d * np.sqrt(p50) * X) if np.isfinite(p50) else None,
        "p_exit_by": {str(h): float(np.mean(s <= h)) for h in (1, 5, 10)},
    }

def ladder(holdings, cards):
    total = sum(holdings.values()) or 1.0
    return {h: sum(v * cards[t]["p_exit_by"][str(h)] for t, v in holdings.items() if t in cards) / total
            for h in (1, 5, 10)}