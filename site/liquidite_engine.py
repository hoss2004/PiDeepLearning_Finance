"""Deterministic BVMT exit-risk calculations for InvestIQ Module 2."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "liquidite_data"
SEED = 7
N_SAMPLES = 2000
HORIZONS = (1, 5, 10)
Z = 1.65


class LiquiditeDataError(RuntimeError):
    """Raised when the model's local data bundle is unavailable or invalid."""


def sample_value(pred_log1p: float, residuals: np.ndarray, n: int = N_SAMPLES, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    eps = rng.choice(residuals, size=n)
    return np.expm1(pred_log1p + eps).clip(min=0.0)


def exit_card(
    order_tnd: float,
    daily_value_samples: np.ndarray,
    sigma_d: float,
    amihud_hat: float,
    participation_cap: float,
    freq: float,
) -> dict[str, Any]:
    with np.errstate(divide="ignore", invalid="ignore"):
        observed_sessions = np.ceil(order_tnd / (participation_cap * daily_value_samples))
        sessions = np.ceil(observed_sessions / max(freq, 1e-6))
    sessions = np.where(np.isfinite(sessions), sessions, np.inf)

    def quantile(q: float) -> float:
        ordered = np.sort(sessions)
        position = (len(ordered) - 1) * q
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return float(ordered[lower])
        low_value, high_value = ordered[lower], ordered[upper]
        if not np.isfinite(low_value) or not np.isfinite(high_value):
            return float("inf")
        return float(low_value + (position - lower) * (high_value - low_value))

    p50, p90 = quantile(0.5), quantile(0.9)
    return {
        "sessions_p50": int(p50) if np.isfinite(p50) else None,
        "sessions_p90": int(p90) if np.isfinite(p90) else None,
        "p_trapped_pct": float(np.mean(np.isinf(sessions)) * 100),
        "p_exit": {str(h): float(np.mean(sessions <= h) * 100) for h in HORIZONS},
        "impact_tnd": float(amihud_hat * order_tnd) if np.isfinite(amihud_hat) else None,
        "horizon_risk_tnd": (
            float(Z * sigma_d * np.sqrt(p50) * order_tnd) if np.isfinite(p50) else None
        ),
    }


class LiquiditeEngine:
    """Loads the bundled model outputs and computes exitability without an LLM."""

    def __init__(self) -> None:
        payload_path = DATA_DIR / "panel_exit_2026_fused.json"
        required = (
            payload_path,
            DATA_DIR / "panel_equities.csv",
            DATA_DIR / "master_stocks.csv",
            DATA_DIR / "daily_context.csv",
        )
        missing = [path.name for path in required if not path.is_file()]
        if missing:
            raise LiquiditeDataError(
                "Fichiers du module de liquidité manquants : " + ", ".join(missing)
            )

        try:
            self.payload = json.loads(payload_path.read_text(encoding="utf-8"))
            self.meta: dict[str, dict[str, Any]] = self.payload["meta"]
            self.residuals = np.asarray(self.payload["residuals"], dtype=float)
            self.master = pd.read_csv(DATA_DIR / "master_stocks.csv", dtype=str).fillna("")
            self.panel = pd.read_csv(DATA_DIR / "panel_equities.csv", parse_dates=["date"])
            self.context = pd.read_csv(DATA_DIR / "daily_context.csv", dtype={"date": str})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise LiquiditeDataError("Le jeu de données du module de liquidité est invalide.") from exc

        if not self.meta or self.residuals.size == 0:
            raise LiquiditeDataError("Le modèle de liquidité ne contient pas de prédictions utilisables.")
        expected = {"isin", "mnemo", "name", "sector"}
        if not expected.issubset(self.master.columns):
            raise LiquiditeDataError("La table de correspondance des actions est incomplète.")

        self.meta = {str(ticker).strip().upper(): row for ticker, row in self.meta.items()}
        self.by_isin: dict[str, dict[str, str]] = {}
        self.by_ticker: dict[str, dict[str, str]] = {}
        for row in self.master.to_dict("records"):
            ticker = row["mnemo"].strip().upper()
            instrument = {
                "isin": row["isin"].strip().upper(),
                "ticker": ticker,
                "name": row["name"].strip() or ticker,
                "sector": row["sector"].strip() or "—",
            }
            if instrument["isin"] and ticker:
                self.by_isin[instrument["isin"]] = instrument
                self.by_ticker[ticker] = instrument

    @property
    def as_of_date(self) -> str:
        return str(self.payload["date"])

    def market_context(self) -> dict[str, Any]:
        rows = self.context[self.context["date"].astype(str) == self.as_of_date]
        if rows.empty:
            return {"date": self.as_of_date}

        row = rows.iloc[-1]

        def percent(key: str) -> float | None:
            value = pd.to_numeric(row.get(key), errors="coerce")
            return round(float(value) * 100, 1) if pd.notna(value) else None

        regime = row.get("liquidity_regime")
        return {
            "date": self.as_of_date,
            "liquidity_regime": str(regime) if pd.notna(regime) and str(regime).strip() else None,
            "zero_trade_share_pct": percent("mkt_zero_trade_share"),
            "top5_turnover_share_pct": percent("mkt_top5_share"),
        }

    def universe(self) -> dict[str, Any]:
        actions = []
        for instrument in self.by_isin.values():
            actions.append({**instrument, "scored": instrument["ticker"] in self.meta})
        actions.sort(key=lambda action: action["name"].casefold())
        return {
            "as_of_date": self.as_of_date,
            "scored_count": len(self.meta),
            "equity_count": len(actions),
            "actions": actions,
            "market_context": self.market_context(),
        }

    def analyze(self, holdings: dict[str, float], participation_cap: float) -> dict[str, Any]:
        cards: dict[str, dict[str, Any]] = {}
        for ticker, amount in holdings.items():
            meta = self.meta[ticker]
            amihud = meta["amihud20"] if meta["amihud20"] is not None else float("nan")
            values = sample_value(float(meta["pred"]), self.residuals)
            raw = exit_card(
                amount,
                values,
                float(meta["vol20"]),
                float(amihud),
                participation_cap,
                float(meta["freq"]),
            )

            instrument = self.by_ticker.get(ticker, {})
            panel_rows = self.panel[self.panel["ticker"].astype(str).str.upper() == ticker]
            recent_median = None
            if not panel_rows.empty:
                recent_values = pd.to_numeric(
                    panel_rows.sort_values("date")["value_tnd"].tail(5), errors="coerce"
                ).dropna()
                if not recent_values.empty:
                    recent_median = round(float(recent_values.median()), 2)

            cards[ticker] = {
                "ticker": ticker,
                "name": instrument.get("name", ticker),
                "sector": instrument.get("sector", "—"),
                "order_tnd": round(amount, 2),
                "forecast_daily_value_tnd": round(float(np.expm1(float(meta["pred"]))), 2),
                "recent_5obs_median_value_tnd": recent_median,
                "freq": round(float(meta["freq"]), 3),
                "suspect": bool(meta["suspect"]),
                **raw,
            }

        total = sum(holdings.values())
        ladder_pct = {
            str(horizon): round(
                sum(amount * cards[ticker]["p_exit"][str(horizon)] for ticker, amount in holdings.items())
                / total,
                2,
            )
            for horizon in HORIZONS
        }
        positions = sorted(
            cards.values(),
            key=lambda row: (
                row["sessions_p90"] is None,
                row["sessions_p90"] if row["sessions_p90"] is not None else math.inf,
            ),
            reverse=True,
        )
        bottleneck = positions[0] if positions else None
        return {
            "as_of_date": self.as_of_date,
            "participation_cap": participation_cap,
            "total_tnd": round(total, 2),
            "ladder_pct": ladder_pct,
            "trapped_beyond_10_pct": round(100 - ladder_pct["10"], 2),
            "bottleneck": bottleneck,
            "positions": positions,
            "market_context": self.market_context(),
        }
