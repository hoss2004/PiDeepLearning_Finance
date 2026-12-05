"""Fact-grounded Liquidity Risk Analyst (InvestIQ Module 2).

Python computes all four risk/context facts before one memo-generation request;
the model cannot select or invoke tools. Numeric grounding is checked locally.

Usage:
  python llm_analyst.py --portfolio-json portfolio.json
  python llm_analyst.py --holdings "SFBT:10000,BNA:5000,BIAT:5000,ATB:3000"
  python llm_analyst.py --batch-demo   # generates memos for outputs/analyst_memos.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import CAP, ROOT, SEED
from .exit_lib import exit_card, ladder, sample_value
from .llm_client import CallBudget, generate_text

OUT = ROOT / "outputs"
OUT_V3 = OUT / "v3"
FUSED_PAYLOAD = ROOT / "panel_exit_2026_fused.json"
BASE_PAYLOAD = ROOT / "panel_exit_2026.json"
PANEL_EQ = ROOT / "panel_equities.csv"
DAILY_CTX = ROOT / "daily_context.csv"
CTX_DIR = ROOT / "context"

_NUM_RE = re.compile(r"(?<![A-Za-z\d.])\d+(?:\.\d+)?")

SYSTEM_PROMPT = """Tu es analyste du risque de liquidité de la BVMT.
Écris en français un commentaire professionnel de quelques phrases à partir des
seuls faits fournis. Décris les principaux facteurs de liquidité, distingue le délai
de sortie du risque d'horizon et de l'impact, puis relie-les au contexte du marché.
N'invente aucun fait et ne suggère aucune action de portefeuille, notamment acheter,
vendre ou diversifier.
Évite les termes techniques comme p50, p90, médiane, percentile, Amihud et bootstrap;
le rapport les traduit déjà en explications simples.

Le rapport ajoute séparément les chiffres calculés et vérifiés. Dans ton commentaire,
n'écris aucun chiffre, pourcentage, montant, date ou délai précis; cite les actions
par leur ticker uniquement. Ne mentionne pas les statistiques internes de
calibration ou de validation. N'ajoute ni titre ni liste numérotée."""


class RiskDataStore:
    """Lazy loader for Layer 2 & Layer 3 scored artifacts."""

    def __init__(self) -> None:
        payload_path = FUSED_PAYLOAD if FUSED_PAYLOAD.exists() else BASE_PAYLOAD
        self.payload_path = payload_path
        self.payload = json.loads(payload_path.read_text(encoding="utf-8"))
        self.residuals = np.array(self.payload["residuals"], dtype=float)
        self.meta: dict[str, dict[str, Any]] = self.payload["meta"]
        self.panel = pd.read_csv(PANEL_EQ, parse_dates=["date"]) if PANEL_EQ.exists() else pd.DataFrame()
        self.ctx_df = pd.read_csv(DAILY_CTX) if DAILY_CTX.exists() else pd.DataFrame()

    def get_exit_card(self, ticker: str, order_tnd: float, participation_cap: float = CAP) -> dict[str, Any]:
        """Compute conformal exit-risk card for one ticker and order size in TND."""
        t = ticker.strip().upper()
        if t not in self.meta:
            return {"error": f"Ticker '{t}' not found in scored universe ({len(self.meta)} tickers)."}
        m = self.meta[t]
        amihud = m["amihud20"] if m["amihud20"] is not None else float("nan")
        v_samples = sample_value(m["pred"], self.residuals, seed=SEED)
        card = exit_card(float(order_tnd), v_samples, m["vol20"], amihud, cap=float(participation_cap), freq=m["freq"])
        obs_med = None
        sector = None
        if len(self.panel):
            sub = self.panel[self.panel.ticker == t].sort_values("date")
            if len(sub):
                obs_med = round(float(sub.value_tnd.tail(5).median()), 2)
                secs = sub.sector.dropna()
                sector = str(secs.iloc[-1]) if len(secs) else None
        return {
            "ticker": t,
            "sector": sector,
            "order_tnd": float(order_tnd),
            "participation_cap": float(participation_cap),
            "forecast_daily_value_tnd": round(float(np.expm1(m["pred"])), 2),
            "recent_5obs_median_value_tnd": obs_med,
            "freq": round(float(m["freq"]), 3),
            "vol20": round(float(m["vol20"]), 5),
            "amihud20": None if m["amihud20"] is None else round(float(m["amihud20"]), 8),
            "suspect": bool(m["suspect"]),
            "sessions_p50": card["sessions_p50"],
            "sessions_p90": card["sessions_p90"],
            "p_trapped_pct": round(card["p_trapped"] * 100.0, 2),
            "p_exit_1_pct": round(card["p_exit_by"]["1"] * 100.0, 2),
            "p_exit_5_pct": round(card["p_exit_by"]["5"] * 100.0, 2),
            "p_exit_10_pct": round(card["p_exit_by"]["10"] * 100.0, 2),
            "impact_tnd": None if card["impact_tnd"] is None else round(card["impact_tnd"], 4),
            "horizon_risk_tnd": None if card["horizon_risk_tnd"] is None else round(card["horizon_risk_tnd"], 2),
        }

    def compute_portfolio_ladder(self, holdings_json: dict[str, Any] | str, participation_cap: float = CAP) -> dict[str, Any]:
        """Compute portfolio exitability ladder at 1, 5, 10 sessions from a dict or JSON string like {"SFBT":10000,"BNA":5000}."""
        if isinstance(holdings_json, dict):
            holdings = holdings_json
        else:
            try:
                holdings = json.loads(holdings_json)
            except json.JSONDecodeError:
                holdings = json.loads(holdings_json.replace("'", '"'))
        clean_holdings: dict[str, float] = {}
        cards_out: dict[str, Any] = {}
        raw_cards: dict[str, dict[str, Any]] = {}

        for raw_t, amt in holdings.items():
            t = str(raw_t).strip().upper()
            x = float(amt)
            if t not in self.meta:
                cards_out[t] = {"error": "not scored"}
                continue
            m = self.meta[t]
            amihud = m["amihud20"] if m["amihud20"] is not None else float("nan")
            v_samples = sample_value(m["pred"], self.residuals, seed=SEED)
            raw_c = exit_card(x, v_samples, m["vol20"], amihud, cap=float(participation_cap), freq=m["freq"])
            raw_cards[t] = raw_c
            clean_holdings[t] = x
            cards_out[t] = self.get_exit_card(t, x, participation_cap=float(participation_cap))

        lad = ladder(clean_holdings, raw_cards)
        return {
            "as_of_date": self.payload["date"],
            "participation_cap": float(participation_cap),
            "total_tnd": round(sum(clean_holdings.values()), 2),
            "ladder_pct": {str(h): round(v * 100.0, 2) for h, v in lad.items()},
            "trapped_beyond_10_pct": round((1.0 - lad[10]) * 100.0, 2),
            "positions": cards_out,
        }

    def get_market_regime(self, date: str = "") -> dict[str, Any]:
        """Return Layer-2 multimodal market context for the requested or latest date."""
        target_date = date.strip() or self.payload["date"]
        out: dict[str, Any] = {"date": target_date}
        if len(self.ctx_df):
            sub = self.ctx_df[self.ctx_df["date"] == target_date]
            if len(sub) == 0:
                sub = self.ctx_df.tail(1)
            row = sub.iloc[-1].to_dict()
            out["microstructure"] = {
                k: (None if pd.isna(v) else round(float(v), 4) if isinstance(v, (int, float, np.number)) else v)
                for k, v in row.items()
            }
        ctx_file = CTX_DIR / f"{target_date}.json"
        if ctx_file.exists():
            out["vlm_context"] = json.loads(ctx_file.read_text(encoding="utf-8"))
        elif "layer2_context" in self.payload:
            out["layer2_context"] = self.payload["layer2_context"]
        return out

    def list_sector_alternatives(self, ticker: str, top_k: int = 4) -> dict[str, Any]:
        """Find clean peers in the same sector ranked by predicted daily value."""
        t = ticker.strip().upper()
        if not len(self.panel):
            return {"error": "panel_equities.csv unavailable"}
        sub = self.panel[self.panel.ticker == t]
        secs = sub.sector.dropna()
        if not len(secs):
            return {"ticker": t, "sector": None, "peers": []}
        sector = str(secs.iloc[-1])
        peer_tickers = sorted(set(self.panel.loc[self.panel.sector == sector, "ticker"].dropna()))
        scored_peers = []
        for p in peer_tickers:
            if p not in self.meta or self.meta[p]["suspect"]:
                continue
            scored_peers.append(
                {
                    "ticker": p,
                    "forecast_daily_value_tnd": round(float(np.expm1(self.meta[p]["pred"])), 2),
                    "freq": round(float(self.meta[p]["freq"]), 3),
                }
            )
        scored_peers.sort(key=lambda x: -x["forecast_daily_value_tnd"])
        return {"ticker": t, "sector": sector, "peers": scored_peers[: int(top_k)]}


def collect_allowed_numbers(trace: list[dict[str, Any]]) -> set[float]:
    """Extract all numeric values present in tool outputs plus standard reference constants."""
    allowed: set[float] = {1.0, 5.0, 10.0, 15.0, 20.0, 50.0, 80.0, 90.0, 95.0, 100.0}

    def _walk(obj: Any) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)) and math.isfinite(obj):
            allowed.add(float(obj))
            if 0.0 <= abs(obj) <= 1.0:
                allowed.add(round(float(obj) * 100.0, 4))
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk(v)

    for step in trace:
        _walk(step.get("args"))
        _walk(step.get("result"))
    return allowed


def ungrounded_numbers(text: str, allowed: set[float]) -> list[float]:
    """Return numbers in text that do not match any allowed tool-output number within tolerance."""
    cleaned = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", text).replace(",", "")
    bad: list[float] = []
    nums = [float(x) for x in _NUM_RE.findall(cleaned)]
    for n in nums:
        if not any(abs(n - a) <= 0.6 for a in allowed):
            bad.append(n)
    return bad


def format_offline_memo(store: RiskDataStore, holdings: dict[str, float], cap: float = CAP) -> tuple[str, list[dict[str, Any]]]:
    """Deterministic fallback memo built strictly from tool outputs (used only if no LLM key/network)."""
    lad_res = store.compute_portfolio_ladder(json.dumps(holdings), participation_cap=cap)
    mkt_res = store.get_market_regime()
    trace = [
        {"tool": "compute_portfolio_ladder", "args": {"holdings_json": json.dumps(holdings), "participation_cap": cap}, "result": lad_res},
        {"tool": "get_market_regime", "args": {}, "result": mkt_res},
    ]
    lines = [
        f"Analyse de liquidité BVMT au {lad_res['as_of_date']} (volume quotidien limité à {cap*100:.0f} %):",
        f"- Portefeuille ({lad_res['total_tnd']:.0f} DT): part estimée vendable sous 1 séance = "
        f"{lad_res['ladder_pct']['1']:.2f} %, sous 5 séances = {lad_res['ladder_pct']['5']:.2f} %, "
        f"sous 10 séances = {lad_res['ladder_pct']['10']:.2f} %; pas encore vendue après 10 séances = "
        f"{lad_res['trapped_beyond_10_pct']:.2f} %.",
    ]
    for t, c in lad_res["positions"].items():
        if "error" in c:
            lines.append(f"- {t}: prévision indisponible.")
            continue
        lines.append(
            f"- {t} ({_format_tnd(c['order_tnd'], 0)}): délai habituel {_format_sessions(c['sessions_p50'])}; "
            f"délai prudent {_format_sessions(c['sessions_p90'])}; chances de vente sous 1/5/10 séances "
            f"{c['p_exit_1_pct']:.0f} %/{c['p_exit_5_pct']:.0f} %/{c['p_exit_10_pct']:.0f} %; "
            f"risque de volume insuffisant {c['p_trapped_pct']:.0f} %; impact estimé sur le prix "
            f"{_format_tnd(c['impact_tnd'], 4)}; variation pendant la vente "
            f"{_format_tnd(c['horizon_risk_tnd'])}."
        )
    return "\n".join(lines), trace


def _format_number(value: float, digits: int = 2) -> str:
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def _format_tnd(value: float | None, digits: int = 2) -> str:
    return "Non disponible" if value is None else f"{_format_number(float(value), digits)} DT"


def _format_pct(value: float | None) -> str:
    return "Non disponible" if value is None else f"{_format_number(float(value))} %"


def _format_sessions(value: int | None) -> str:
    if value is None:
        return "Au-delà de l'horizon estimé"
    return f"{value} séance" if value == 1 else f"{value} séances"


def _interpretation_facts(facts: dict[str, Any]) -> dict[str, Any]:
    portfolio = facts["portfolio_ladder"]
    market = facts["market_regime"]
    microstructure = market.get("microstructure", {})
    positions = []
    for ticker, card in facts["position_cards"].items():
        if "error" in card:
            continue
        positions.append(
            {
                "ticker": ticker,
                "sector": card["sector"],
                "delay_median_sessions": card["sessions_p50"],
                "delay_prudent_p90_sessions": card["sessions_p90"],
                "exit_probability_pct": {
                    "1_session": card["p_exit_1_pct"],
                    "5_sessions": card["p_exit_5_pct"],
                    "10_sessions": card["p_exit_10_pct"],
                },
                "trapped_probability_pct": card["p_trapped_pct"],
                "horizon_risk_tnd": card["horizon_risk_tnd"],
                "estimated_impact_tnd": card["impact_tnd"],
            }
        )
    return {
        "portfolio": {
            "total_tnd": portfolio["total_tnd"],
            "exit_probability_pct": portfolio["ladder_pct"],
            "trapped_beyond_10_sessions_pct": portfolio["trapped_beyond_10_pct"],
        },
        "positions": positions,
        "market_context": {
            "liquidity_regime": microstructure.get("liquidity_regime"),
            "zero_trade_share_pct": (
                round(float(microstructure["mkt_zero_trade_share"]) * 100, 2)
                if microstructure.get("mkt_zero_trade_share") is not None
                else None
            ),
            "top5_turnover_share_pct": (
                round(float(microstructure["mkt_top5_share"]) * 100, 2)
                if microstructure.get("mkt_top5_share") is not None
                else None
            ),
        },
    }


def _build_report(facts: dict[str, Any], interpretation: str) -> dict[str, Any]:
    portfolio = facts["portfolio_ladder"]
    positions = []
    for ticker, card in facts["position_cards"].items():
        if "error" in card:
            continue
        positions.append(
            {
                "ticker": ticker,
                "sector": card["sector"],
                "amount_tnd": card["order_tnd"],
                "usual_delay_sessions": card["sessions_p50"],
                "cautious_delay_sessions": card["sessions_p90"],
                "exit_probability_pct": {
                    "1": card["p_exit_1_pct"],
                    "5": card["p_exit_5_pct"],
                    "10": card["p_exit_10_pct"],
                },
                "volume_shortage_probability_pct": card["p_trapped_pct"],
                "estimated_price_impact_tnd": card["impact_tnd"],
                "holding_period_risk_tnd": card["horizon_risk_tnd"],
                "trading_frequency_pct": round(card["freq"] * 100, 1),
                "daily_value_forecast_tnd": card["forecast_daily_value_tnd"],
                "recent_median_value_tnd": card["recent_5obs_median_value_tnd"],
            }
        )
    if not positions:
        raise ValueError("Aucune position exploitable pour le rapport.")

    bottleneck = max(
        positions,
        key=lambda card: (
            card["cautious_delay_sessions"] is None,
            card["cautious_delay_sessions"] if card["cautious_delay_sessions"] is not None else -1,
        ),
    )
    horizon_risk = max(
        positions,
        key=lambda card: card["holding_period_risk_tnd"] if card["holding_period_risk_tnd"] is not None else -1,
    )
    impact = max(
        positions,
        key=lambda card: card["estimated_price_impact_tnd"] if card["estimated_price_impact_tnd"] is not None else -1,
    )
    market = facts["market_regime"]
    microstructure = market.get("microstructure", {})

    def market_share(key: str) -> float | None:
        value = microstructure.get(key)
        return round(float(value) * 100, 2) if value is not None else None

    return {
        "as_of_date": facts["as_of_date"],
        "portfolio_total_tnd": portfolio["total_tnd"],
        "participation_cap_pct": round(portfolio["participation_cap"] * 100, 2),
        "exit_probability_pct": portfolio["ladder_pct"],
        "not_sold_after_10_pct": portfolio["trapped_beyond_10_pct"],
        "slowest_position": {
            "ticker": bottleneck["ticker"],
            "usual_delay_sessions": bottleneck["usual_delay_sessions"],
            "cautious_delay_sessions": bottleneck["cautious_delay_sessions"],
        },
        "highest_holding_period_risk": {
            "ticker": horizon_risk["ticker"],
            "value_tnd": horizon_risk["holding_period_risk_tnd"],
        },
        "highest_estimated_price_impact": {
            "ticker": impact["ticker"],
            "value_tnd": impact["estimated_price_impact_tnd"],
        },
        "positions": positions,
        "market_context": {
            "date": market.get("date"),
            "liquidity_regime": microstructure.get("liquidity_regime"),
            "zero_trade_share_pct": market_share("mkt_zero_trade_share"),
            "top5_turnover_share_pct": market_share("mkt_top5_share"),
        },
        "interpretation": interpretation.strip(),
    }


def _format_memo(report: dict[str, Any]) -> str:
    positions = report["positions"]
    slowest = report["slowest_position"]
    horizon_risk = report["highest_holding_period_risk"]
    price_impact = report["highest_estimated_price_impact"]

    lines = [
        "### Vue d'ensemble",
        f"Montant analysé : {_format_tnd(report['portfolio_total_tnd'])} · part maximale du volume quotidien : "
        f"{_format_pct(report['participation_cap_pct'])}.",
        "Chance de vendre les positions : "
        + " · ".join(
            f"d'ici {horizon} séances : {_format_pct(value)}"
            for horizon, value in report["exit_probability_pct"].items()
        )
        + f" · pas encore vendues après dix séances : {_format_pct(report['not_sold_after_10_pct'])}.",
        "",
        "### Point à surveiller",
        f"{slowest['ticker']} présente le délai de vente le plus long : habituellement "
        f"{_format_sessions(slowest['usual_delay_sessions'])}, et jusqu'à "
        f"{_format_sessions(slowest['cautious_delay_sessions'])} dans un scénario prudent.",
        "",
        "### Risques à distinguer",
        f"Variation estimée pendant la vente la plus élevée : {horizon_risk['ticker']} "
        f"({_format_tnd(horizon_risk['value_tnd'])}).",
        f"Impact estimé sur le prix le plus élevé : {price_impact['ticker']} "
        f"({_format_tnd(price_impact['value_tnd'], 4)}).",
        "",
        "### Détail par action",
    ]
    for position in positions:
        lines.append(
            f"- **{position['ticker']}** : {_format_tnd(position['amount_tnd'])}; délai habituel "
            f"{_format_sessions(position['usual_delay_sessions'])}; délai prudent "
            f"{_format_sessions(position['cautious_delay_sessions'])}; chances de vente sous "
            f"1/5/10 séances : {_format_pct(position['exit_probability_pct']['1'])} / "
            f"{_format_pct(position['exit_probability_pct']['5'])} / "
            f"{_format_pct(position['exit_probability_pct']['10'])}; risque de volume insuffisant "
            f"{_format_pct(position['volume_shortage_probability_pct'])}; impact estimé sur le prix "
            f"{_format_tnd(position['estimated_price_impact_tnd'], 4)}; variation pendant la vente "
            f"{_format_tnd(position['holding_period_risk_tnd'])}; négociée lors de "
            f"{_format_pct(position['trading_frequency_pct'])} des séances; valeur quotidienne prévue "
            f"{_format_tnd(position['daily_value_forecast_tnd'])}; valeur récemment échangée "
            f"{_format_tnd(position['recent_median_value_tnd'])}."
        )

    context = report["market_context"]
    context_lines = [f"Contexte du marché au {context['date'] or '—'} :"]
    if context["liquidity_regime"] is not None:
        context_lines.append(f"- Régime de liquidité : {context['liquidity_regime']}.")
    if context["zero_trade_share_pct"] is not None:
        context_lines.append(f"- Actions sans échange : {_format_pct(context['zero_trade_share_pct'])}.")
    if context["top5_turnover_share_pct"] is not None:
        context_lines.append(f"- Part des cinq actions les plus échangées : {_format_pct(context['top5_turnover_share_pct'])}.")
    if len(context_lines) == 1:
        context_lines.append("- Indicateurs de contexte non disponibles.")

    lines.extend(
        [
            "",
            "### Comprendre les délais",
            "Le délai habituel correspond au milieu des scénarios simulés. Le délai prudent est un repère "
            "plus conservateur : neuf scénarios sur dix se terminent avant ce délai.",
            "",
            "### Interprétation IA",
            report["interpretation"],
        ]
    )
    return "\n".join(lines)


def _simplify_interpretation(text: str) -> str:
    replacements = (
        (r"\bdélai\s+médian(?:e)?\b", "délai habituel"),
        (r"\b(?:la\s+)?médiane(?:\s+des\s+scénarios)?\b", "le délai habituel"),
        (r"\bp\s*50\b", "délai habituel"),
        (r"\bp\s*90\b", "délai prudent"),
        (r"\bpercentiles?\b", "repères statistiques"),
        (r"\bAmihud\b", "impact estimé sur le prix"),
        (r"\bbootstrap\b", "simulation"),
        (r"\bexitabilité\b", "facilité de vente"),
    )
    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


def build_facts(
    store: RiskDataStore, portfolio: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    holdings_obj = portfolio.get(
        "holdings",
        {k: v for k, v in portfolio.items() if k not in {"participation_cap", "as_of_date"}},
    )
    if not isinstance(holdings_obj, dict):
        raise ValueError("Portfolio JSON must contain a holdings object")
    cap = float(portfolio.get("participation_cap", CAP))
    holdings = {str(t).strip().upper(): float(amount) for t, amount in holdings_obj.items()}
    as_of_date = str(portfolio.get("as_of_date", ""))

    market = store.get_market_regime(as_of_date)
    ladder_result = store.compute_portfolio_ladder(holdings, participation_cap=cap)
    cards = {
        ticker: store.get_exit_card(ticker, amount, participation_cap=cap)
        for ticker, amount in holdings.items()
    }
    alternatives = {
        ticker: store.list_sector_alternatives(ticker)
        for ticker in holdings
    }
    trace = [
        {"tool": "get_market_regime", "args": {"date": as_of_date}, "result": market},
        {"tool": "compute_portfolio_ladder", "args": {"holdings": holdings, "participation_cap": cap}, "result": ladder_result},
        *[
            {"tool": "get_exit_card", "args": {"ticker": ticker, "order_tnd": amount, "participation_cap": cap}, "result": cards[ticker]}
            for ticker, amount in holdings.items()
        ],
        *[
            {"tool": "list_sector_alternatives", "args": {"ticker": ticker}, "result": alternatives[ticker]}
            for ticker in holdings
        ],
    ]
    facts = {
        "as_of_date": market.get("date", as_of_date),
        "portfolio": {"holdings": holdings, "participation_cap": cap},
        "market_regime": market,
        "portfolio_ladder": ladder_result,
        "position_cards": cards,
        "sector_alternatives": alternatives,
    }
    return facts, trace


def analyze(
    portfolio: dict[str, Any],
    model: str | None = None,
    provider: str = "ollama",
    budget: CallBudget | None = None,
) -> dict[str, Any]:
    """Compute facts directly, then request one grounded memo with at most one repair."""
    store = RiskDataStore()
    facts, trace = build_facts(store, portfolio)
    prompt = (
        "Rédige un bref commentaire d'analyse en français, sans aucun chiffre ni date, "
        "à partir de ces faits vérifiés. Le rapport affichera les mesures chiffrées "
        "séparément. Distingue le goulot d'étranglement de liquidité des risques "
        "d'horizon et d'impact; ne propose aucune action d'investissement.\n"
        + json.dumps(_interpretation_facts(facts), ensure_ascii=False)
    )
    text, used_model = generate_text(
        prompt=prompt,
        model=model,
        provider=provider,
        budget=budget,
        system_instruction=SYSTEM_PROMPT,
    )
    text = _simplify_interpretation(text)
    allowed = collect_allowed_numbers(trace)
    bad = ungrounded_numbers(text, allowed)
    has_numbers = bool(_NUM_RE.search(text))

    if bad or has_numbers:
        repair_prompt = (
            "Réécris uniquement le commentaire d'analyse, en français et sans aucun chiffre, "
            "date, montant, pourcentage ou délai précis. N'ajoute aucun titre ni fait.\n\n"
            f"Previous draft:\n{text}\n\n"
            f"Verified Facts (JSON):\n{json.dumps(_interpretation_facts(facts), ensure_ascii=False)}\n\n"
            f"VERIFICATION ERROR: Unverified numbers: {bad}. Any number is disallowed here.\n"
        )
        text, used_model = generate_text(
            prompt=repair_prompt,
            system_instruction=SYSTEM_PROMPT,
            model=model,
            provider=provider,
            budget=budget,
        )
        text = _simplify_interpretation(text)
        bad = ungrounded_numbers(text, allowed)
        has_numbers = bool(_NUM_RE.search(text))

    if not text.strip():
        raise RuntimeError("Le modèle local n'a pas renvoyé de commentaire.")

    report = _build_report(facts, text)
    return {
        "portfolio": portfolio,
        "model": used_model,
        "memo": _format_memo(report),
        "report": report,
        "numeric_ok": not bad and not has_numbers,
        "ungrounded_numbers": bad,
        "tool_calls": len(trace),
        "tool_trace": trace,
        "facts": facts,
    }


def _parse_holdings(s: str) -> dict[str, float]:
    return {k.strip().upper(): float(v) for k, v in (kv.split(":") for kv in s.split(",") if ":" in kv)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--portfolio-json", type=str, default="")
    ap.add_argument("--holdings", type=str, default="SFBT:10000,BNA:5000,BIAT:5000,ATB:3000")
    ap.add_argument("--cap", type=float, default=CAP)
    ap.add_argument("--provider", type=str, default="ollama")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--max-calls", type=int, default=20)
    ap.add_argument("--offline-demo", action="store_true", help="Run tool execution without calling LLM")
    ap.add_argument("--save", type=str, default=str(OUT_V3 / "analyst_memos.json"))
    args = ap.parse_args()

    portfolio = (
        json.loads(Path(args.portfolio_json).read_text(encoding="utf-8"))
        if args.portfolio_json
        else {"holdings": _parse_holdings(args.holdings), "participation_cap": args.cap}
    )
    if args.offline_demo:
        store = RiskDataStore()
        h = portfolio.get("holdings", portfolio)
        memo, trace = format_offline_memo(store, h, cap=args.cap)
        allowed = collect_allowed_numbers(trace)
        bad = ungrounded_numbers(memo, allowed)
        res = {"portfolio": portfolio, "model": "offline_tools_only", "memo": memo, "numeric_ok": len(bad) == 0, "ungrounded_numbers": bad, "tool_calls": len(trace), "tool_trace": trace}
    else:
        res = analyze(portfolio, model=args.model, provider=args.provider, budget=CallBudget(max_calls=args.max_calls))

    print(res["memo"])
    print(f"\n[numeric_ok={res['numeric_ok']} | tool_calls={res['tool_calls']} | model={res['model']}]")
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps([res], indent=2), encoding="utf-8")
