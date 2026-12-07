"""FastAPI endpoints for the InvestIQ liquidity-risk module."""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

from fastapi import APIRouter, Body, HTTPException

from liquidite_engine import LiquiditeDataError, LiquiditeEngine

router = APIRouter(tags=["Liquidité"])
CAPS = (0.05, 0.10, 0.15)


@lru_cache(maxsize=1)
def _engine() -> LiquiditeEngine:
    return LiquiditeEngine()


def _ready_engine() -> LiquiditeEngine:
    try:
        return _engine()
    except LiquiditeDataError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/api/liquidite/univers")
def api_liquidite_univers():
    return _ready_engine().universe()


def _validated_portfolio(
    payload: dict[str, Any], engine: LiquiditeEngine
) -> tuple[dict[str, float], float]:
    if not isinstance(payload, dict) or not isinstance(payload.get("positions"), list):
        raise HTTPException(status_code=422, detail="Envoyez une liste de positions.")
    rows = payload["positions"]
    if not 1 <= len(rows) <= 15:
        raise HTTPException(status_code=422, detail="Sélectionnez entre 1 et 15 actions.")

    raw_cap = payload.get("participation_cap", 0.15)
    if isinstance(raw_cap, bool):
        raise HTTPException(status_code=422, detail="Le plafond doit être de 5 %, 10 % ou 15 %.")
    try:
        cap = float(raw_cap)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Le plafond doit être de 5 %, 10 % ou 15 %.") from exc
    if cap not in CAPS:
        raise HTTPException(status_code=422, detail="Le plafond doit être de 5 %, 10 % ou 15 %.")

    holdings: dict[str, float] = {}
    seen_isins: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise HTTPException(status_code=422, detail="Chaque position doit contenir un ISIN et un montant.")
        isin = str(row.get("isin", "")).strip().upper()
        if not isin or isin in seen_isins:
            raise HTTPException(status_code=422, detail="Chaque action doit être renseignée une seule fois.")
        seen_isins.add(isin)
        instrument = engine.by_isin.get(isin)
        if instrument is None:
            raise HTTPException(status_code=422, detail=f"Action inconnue dans la table BVMT : {isin}.")
        ticker = instrument["ticker"]
        if ticker not in engine.meta:
            raise HTTPException(
                status_code=422,
                detail=f"Aucune prévision de liquidité disponible pour {instrument['name']} ({ticker}).",
            )
        if ticker in holdings:
            raise HTTPException(status_code=422, detail=f"{instrument['name']} est déjà dans l'analyse.")

        raw_amount = row.get("amount_tnd")
        if isinstance(raw_amount, bool):
            raise HTTPException(status_code=422, detail=f"Montant invalide pour {instrument['name']}.")
        try:
            amount = float(raw_amount)
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=422, detail=f"Montant invalide pour {instrument['name']}."
            ) from exc
        if not math.isfinite(amount) or amount <= 0 or amount > 1_000_000_000:
            raise HTTPException(
                status_code=422,
                detail=f"Le montant de {instrument['name']} doit être compris entre 0 et 1 000 000 000 DT.",
            )
        holdings[ticker] = amount

    return holdings, cap


@router.post("/api/liquidite/analyser")
def api_liquidite_analyser(payload: dict[str, Any] = Body(...)):
    engine = _ready_engine()
    holdings, cap = _validated_portfolio(payload, engine)
    return engine.analyze(holdings, cap)


@router.post("/api/liquidite/analyser/ia")
def api_liquidite_analyser_ia(payload: dict[str, Any] = Body(...)):
    engine = _ready_engine()
    holdings, cap = _validated_portfolio(payload, engine)
    try:
        from openai import APIConnectionError, APIStatusError, APITimeoutError

        from liquidite_ai.llm_analyst import analyze
        from liquidite_ai.llm_client import BudgetExceeded, CallBudget, LLMAuthError, get_api_key
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="L'analyse IA est indisponible : installez les dépendances du module.",
        ) from exc

    # Gemini si une clé est configurée (site/.env), sinon le modèle local Ollama.
    prov = "gemini" if get_api_key("gemini") else "ollama"
    try:
        result = analyze(
            {"holdings": holdings, "participation_cap": cap},
            provider=prov,
            budget=CallBudget(max_calls=2),
        )
    except APITimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="Ollama met trop de temps à répondre. Réessayez dans quelques instants.",
        ) from exc
    except APIConnectionError as exc:
        raise HTTPException(
            status_code=503,
            detail="Ollama n'est pas joignable. Démarrez Ollama puis relancez l'analyse.",
        ) from exc
    except APIStatusError as exc:
        detail = (
            "Le modèle configuré est introuvable dans Ollama. Vérifiez qu'il est installé."
            if exc.status_code == 404
            else "Ollama n'a pas pu générer l'analyse. Vérifiez le modèle local puis réessayez."
        )
        raise HTTPException(status_code=502, detail=detail) from exc
    except LLMAuthError as exc:
        raise HTTPException(status_code=503, detail="La configuration du modèle local est invalide.") from exc
    except BudgetExceeded as exc:
        raise HTTPException(
            status_code=502,
            detail="L'analyse n'a pas pu être vérifiée. Relancez-la pour obtenir un nouveau résultat.",
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=502,
            detail=("Gemini n'a pas pu produire l'analyse. Réessayez dans quelques instants."
                    if prov == "gemini" else
                    "Ollama n'a pas pu produire l'analyse. Vérifiez le modèle local puis réessayez."),
        ) from exc

    if not result["numeric_ok"]:
        raise HTTPException(
            status_code=502,
            detail="Le commentaire généré n'a pas passé la vérification. Réessayez l'analyse.",
        )

    report = result["report"]
    for position in report["positions"]:
        instrument = engine.by_ticker.get(position["ticker"], {})
        position["name"] = instrument.get("name", position["ticker"])
        position["sector"] = instrument.get("sector", position["sector"])
    for key in ("slowest_position", "highest_holding_period_risk", "highest_estimated_price_impact"):
        position = report[key]
        instrument = engine.by_ticker.get(position["ticker"], {})
        position["name"] = instrument.get("name", position["ticker"])

    return {
        "report": report,
        "memo": result["memo"],
        "model": result["model"],
        "numeric_ok": result["numeric_ok"],
    }
