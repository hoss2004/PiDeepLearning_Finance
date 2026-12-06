"""L'assistant du module Actionnariat (RAG sur le graphe et les documents), version FastAPI.

Dans l'app Django d'origine, les conversations étaient des modèles de la base (Conversation, Turn). Ici, chaque
conversation est un fichier JSON (Session.save du moteur) dans <projet>/data/ownership_conversations/ : une session
vivante reste en mémoire (elle garde l'historique du modèle), et après un redémarrage elle est reconstruite depuis
son fichier (Session.restore).

Profils :
  none  : sans modèle, les questions simples sont routées vers un outil par mots-clés ;
  gpu   : Ollama sur cette machine (ASK_MODEL, par défaut qwen3.5:4b) ;
  cloud : modèle en ligne gratuit (GROQ_API_KEY dans le fichier .env)."""
from __future__ import annotations

import json
import os
import re
import threading
import urllib.request
from collections import OrderedDict
from pathlib import Path

from . import data

DOSSIER = data.PROJET / "data" / "ownership_conversations"
MAX_LIVE = 30
_live: OrderedDict = OrderedDict()            # id de conversation -> (Session, verrou de cette conversation)
_lock = threading.Lock()
data.on_reload(lambda: _live.clear())
PROFILES = {"none": "Sans IA : réponses tirées des données par mots-clés",
            "gpu": "Ollama sur cet ordinateur",
            "cloud": "Modèle en ligne gratuit (clé GROQ_API_KEY)"}
_ID = re.compile(r"^[0-9A-Za-z-]{6,40}$")


class AssistantError(Exception):
    pass


def ollama_ok() -> bool:
    base = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    try:
        with urllib.request.urlopen(base + "/api/tags", timeout=1.5) as r:
            return r.status == 200
    except Exception:
        return False


def default_profile() -> str:
    p = os.environ.get("OWNERSHIP_ASSISTANT_PROFILE")
    if p in PROFILES:
        return p
    if ollama_ok():
        return "gpu"
    return "cloud" if os.environ.get("GROQ_API_KEY") else "none"


def _kw(profile: str) -> dict:
    if profile == "gpu":
        # Modèle « à raisonnement » (qwen3.5) via l'API compatible OpenAI d'Ollama : sans couper le raisonnement, la
        # dernière étape (après les outils) rendait une réponse vide. reasoning_effort=none la rend fiable et plus rapide.
        from ownership.engine.llm import OllamaLLM
        return {"llm": OllamaLLM(os.environ.get("OLLAMA_URL", "http://localhost:11434"),
                                 os.environ.get("ASK_MODEL") or "qwen3.5:4b", timeout=600,
                                 extra_body={"reasoning_effort": "none"})}
    return {}


def _remember(s) -> tuple:
    entry = (s, threading.Lock())
    with _lock:
        _live[s.id] = entry
        while len(_live) > MAX_LIVE:
            _live.popitem(last=False)
    return entry


def _path(cid: str) -> Path:
    if not _ID.match(cid or ""):
        raise AssistantError("conversation inconnue")
    return DOSSIER / f"{cid}.json"


def start(profile: str | None = None) -> dict:
    from ownership.engine.ask.agent import Session
    profile = profile if profile in PROFILES else default_profile()
    if not data.ready():
        raise AssistantError("Les données du module Actionnariat ne sont pas installées (data/ownership).")
    try:
        s = Session(out=data.data_dir(), profile=profile, store=data.store(), sessions_dir=DOSSIER, **_kw(profile))
    except Exception as e:                    # ex. profil cloud sans clé
        raise AssistantError(str(e)) from e
    _remember(s)
    s.save()
    return summary(s.to_dict())


def load(cid: str) -> dict:
    p = _path(cid)
    if not p.exists():
        raise AssistantError("conversation inconnue")
    return json.loads(p.read_text(encoding="utf-8"))


def summary(d: dict) -> dict:
    turns = d.get("turns") or []
    return {"id": d["id"], "profile": d.get("profile"), "model": d.get("model") or "", "data_date": d.get("data_date"),
            "title": (turns[0]["question"] if turns else "")[:300], "n": len(turns)}


def conversations(limit: int = 100) -> list[dict]:
    if not DOSSIER.exists():
        return []
    out = []
    for p in sorted(DOSSIER.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
        try:
            out.append({**summary(json.loads(p.read_text(encoding="utf-8"))), "updated": p.stat().st_mtime})
        except (OSError, ValueError, KeyError):
            continue
    return out


def live(cid: str) -> tuple:
    from ownership.engine.ask.agent import Session
    with _lock:
        if cid in _live:
            _live.move_to_end(cid)
            return _live[cid]
    d = load(cid)
    try:
        s = Session.restore(d, data.data_dir(), profile=d.get("profile"), store=data.store(), sessions_dir=DOSSIER,
                            **_kw(d.get("profile") or "none"))
    except Exception as e:
        raise AssistantError(str(e)) from e
    return _remember(s)


def answer_html(profile: str, answer: str) -> str:
    """La réponse en HTML sûr (Markdown converti après échappement du texte ; références liées)."""
    from ownership.engine.ask.report import md_to_html, plain_to_html
    return plain_to_html(answer or "") if profile == "none" else md_to_html(answer or "")


def turn_json(profile: str, cid: str, pos: int, t: dict) -> dict:
    return {"conversation": cid, "position": pos, "question": t.get("question"), "answer": t.get("answer") or "",
            "answer_html": answer_html(profile, t.get("answer")), "sources": t.get("sources", []),
            "check": t.get("check", {}), "suggestions": t.get("suggestions", []),
            "tools": [c.get("tool", "") for c in t.get("calls", [])], "seconds": t.get("seconds")}


def ask(cid: str, question: str) -> dict:
    question = (question or "").strip()
    if not question:
        raise AssistantError("question vide")
    s, lock = live(cid)
    with lock:                                # une question à la fois par conversation
        try:
            t = s.ask(question)
        except Exception as e:
            raise AssistantError(f"{type(e).__name__}: {e}") from e
        s.save()
        return turn_json(s.profile, s.id, len(s.turns) - 1, t)


def conversation(cid: str) -> dict:
    d = load(cid)
    return {**summary(d), "turns": [turn_json(d.get("profile") or "none", cid, i, t) for i, t in enumerate(d.get("turns", []))]}


def pdf(cid: str) -> bytes:
    from ownership.engine.ask.report import pdf_bytes
    try:
        return pdf_bytes(load(cid))
    except Exception as e:
        raise AssistantError(str(e)) from e
