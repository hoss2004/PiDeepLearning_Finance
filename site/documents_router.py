"""
documents_router.py — Module 1 : Disclosure Reader (lire les publications du CMF / de la BVMT)
==============================================================================================
On dépose le PDF d'indicateurs trimestriels d'une société cotée : un modèle LayoutLMv3 lit le tableau
(image + texte + position), on en tire les chiffres clés et une explication en langage simple.
Si un LLM est configuré (LLM_API_KEY), il rédige l'explication à partir des chiffres lus et chaque
nombre de son texte est vérifié ; sinon l'explication est calculée sans IA générative.

Routes :
  GET  /api/documents/etat       modèle présent ? chargé ? LLM configuré ?
  POST /api/documents/analyser   formulaire : fichier (PDF), page (0 = automatique)

Modèle : module1_disclosure/modele_disclosure_reader  (python telecharger_disclosure.py)
Autre emplacement possible avec la variable d'environnement DISCLOSURE_MODELE.
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "module1_disclosure" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import disclosure_moteur as moteur  # noqa: E402
import redaction  # noqa: E402

# Sans LLM_API_KEY, on reprend la clé Gemini du site (site/.env), comme l'assistant et la liquidité.
if not redaction.CLE and "LLM_BASE_URL" not in os.environ:
    try:
        from liquidite_ai.llm_client import get_api_key
        redaction.CLE = get_api_key("gemini") or ""
        if redaction.CLE and "LLM_MODEL" not in os.environ:
            redaction.MODELE = "gemini-3.6-flash"   # même modèle que l'assistant du site
    except Exception:
        pass

MODELE_DIR = Path(os.environ.get("DISCLOSURE_MODELE", ROOT / "module1_disclosure" / "modele_disclosure_reader"))
TAILLE_MAX = 20 * 1024 * 1024          # 20 Mo : largement assez pour un rapport trimestriel
_analyse = threading.Lock()            # une analyse à la fois (le modèle tient en mémoire une seule fois)

router = APIRouter(tags=["Documents (Disclosure Reader)"])


def _modele_present():
    return (MODELE_DIR / "config.json").exists()


@router.get("/api/documents/etat")
def etat():
    return {"modele_present": _modele_present(), "modele_charge": moteur.modele_pret(),
            "llm_configure": bool(redaction.CLE) or "localhost" in redaction.BASE_URL,
            "commande": "python telecharger_disclosure.py"}


def _analyser(chemin, page):
    with _analyse:
        moteur.charger_modele(MODELE_DIR)          # sans effet après le premier appel
        return moteur.analyser_pdf(chemin, page)


@router.post("/api/documents/analyser")
async def analyser(fichier: UploadFile = File(...), page: int = Form(0)):
    if not _modele_present():
        raise HTTPException(503, "Le modèle n'est pas installé sur le serveur : lancez « python telecharger_disclosure.py ».")
    contenu = await fichier.read()
    if not contenu.startswith(b"%PDF"):
        raise HTTPException(400, "Ce fichier n'est pas un PDF.")
    if len(contenu) > TAILLE_MAX:
        raise HTTPException(413, "Fichier trop lourd (20 Mo au maximum).")
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(contenu)
        chemin = tmp.name
    try:
        resultat = await run_in_threadpool(_analyser, chemin, max(0, page))
    except moteur.ErreurAnalyse as exc:
        raise HTTPException(422, str(exc))
    finally:
        try:
            os.unlink(chemin)
        except OSError:
            pass
    resultat["fichier"] = fichier.filename
    return resultat
