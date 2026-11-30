"""
API locale pour consulter vos notebooks Kaggle.

Lancement :  uvicorn app:app --host 127.0.0.1 --port 8000
Documentation interactive : http://127.0.0.1:8000/docs

Authentification Kaggle : fichier ~/.kaggle/kaggle.json
(ou variables d'environnement KAGGLE_USERNAME / KAGGLE_KEY).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

app = FastAPI(
    title="Kaggle Notebooks API",
    description="Lister, lire, suivre et télécharger vos notebooks Kaggle.",
    version="1.0.0",
)


# --------------------------------------------------------------------------- #
# Client Kaggle
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def kaggle_api():
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except Exception as exc:  # le paquet lève une erreur si la clé est absente
        raise HTTPException(500, f"Impossible de charger le client Kaggle : {exc}")
    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as exc:
        raise HTTPException(
            401,
            "Identifiants Kaggle introuvables. Placez kaggle.json dans "
            f"{Path.home() / '.kaggle'} ou définissez KAGGLE_USERNAME/KAGGLE_KEY. ({exc})",
        )
    return api


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    """Lit un attribut quel que soit le style de nommage (camelCase / snake_case)."""
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            value = getattr(obj, name)
            if value is not None:
                return value
    return default


def _ref(owner: str, slug: str) -> str:
    return f"{owner}/{slug}"


def _kernel_summary(k: Any) -> dict:
    ref = _get(k, "ref", default="")
    last_run = _get(k, "lastRunTime", "last_run_time")
    return {
        "ref": ref,
        "title": _get(k, "title"),
        "author": _get(k, "author"),
        "url": f"https://www.kaggle.com/code/{ref}" if ref else None,
        "language": _get(k, "language"),
        "type": _get(k, "kernelType", "kernel_type"),
        "last_run": str(last_run) if last_run else None,
        "votes": _get(k, "totalVotes", "total_votes"),
        "private": _get(k, "isPrivate", "is_private"),
    }


def _pull(owner: str, slug: str) -> Path:
    """Télécharge le notebook (+ métadonnées) dans un dossier temporaire."""
    tmp = Path(tempfile.mkdtemp(prefix="kaggle_nb_"))
    try:
        kaggle_api().kernels_pull(_ref(owner, slug), path=str(tmp), metadata=True)
    except HTTPException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(404, f"Notebook '{_ref(owner, slug)}' introuvable ou inaccessible : {exc}")
    return tmp


def _cells(nb_path: Path) -> list[dict]:
    """Extrait les cellules d'un .ipynb sous forme lisible."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = []
    for i, cell in enumerate(nb.get("cells", [])):
        src = cell.get("source", "")
        src = "".join(src) if isinstance(src, list) else src
        outputs = []
        for out in cell.get("outputs", []) or []:
            text = out.get("text") or (out.get("data") or {}).get("text/plain")
            if text:
                outputs.append("".join(text) if isinstance(text, list) else text)
            elif out.get("output_type") == "error":
                outputs.append(f"{out.get('ename')}: {out.get('evalue')}")
        cells.append({"index": i, "type": cell.get("cell_type"), "source": src, "outputs": outputs})
    return cells


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/health")
def health():
    """Vérifie que l'API tourne et que l'authentification Kaggle fonctionne."""
    api = kaggle_api()
    user = _get(getattr(api, "config_values", {}), "username") or os.getenv("KAGGLE_USERNAME")
    return {"status": "ok", "kaggle_user": user}


@app.get("/notebooks")
def list_notebooks(
    mine: bool = Query(True, description="Uniquement vos notebooks"),
    search: str | None = Query(None, description="Mot-clé, ex. 'dividende'"),
    user: str | None = Query(None, description="Notebooks d'un autre utilisateur"),
    page: int = 1,
    page_size: int = Query(50, le=100),
):
    """Liste les notebooks (les vôtres par défaut, privés inclus)."""
    try:
        kernels = kaggle_api().kernels_list(
            mine=mine and not user, user=user, search=search, page=page, page_size=page_size
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, f"Erreur Kaggle : {exc}")
    return [_kernel_summary(k) for k in kernels or []]


@app.get("/notebooks/{owner}/{slug}")
def read_notebook(owner: str, slug: str, include_outputs: bool = True):
    """Métadonnées + contenu (cellules de code/markdown et sorties) d'un notebook."""
    tmp = _pull(owner, slug)
    try:
        meta_file = tmp / "kernel-metadata.json"
        metadata = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        nb_files = list(tmp.glob("*.ipynb"))
        if nb_files:
            cells = _cells(nb_files[0])
            if not include_outputs:
                for c in cells:
                    c.pop("outputs", None)
            content = {"format": "notebook", "cells": cells}
        else:  # script Python / R
            scripts = [p for p in tmp.iterdir() if p.is_file() and p.name != "kernel-metadata.json"]
            content = {
                "format": "script",
                "files": {p.name: p.read_text(encoding="utf-8", errors="replace") for p in scripts},
            }
        return {"ref": _ref(owner, slug), "metadata": metadata, "content": content}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@app.get("/notebooks/{owner}/{slug}/status")
def notebook_status(owner: str, slug: str):
    """État de la dernière exécution (queued, running, complete, error…)."""
    try:
        status = kaggle_api().kernels_status(_ref(owner, slug))
    except HTTPException:
        raise
    except Exception as exc:
        # Kaggle renvoie 404 quand aucune session d'exécution n'est enregistrée
        # (notebook lancé seulement en mode interactif, jamais « Save & Run All »).
        return {
            "ref": _ref(owner, slug),
            "status": "unknown",
            "failure_message": None,
            "detail": f"Aucune session d'exécution trouvée par Kaggle ({exc})",
        }
    raw = str(_get(status, "status", default=status))
    return {
        "ref": _ref(owner, slug),
        "status": raw.split(".")[-1].lower(),
        "failure_message": _get(status, "failureMessage", "failure_message"),
    }


@app.get("/notebooks/{owner}/{slug}/outputs")
def notebook_outputs(owner: str, slug: str):
    """Liste les fichiers produits par la dernière exécution (CSV, modèles, logs…)."""
    tmp = Path(tempfile.mkdtemp(prefix="kaggle_out_"))
    try:
        api, token = kaggle_api(), None
        while True:
            result = api.kernels_output(_ref(owner, slug), path=str(tmp), page_token=token)
            token = result[1] if isinstance(result, tuple) else None
            if not token:
                break
        files = [
            {"name": str(p.relative_to(tmp)), "size_bytes": p.stat().st_size}
            for p in tmp.rglob("*") if p.is_file()
        ]
        return {"ref": _ref(owner, slug), "files": files}
    except HTTPException:
        raise
    except Exception as exc:
        if "404" in str(exc):  # aucune version enregistrée → aucune sortie
            return {"ref": _ref(owner, slug), "files": [],
                    "detail": "Aucune session d'exécution enregistrée sur Kaggle."}
        raise HTTPException(502, f"Sorties indisponibles : {exc}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@app.get("/notebooks/{owner}/{slug}/download")
def download_notebook(owner: str, slug: str):
    """Télécharge le fichier source (.ipynb, .py ou .R)."""
    tmp = _pull(owner, slug)
    files = [p for p in tmp.iterdir() if p.is_file() and p.name != "kernel-metadata.json"]
    if not files:
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(404, "Aucun fichier source trouvé.")
    return FileResponse(
        files[0],
        filename=files[0].name,
        background=BackgroundTask(shutil.rmtree, tmp, ignore_errors=True),
    )
