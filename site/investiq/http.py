"""
Couche HTTP Django d'InvestIQ.

Les modules (dividendes, macro, liquidité, actionnariat, documents, risque, hub) déclarent leurs routes avec un
`Routeur` : `@routeur.get("/api/action/{isin}")`. Chaque fonction reste une fonction Python ordinaire, appelable
directement (le hub et les tests le font) ; ce fichier la transforme en vue Django :

- les paramètres sont lus dans l'URL, la chaîne de requête (GET), le corps JSON ou le formulaire (POST),
  puis convertis selon l'annotation de type (int, float, bool, str, list, dict) et contrôlés (bornes) ;
- un paramètre nommé `payload` reçoit le corps JSON entier ;
- un dict ou une liste renvoyés deviennent une JsonResponse (NaN → null, types numpy/pandas convertis) ;
- une HttpResponse (StreamingHttpResponse, FileResponse…) est renvoyée telle quelle ;
- `raise HTTPException(404, "…")` donne {"detail": "…"} avec le bon statut.
"""
from __future__ import annotations

import copy
import datetime as _dt
import decimal
import inspect
import json
import logging
import math
import re
import types
import typing
from collections import OrderedDict
from pathlib import Path

from django.http import HttpResponseBase, JsonResponse
from django.urls import path as django_path
from django.views.decorators.csrf import csrf_exempt

log = logging.getLogger("investiq")


class HTTPException(Exception):
    """Erreur renvoyée au navigateur : {"detail": detail} avec le statut `status_code`."""

    def __init__(self, status_code: int = 500, detail=None):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class Route:
    def __init__(self, methode, chemin, fonction, statut=200, bornes=None):
        self.methode, self.chemin, self.fonction, self.statut = methode, chemin, fonction, statut
        self.bornes = bornes or {}


class Routeur:
    """Registre de routes d'un module ; l'ordre de déclaration est conservé (comme les URL Django)."""

    def __init__(self):
        self.routes: list[Route] = []

    def _ajout(self, methode, chemin, statut=200, bornes=None):
        def deco(f):
            self.routes.append(Route(methode, chemin, f, statut, bornes))
            return f
        return deco

    def get(self, chemin, statut=200, bornes=None):
        return self._ajout("GET", chemin, statut, bornes)

    def post(self, chemin, statut=200, bornes=None):
        return self._ajout("POST", chemin, statut, bornes)


# --------------------------------------------------------------------------- #
# Sérialisation JSON
# --------------------------------------------------------------------------- #
def propre(x):
    """Rend un objet sérialisable en JSON strict (numpy, pandas, dates, NaN…)."""
    if x is None or isinstance(x, (str, bool, int)):
        return x
    if isinstance(x, float):
        return None if math.isnan(x) or math.isinf(x) else x
    if isinstance(x, dict):
        return {str(k) if not isinstance(k, str) else k: propre(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [propre(v) for v in x]
    try:
        import numpy as np
        if isinstance(x, np.ndarray):
            return propre(x.tolist())
        if isinstance(x, np.generic):
            return propre(x.item())
    except ImportError:  # pragma: no cover
        pass
    try:
        import pandas as pd
        if x is pd.NaT or (not isinstance(x, (list, dict)) and pd.api.types.is_scalar(x) and pd.isna(x)):
            return None
        if isinstance(x, pd.Timestamp):
            return x.isoformat()
        if isinstance(x, (pd.Series, pd.Index)):
            return propre(x.tolist())
        if isinstance(x, pd.DataFrame):
            return propre(x.to_dict(orient="records"))
    except (ImportError, TypeError, ValueError):
        pass
    if isinstance(x, (_dt.datetime, _dt.date, _dt.time)):
        return x.isoformat()
    if isinstance(x, decimal.Decimal):
        return propre(float(x))
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, bytes):
        return x.decode("utf-8", "replace")
    if hasattr(x, "model_dump"):
        return propre(x.model_dump())
    if hasattr(x, "__dataclass_fields__"):
        import dataclasses
        return propre(dataclasses.asdict(x))
    if hasattr(x, "__dict__"):
        return propre(vars(x))
    return str(x)


def json_reponse(contenu, statut=200):
    return JsonResponse(propre(contenu), status=statut, safe=False, json_dumps_params={"ensure_ascii": False})


# --------------------------------------------------------------------------- #
# Lecture et conversion des paramètres
# --------------------------------------------------------------------------- #
class _Invalide(Exception):
    pass


_VRAI = {"1", "true", "on", "yes", "y", "t", "oui"}
_FAUX = {"0", "false", "off", "no", "n", "f", "non"}


def _deballer(ann):
    """Optional[X] / X | None → (X, accepte_None)."""
    origine = typing.get_origin(ann)
    if origine is typing.Union or origine is types.UnionType:
        args = [a for a in typing.get_args(ann) if a is not type(None)]
        return (args[0] if len(args) == 1 else typing.Any), len(args) < len(typing.get_args(ann))
    return ann, False


def _convertir(v, ann, nom):
    ann, optionnel = _deballer(ann)
    if v is None:
        if optionnel or ann in (typing.Any, inspect.Parameter.empty):
            return None
        raise _Invalide(f"« {nom} » est obligatoire.")
    base = typing.get_origin(ann) or ann
    try:
        if base is bool:
            if isinstance(v, bool):
                return v
            s = str(v).strip().lower()
            if s in _VRAI:
                return True
            if s in _FAUX:
                return False
            raise ValueError
        if base is int:
            if isinstance(v, bool):
                raise ValueError
            if isinstance(v, float):
                if not v.is_integer():
                    raise ValueError
                return int(v)
            return int(str(v).strip())
        if base is float:
            if isinstance(v, bool):
                raise ValueError
            r = float(v)
            if math.isnan(r):
                raise ValueError
            return r
        if base is str:
            if isinstance(v, (dict, list)):
                raise ValueError
            return v if isinstance(v, str) else str(v)
        if base is list:
            if isinstance(v, str):
                v = json.loads(v)
            if not isinstance(v, list):
                raise ValueError
            return v
        if base is dict:
            if isinstance(v, str):
                v = json.loads(v)
            if not isinstance(v, dict):
                raise ValueError
            return v
    except (TypeError, ValueError, json.JSONDecodeError):
        attendu = {bool: "un booléen", int: "un entier", float: "un nombre", str: "un texte",
                   list: "une liste", dict: "un objet"}.get(base, "une valeur valide")
        raise _Invalide(f"« {nom} » doit être {attendu}.")
    return v


def _corps(request):
    """(données, fichiers) d'une requête POST : JSON ou formulaire multipart."""
    ct = (request.content_type or "").lower()
    if ct.startswith("multipart/") or ct == "application/x-www-form-urlencoded":
        return {k: request.POST.get(k) for k in request.POST}, request.FILES
    brut = request.body
    if not brut.strip():
        return None, {}
    try:
        return json.loads(brut), {}
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise _Invalide("Le corps de la requête n'est pas du JSON valide.")


def _lier(route: Route, request, kw_url: dict) -> dict:
    f = route.fonction
    sig = inspect.signature(f)
    try:
        notes = typing.get_type_hints(f)
    except Exception:
        notes = {}
    if request.method == "GET":
        donnees, fichiers = {k: request.GET.get(k) for k in request.GET}, {}
    else:
        donnees, fichiers = _corps(request)
    args = {}
    for nom, p in sig.parameters.items():
        ann = notes.get(nom, p.annotation)
        if nom in kw_url:
            v = kw_url[nom]
        elif nom in fichiers:
            args[nom] = fichiers[nom]
            continue
        elif nom == "payload":
            v = donnees if donnees is not None else (copy.deepcopy(p.default) if p.default is not p.empty else None)
            if v is None:
                raise _Invalide("Corps de requête manquant.")
        elif isinstance(donnees, dict) and nom in donnees:
            v = donnees[nom]
        elif p.default is not p.empty:
            args[nom] = copy.deepcopy(p.default)
            continue
        else:
            raise _Invalide(f"« {nom} » est obligatoire.")
        v = _convertir(v, ann, nom)
        if v is not None and nom in route.bornes:
            mini, maxi = route.bornes[nom]
            if (mini is not None and v < mini) or (maxi is not None and v > maxi):
                if mini is not None and maxi is not None:
                    raise _Invalide(f"« {nom} » doit être compris entre {mini} et {maxi}.")
                raise _Invalide(f"« {nom} » doit être ≥ {mini}." if mini is not None else f"« {nom} » doit être ≤ {maxi}.")
        args[nom] = v
    return args


def _executer(route: Route, request, kw_url):
    try:
        resultat = route.fonction(**_lier(route, request, kw_url))
    except _Invalide as e:
        return json_reponse({"detail": str(e)}, 422)
    except HTTPException as e:
        return json_reponse({"detail": e.detail}, e.status_code)
    except Exception:
        log.exception("Erreur sur %s %s", request.method, request.path)
        return json_reponse({"detail": "Erreur interne du serveur."}, 500)
    if isinstance(resultat, HttpResponseBase):
        return resultat
    return json_reponse(resultat, route.statut)


# --------------------------------------------------------------------------- #
# Routes → urlpatterns Django
# --------------------------------------------------------------------------- #
def _chemin_django(chemin: str) -> str:
    """"/api/action/{isin}" → "api/action/<str:isin>"."""
    return re.sub(r"\{(\w+)\}", r"<str:\1>", chemin.lstrip("/"))


def urlpatterns(*routeurs: Routeur) -> list:
    """Une vue Django par chemin (GET et POST sur le même chemin partagent la vue), dans l'ordre déclaré."""
    par_chemin: "OrderedDict[str, dict]" = OrderedDict()
    for r in routeurs:
        for route in r.routes:
            par_chemin.setdefault(route.chemin, {}).setdefault(route.methode, route)

    motifs = []
    for chemin, methodes in par_chemin.items():
        def vue(request, _methodes=methodes, **kw):
            route = _methodes.get(request.method) or (_methodes.get("GET") if request.method == "HEAD" else None)
            if route is None:
                rep = json_reponse({"detail": "Méthode non autorisée."}, 405)
                rep["Allow"] = ", ".join(_methodes)
                return rep
            return _executer(route, request, kw)
        premiere = next(iter(methodes.values())).fonction
        vue.__name__ = premiere.__name__
        vue.__doc__ = premiere.__doc__
        motifs.append(django_path(_chemin_django(chemin), csrf_exempt(vue), name=premiere.__name__))
    return motifs
