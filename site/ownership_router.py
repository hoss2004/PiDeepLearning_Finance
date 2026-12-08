"""Module 3 — Contagion par l'actionnariat (travail d'Amine), en FastAPI.

Portage de l'app Django `bourse_web/ownership` : mêmes moteurs (ownership/engine : graphe des liens entre sociétés,
chocs de cours et leurs causes, prévision de contagion, recherche en profondeur, assistant RAG), mêmes réponses ;
les vues Django et les templates sont remplacés par ces routes JSON et la page /actionnariat.

Les identifiants : ISIN pour une société cotée (TN0001100254), RNE:<n°> ou ORG:<nom> pour les autres sociétés,
FUND:<nom> pour un fonds, PERSON:<nom> pour une personne. Ils peuvent contenir « / » : on les passe donc en
paramètre de requête (?id=…), pas dans le chemin."""
from __future__ import annotations

import math
import re

from django.http import HttpResponse

from investiq.http import HTTPException, Routeur

from ownership import assistant, data
from ownership.labels import plain as _plain

router = Routeur()      # Actionnariat
P = "/api/actionnariat"

SECTIONS = [("owners", "Qui la détient"), ("funds", "Fonds qui détiennent ses actions"),
            ("holdings", "Ce qu'elle détient (participations, filiales)"), ("board", "Conseil et direction"),
            ("roles", "Rôles dans d'autres sociétés"), ("money", "Prêts et garanties"), ("business", "Liens d'affaires"),
            ("auditors", "Commissaires aux comptes"), ("clients", "Clients d'audit"), ("court", "Tribunaux")]
KINDS = {"listed": "Société cotée", "company": "Société", "person": "Personne", "fund": "Fonds d'investissement",
         "issuer": "Émetteur (non coté)", "delisted": "Société radiée", "state": "L'État"}


def clean(o):
    """Copie sûre pour JSON : NaN / inf -> None, nombres numpy -> Python, ensembles -> listes, le reste -> str."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [clean(v) for v in o]
    if isinstance(o, float):
        return None if math.isnan(o) or math.isinf(o) else o
    if isinstance(o, (str, int, bool)) or o is None:
        return o
    if hasattr(o, "item"):
        return clean(o.item())
    if hasattr(o, "isoformat"):
        return o.isoformat()
    return str(o)


_LIBELLES = ("cause", "link", "event", "tie_used", "what", "tie")
_LIENS_FR = {"control (50 % or more, or a subsidiary)": "contrôle (50 % ou plus, ou filiale)",
             "a stake of 20 to 50 %": "participation de 20 à 50 %",
             "a shared board member (seen on rises only)": "administrateur commun (vu sur les hausses seulement)"}


def plain(code) -> str:                                   # libellés du moteur (anglais) -> français
    return _LIENS_FR.get(code) or _plain(code)


def fr(o):
    """Ajoute à côté de chaque code (cause, link, event, tie_used, what) son libellé français : cause -> cause_txt."""
    if isinstance(o, list):
        return [fr(v) for v in o]
    if isinstance(o, dict):
        out = {k: fr(v) for k, v in o.items()}
        for k in _LIBELLES:
            if isinstance(o.get(k), str) and o[k]:
                out[f"{k}_txt"] = plain(o[k])
        return out
    return o


def _st():
    if not data.ready():
        raise HTTPException(503, "Les données du module Actionnariat ne sont pas installées (data/ownership).")
    return data.view_store()


def _known(st, node_id: str):
    if node_id not in st.nodes and node_id not in st.by_node:
        raise HTTPException(404, "Identifiant inconnu")


def _page(rows: list, offset: int, limit: int) -> dict:
    return {"total": len(rows), "offset": offset, "rows": rows[offset:offset + limit]}


# ---- état ------------------------------------------------------------------------------------------------------------
@router.get(f"{P}/etat")
def etat():
    m = data.manifest()
    return clean({"pret": data.ready(), "documents": data.documents_ready(),
                  "donnees": {k: m.get(k) for k in ("exported", "graph_version", "last_price_day", "nodes", "edges")},
                  "profils": assistant.PROFILES, "profil_defaut": assistant.default_profile(),
                  "sections": dict(SECTIONS), "types": KINDS})


# ---- sociétés, personnes, fonds --------------------------------------------------------------------------------------
@router.get(f"{P}/recherche", bornes={"limit": (1, 60)})
def recherche(q: str = "", kind: str = "", limit: int = 12):
    """Recherche par nom, mnémonique ou n° RNE (les fautes de frappe passent)."""
    if not q.strip():
        return {"results": []}
    return clean({"results": _st().find(q, limit=limit, kinds=[kind] if kind else None)})


@router.get(f"{P}/societes")
def societes(sector: str = ""):
    """Les sociétés cotées du graphe, avec le nombre de liens connus."""
    st = _st()
    rows = sorted((r for r in st.nodes.values() if r.get("kind") == "listed"), key=lambda r: r["name"])
    secteurs = sorted({r.get("sector", "") for r in rows} - {""})
    if sector:
        rows = [r for r in rows if r.get("sector") == sector]
    return clean({"secteurs": secteurs, "societes": [{"id": r["node_id"], "name": r["name"], "ticker": r.get("ticker", ""),
                                                       "sector": r.get("sector", ""), "n": st.degree(r["node_id"])} for r in rows]})


@router.get(f"{P}/entite")
def entite(id: str, date: str = "", ended: bool = False):
    """Tout sur une entité : fiche, liens par rubrique, groupe ; pour une cotée aussi les sociétés cotées liées, chocs,
    dividendes, publications et derniers cours."""
    st = _st()
    _known(st, id)
    ov = st.overview(id)
    rubriques = []
    for key, label in SECTIONS:
        res = st.section(id, key, date=date or None, include_ended=ended, limit=80)
        if res.get("n"):
            rubriques.append({"key": key, "label": label, **res})
    out = {"id": id, "overview": ov, "rubriques": rubriques, "groupe": st.group_of(id)}
    if ov.get("kind") == "listed":
        out.update(cotees_liees=st.listed_ties(id, now_only=False), chocs=st.shocks(id).get("shocks", [])[:15],
                   dividendes=st.dividends(id).get("dividends", [])[:10], publications=st.publications(id),
                   cours=data.price_history(id)[-10:][::-1])
    if ov.get("registry_id"):
        out["evenements"] = st.events(id).get("events", [])[:20]
    return clean(fr(out))


@router.get(f"{P}/entite/liens", bornes={"limit": (1, 1000)})
def entite_liens(id: str, section: str, date: str = "", ended: bool = False, limit: int = 40):
    if section not in dict(SECTIONS):
        raise HTTPException(404, f"Rubrique inconnue ({', '.join(dict(SECTIONS))})")
    res = _st().section(id, section, date=date or None, include_ended=ended, limit=limit)
    if "error" in res:
        raise HTTPException(404, res["error"])
    return clean(res)


@router.get(f"{P}/entite/cours")
def entite_cours(id: str, start: str = "", end: str = ""):
    """Cours quotidiens d'une action (clôture officielle, volume y compris les blocs)."""
    _st()
    rows = data.price_history(id, start or None, end or None)
    if not rows:
        raise HTTPException(404, "Pas de cours pour cet identifiant")
    return clean({"id": id, "rows": rows})


@router.get(f"{P}/entite/registre", bornes={"offset": (0, None), "limit": (1, 500)})
def entite_registre(id: str, type: str = "", status: str = "", offset: int = 0, limit: int = 100):
    """Chaque enregistrement de lien d'une entité, un par document (avec la citation)."""
    st = data.store()
    if not data.ready() or id not in st.by_node:
        raise HTTPException(404, "Identifiant inconnu")
    es = [st.edges[k] for k in st.by_node[id]]
    types = sorted({e["type"] for e in es})
    if type:
        es = [e for e in es if e["type"] == type]
    if status:
        es = [e for e in es if e["status"] == status]
    es.sort(key=lambda e: (e["type"], e["date"]))
    from ownership.engine.guide import evidence
    from ownership.labels import doc_name
    from pathlib import Path as _P
    rows = [{"type": e["type"], "type_txt": plain(e["type"]), "status": e.get("status"), "date": e.get("date"),
             "value": e.get("value"), "unit": e.get("unit"),
             "src": e["src"], "src_name": st.name(e["src"]), "dst": e["dst"], "dst_name": st.name(e["dst"]),
             "doc": doc_name(evidence("", e.get("evidence") or "", _P("."))[0]),
             "quote": e["a"].get("quote", ""), "role": e["a"].get("role", "")}
            for e in es[offset:offset + limit]]
    total = len(es)
    return clean({"name": st.name(id), "types": [{"code": t, "txt": plain(t)} for t in types],
                  "total": total, "offset": offset, "rows": rows})


# ---- à travers les sociétés ------------------------------------------------------------------------------------------
@router.get(f"{P}/connexions", bornes={"max_steps": (1, 8)})
def connexions(a: str, b: str, people: bool = True, funds: bool = False, max_steps: int = 6):
    """Les plus courtes chaînes de liens entre deux entités."""
    return clean(_st().connections(a, b, max_steps=max_steps, people=people, funds=funds))


@router.get(f"{P}/paires", bornes={"offset": (0, None), "limit": (1, 2000)})
def paires(link: str = "", status: str = "", offset: int = 0, limit: int = 100):
    """Paires de sociétés cotées liées directement ou par une partie commune."""
    _st()
    rows = data.listed_pairs()
    liens = sorted({r["link"] for r in rows})
    rows = [r for r in rows if (not link or r["link"] == link) and (not status or r["status"] == status)]
    return clean({"liens": [{"code": l, "txt": plain(l)} for l in liens], **_page(rows, offset, limit)})


@router.get(f"{P}/chocs", bornes={"offset": (0, None), "limit": (1, 1000)})
def chocs(direction: str = "", cause: str = "", year: str = "", q: str = "",
          offset: int = 0, limit: int = 60):
    """Chocs de cours (hausse ou baisse brutale) et leur cause lue par l'IA dans les documents de ces jours-là."""
    _st()
    rows = data.all_shocks()
    causes = sorted({r.get("cause", "") for r in rows} - {""})
    qq = q.strip().lower()
    rows = [r for r in rows if (not direction or r["direction"] == direction) and (not cause or r.get("cause") == cause)
            and (not year or r["date"].startswith(year)) and (not qq or qq in r.get("name", "").lower())]
    pg = _page(rows, offset, limit)
    return clean({"causes": [{"code": c, "txt": plain(c)} for c in causes], **pg, "rows": fr(pg["rows"])})


def _float(v, d):
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


@router.get(f"{P}/prevision")
def prevision(company: str, shock: float = -10.0, date: str = ""):
    """Mouvements attendus des sociétés cotées liées quand l'une bouge (choc en %, négatif = baisse) ;
    moyennes mesurées sur les événements passés, avec un intervalle à 95 %."""
    st = _st()
    try:
        res = st.forecast(company, shock_pct=_float(shock, -10.0), date=date or None)
    except Exception as e:
        raise HTTPException(400, f"{type(e).__name__}: {e}") from e
    if "error" in res:
        raise HTTPException(404, res["error"])
    return clean(fr({**res, "transmission": data.passthrough()}))


@router.get(f"{P}/exposition")
def exposition(company: str, direction: str = "down", date: str = ""):
    """Recherche en profondeur : quelles difficultés peuvent atteindre cette société, avec quelle force, et qui bouge
    en ce moment."""
    if direction not in ("down", "up"):
        raise HTTPException(422, "direction : down ou up")
    _st()
    try:
        return clean(data.exposure(company, date or None, direction))
    except ValueError as e:
        raise HTTPException(404, str(e)) from e
    except Exception as e:
        raise HTTPException(400, f"{type(e).__name__}: {e}") from e


@router.get(f"{P}/documents", bornes={"k": (1, 50)})
def documents(q: str, company: str = "", year_from: int | None = None, year_to: int | None = None,
              k: int = 8):
    """Recherche plein texte dans les documents (bulletins BVMT, JORT, états financiers)."""
    from ownership.engine.ask.tools import call
    if not data.documents_ready():
        raise HTTPException(503, "L'index des documents (ask/docs.sqlite) n'est pas installé.")
    args = {"query": q, "company": company or None, "k": k}
    if year_from:
        args["year_from"] = year_from
    if year_to:
        args["year_to"] = year_to
    return clean(call(_st(), "search_documents", args))


# ---- assistant -------------------------------------------------------------------------------------------------------
@router.get(f"{P}/conversations")
def conversations():
    return clean({"conversations": assistant.conversations(), "profils": assistant.PROFILES,
                  "profil_defaut": assistant.default_profile()})


@router.post(f"{P}/conversations", statut=201)
def nouvelle(payload: dict = {}):  # noqa: B006 (copié à chaque requête)
    """{"profile": "none|gpu|cloud", "question": "..."} : démarre une conversation (et pose la question)."""
    try:
        c = assistant.start(payload.get("profile") or None)
        out = {"conversation": c}
        if (payload.get("question") or "").strip():
            out["turn"] = assistant.ask(c["id"], payload["question"])
    except assistant.AssistantError as e:
        raise HTTPException(400, str(e)) from e
    return clean(out)


@router.get(f"{P}/conversations/{{cid}}")
def conversation(cid: str):
    try:
        return clean(assistant.conversation(cid))
    except assistant.AssistantError as e:
        raise HTTPException(404, str(e)) from e


@router.post(f"{P}/conversations/{{cid}}")
def question(cid: str, payload: dict):
    try:
        return clean(assistant.ask(cid, payload.get("question", "")))
    except assistant.AssistantError as e:
        raise HTTPException(400, str(e)) from e


@router.get(f"{P}/conversations/{{cid}}/pdf")
def conversation_pdf(cid: str):
    try:
        contenu = assistant.pdf(cid)
    except assistant.AssistantError as e:
        raise HTTPException(400, f"PDF non créé : {e}") from e
    nom = re.sub(r"[^0-9A-Za-z-]", "", cid)
    return HttpResponse(contenu, content_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="conversation_{nom}.pdf"'})
