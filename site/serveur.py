"""
InvestIQ — serveur du site (FastAPI)
Réutilise le moteur de la démo (demo/moteur.py) : modèle retenu au 06d, RAG du 06c, Black-Litterman du 07.

Lancement :  python -m uvicorn serveur:app --app-dir site --port 8600
Puis ouvrir http://127.0.0.1:8600
"""
from __future__ import annotations

import json
import re
import sys
import threading
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

warnings.filterwarnings("ignore")
ICI = Path(__file__).resolve().parent


def _charger_env():
    """Lit site/.env puis .env à la racine (clés NOM=valeur) sans écraser l'environnement.
    Les clés (GEMINI_API_KEY…) restent hors du code et hors de git (.env est dans .gitignore)."""
    import os
    for f in (ICI / ".env", ICI.parent / ".env"):
        if not f.exists():
            continue
        for ligne in f.read_text(encoding="utf-8-sig").splitlines():
            ligne = ligne.strip()
            if not ligne or ligne.startswith("#") or "=" not in ligne:
                continue
            k, v = ligne.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_charger_env()
sys.path.insert(0, str(ICI.parent / "demo"))
import moteur as m  # noqa: E402
import portefeuille_llm as pl  # noqa: E402
sys.path.insert(0, str(ICI))
import trading as tr  # noqa: E402
import risk_router  # noqa: E402
import macro_router  # noqa: E402
import liquidite_router  # noqa: E402
import ownership_router  # noqa: E402  (module 3 : contagion par l'actionnariat)
import documents_router  # noqa: E402  (module 1 : lire les rapports trimestriels)
import hub_router  # noqa: E402  (hub : relie les modules + assistant unique)

TMM = 0.075                      # taux du marché monétaire 2025 (BCT) : ce que rapporte un placement sans risque
PROFILS = {                      # profil de risque → réglages de l'optimiseur (notebook 07)
    "prudent": {"aversion": 6.0, "poids_max": 0.12},
    "equilibre": {"aversion": 2.5, "poids_max": 0.15},
    "dynamique": {"aversion": 1.0, "poids_max": 0.25},
}

app = FastAPI(title="InvestIQ")
app.include_router(risk_router.router)
app.include_router(macro_router.router)
app.include_router(liquidite_router.router)
app.include_router(ownership_router.router)
app.include_router(documents_router.router)
app.include_router(hub_router.router)


# --------------------------------------------------------------------------- #
# Chargement
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def P() -> m.MoteurPrediction:
    return m.MoteurPrediction()


@lru_cache(maxsize=1)
def MK() -> m.Marche:
    return m.Marche()


_rag = {"moteur": None, "erreur": None}


def _charger_rag():
    try:
        _rag["moteur"] = m.MoteurRAG()
    except Exception as exc:          # pragma: no cover
        _rag["erreur"] = str(exc)


@app.on_event("startup")
def _demarrage():
    for fn in (P, MK, futur, liquidite):
        _safe(fn)
    threading.Thread(target=_charger_rag, daemon=True).start()
    try:
        qw = m.modeles_qwen_ollama()
        if qw:
            threading.Thread(target=lambda: _safe(m.prechauffer, qw[0][0]), daemon=True).start()
    except Exception:
        pass


def _safe(f, *a):
    try:
        f(*a)
    except Exception:
        pass


def _num(x, nd=3):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(x) or np.isinf(x) else round(x, nd)


# --------------------------------------------------------------------------- #
# Données dérivées
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def futur() -> pd.DataFrame:
    f = P().base_futur()
    return pd.concat([f, P().predire(f)], axis=1).set_index("isin", drop=False)


@lru_cache(maxsize=1)
def liquidite() -> pd.DataFrame:
    """Score de liquidité 0-100 (rang de la part de séances échangées et des capitaux moyens)."""
    mk = MK()
    d = pd.DataFrame({"part_seances": mk.echange.mean(), "capitaux_moyens": mk.capitaux.mean()})
    d["score"] = (100 * (d["part_seances"].rank(pct=True) + d["capitaux_moyens"].rank(pct=True)) / 2).round()
    d["niveau"] = np.select([d["score"] >= 70, d["score"] >= 40], ["élevée", "moyenne"], "faible")
    return d


def cours(isin):
    s = MK().prix[isin].dropna() if isin in MK().prix else pd.Series(dtype=float)
    return float(s.iloc[-1]) if len(s) else None


def signal(rend, classe, liq_score):
    """Lecture du signal (information, pas un conseil)."""
    if rend is None:
        return "neutre", "Pas de cours récent"
    if classe == "aucun":
        return "negatif", "Pas de dividende prévu"
    if liq_score is not None and liq_score < 40:
        return "attention", "Liquidité faible"
    if rend >= TMM and classe in ("hausse", "stable"):
        return "favorable", "Rendement au-dessus du TMM"
    if rend >= TMM:
        return "attention", "Rendement élevé, baisse prévue"
    return "neutre", "Rendement sous le TMM"


def resume_action(isin) -> dict:
    f = futur().loc[isin]
    c = cours(isin)
    liq = liquidite().reindex([isin]).iloc[0]
    rend = f["dpa_predit"] / c if c else None
    ton, texte = signal(rend, f["classe_predite"], _num(liq["score"], 0))
    return {
        "isin": isin, "nom": f["societe"], "cours": _num(c, 2),
        "dernier_dividende": _num(f["dpa_prec"]), "dividende_prevu": _num(f["dpa_predit"]),
        "tendance": f["classe_predite"], "confiance": _num(f["proba_max"], 2),
        "rendement": _num(rend, 4), "liquidite": _num(liq["score"], 0), "liquidite_niveau": liq["niveau"],
        "signal": ton, "signal_texte": texte,
    }


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
@app.get("/api/marche")
def api_marche():
    N = P().dernier_exercice
    actions = sorted((resume_action(i) for i in futur().index), key=lambda a: -(a["rendement"] or -1))
    pr = P().predictions_06d
    mod = pr[(pr["modele"] == P().notice["modele"])].dropna(subset=["dpa"])
    naif = pr[pr["modele"].str.contains("an dernier")].dropna(subset=["dpa"])
    tous = MK().noms.dropna()
    return {
        "dernier_exercice": N, "exercice_prevu": N + 1, "tmm": TMM,
        "date_cours": f"{MK().prix.index.max():%d/%m/%Y}",
        "nb_actions_cotees": int(MK().prix.shape[1]), "nb_previsions": len(actions),
        "nb_passages": 33637, "nb_favorables": sum(a["signal"] == "favorable" for a in actions),
        "modele": P().notice["modele"], "nb_exemples": P().notice["nombre_exemples"],
        "controle": {"tendance_juste": _num((mod["classe"] == mod["classe_predite"]).mean(), 3),
                     "erreur_modele": _num((mod["dpa_predit"] - mod["dpa"]).abs().mean()),
                     "erreur_naive": _num((naif["dpa_predit"] - naif["dpa"]).abs().mean()),
                     "nb": int(len(mod))},
        "actions": actions,
        "toutes_cotees": [{"isin": i, "nom": n, "prevision": i in futur().index} for i, n in tous.items()],
    }


@app.get("/api/action/{isin}")
def api_action(isin: str, horizon: int = Query(3, ge=1, le=5), croissance: float | None = Query(None, ge=-0.9, le=2)):
    if isin not in futur().index:
        raise HTTPException(404, "Pas de prévision pour cette action (aucun dividende récent connu).")
    ligne = P().base_futur()
    ligne = ligne[ligne["isin"] == isin]
    traj = P().trajectoires(ligne, horizon=horizon, croissance_benefice=croissance)
    c = cours(isin)
    base = resume_action(isin)
    if croissance is not None:                     # le scénario change aussi le signal de l'année 1
        rend1 = traj["central"].iloc[0] / c if c else None
        base.update({"dividende_prevu": _num(traj["central"].iloc[0]), "tendance": traj["classe"].iloc[0],
                     "confiance": _num(traj["confiance"].iloc[0], 2), "rendement": _num(rend1, 4)})
        base["signal"], base["signal_texte"] = signal(rend1, traj["classe"].iloc[0], base["liquidite"])

    div = P().dividendes[(P().dividendes["isin"] == isin) & P().dividendes["dpa"].notna()]
    div = div.sort_values("exercice").drop_duplicates("exercice", keep="last")
    hist = [{"exercice": int(r.exercice), "dpa": _num(r.dpa), "confiance": r.confiance,
             "citation": (str(r.citation)[:220] if pd.notna(r.citation) else None),
             "bulletin": (str(r.bulletin_source) if pd.notna(r.bulletin_source) else None),
             "page": (int(r.page_source) if pd.notna(r.page_source) else None),
             "paiement": (str(r.date_paiement) if pd.notna(r.date_paiement) else None)} for r in div.itertuples()]

    px = MK().prix[isin].dropna() if isin in MK().prix else pd.Series(dtype=float)
    hebdo = px.resample("W").last().dropna()
    l0 = ligne.iloc[0]
    expl = explications(l0, traj, base, c)
    return {
        **base,
        "variation_cours_annee": _num(px.iloc[-1] / px.iloc[0] - 1, 4) if len(px) > 1 else None,
        "cours_hebdo": [{"d": f"{d:%Y-%m-%d}", "v": _num(v, 3)} for d, v in hebdo.items()],
        "historique": hist,
        "previsions": [{**{k: (_num(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()},
                        "rendement": _num(r["central"] / c, 4) if c else None} for r in traj.to_dict("records")],
        "hypotheses": {"croissance_benefice": _num(croissance if croissance is not None else l0["croissance_benefice"]),
                       "comptes_disponibles": bool(l0["avec_comptes"]),
                       "annees_de_dividende": int(l0["annees_de_dividende"])},
        "explications": expl,
    }


def explications(l, traj, base, c):
    """Pourquoi ce signal : phrases simples tirées des variables du modèle."""
    out = []
    t0 = traj.iloc[0]
    out.append(f"Le modèle prévoit une tendance « {t0['classe']} » pour {int(t0['exercice'])} "
               f"avec {t0['confiance']:.0%} de probabilité.")
    if base["rendement"] is not None:
        diff = base["rendement"] - TMM
        out.append(f"Au cours actuel ({c:.2f} DT), le dividende prévu rapporterait {base['rendement']:.1%} par an, "
                   f"soit {abs(diff):.1%} {'de plus' if diff >= 0 else 'de moins'} que le TMM ({TMM:.1%}).")
    n = int(l["annees_de_dividende"])
    if n >= 3:
        out.append(f"La société a versé un dividende {n} années d'affilée : un historique régulier.")
    elif n <= 1:
        out.append("Historique de dividende court ou irrégulier : la prévision est moins sûre.")
    if pd.notna(l["evolution_dpa_prec"]):
        out.append(f"Dernière évolution du dividende : {l['evolution_dpa_prec']:+.0%}.")
    if pd.notna(l["croissance_benefice"]):
        out.append(f"Croissance du bénéfice retenue : {l['croissance_benefice']:+.0%} "
                   "(hypothèse « comme le dernier exercice », modifiable).")
    else:
        out.append("États financiers récents non disponibles : la prévision repose sur l'historique du dividende.")
    if base["liquidite"] is not None and base["liquidite"] < 40:
        out.append("Action peu échangée : acheter ou revendre peut prendre du temps et faire bouger le cours.")
    larg = traj.iloc[-1]
    out.append(f"Incertitude : en {int(larg['exercice'])}, le dividende pourrait se situer entre "
               f"{larg['bas']:.3f} et {larg['haut']:.3f} DT (8 cas sur 10).")
    return out


@app.post("/api/portefeuille")
def api_portefeuille(montant: float = Body(100_000), profil: str = Body("equilibre"),
                     panier: list[str] = Body(default=[]), horizon: int = Body(3), objectif: str = Body("equilibre"),
                     exclure_secteurs: list[str] = Body(default=[]), exclure_societes: list[str] = Body(default=[]),
                     inclure_societes: list[str] = Body(default=[])):
    return calculer_portefeuille(montant, profil, panier, horizon, objectif, exclure_secteurs, exclure_societes,
                                 inclure_societes)


def calculer_portefeuille(montant=100_000, profil="equilibre", panier=(), horizon=3, objectif="equilibre",
                          exclure_secteurs=(), exclure_societes=(), inclure_societes=()):
    reg = PROFILS.get(profil, PROFILS["equilibre"])
    pred = futur()[["societe", "dpa_predit", "confiance", "proba_max"]].copy()
    noms = pred["societe"]
    impose = [i for i in pred.index if noms[i] in set(inclure_societes)]
    panier = list(dict.fromkeys(list(panier) + impose))
    exclus = [i for i in pred.index if pl.secteur(noms[i]) in set(exclure_secteurs) or noms[i] in set(exclure_societes)]
    pred = pred.drop(index=exclus)
    if len(panier) >= 3:                           # l'investisseur a choisi ses actions
        pred = pred.loc[[i for i in panier if i in pred.index]]
        univ, _ = MK().univers(pred, 0, 0.0)
    else:
        univ, _ = MK().univers(pred, 20_000, 0.5)
        manquants = [i for i in panier if i in pred.index and i not in univ.index]
        if manquants:                              # sociétés imposées mais peu liquides : on les garde quand même
            u2, _ = MK().univers(pred.loc[manquants], 0, 0.0)
            univ = pd.concat([univ, u2])
    if len(univ) < 3:
        raise HTTPException(400, "Il faut au moins 3 actions avec un cours et un dividende prévu "
                                 "(trop d'exclusions ?).")
    isins = list(univ.index)
    sigma, _ = MK().covariance(isins)
    BL = m.black_litterman(univ, sigma, reg["aversion"], 0.05, TMM)
    if objectif == "dividendes":                   # le plus de dividendes, sans dépasser le risque à poids égaux
        w = m.optimiser(univ["rendement_dividende"].values, sigma, "dividende_max", reg["poids_max"])
    else:
        w = m.optimiser(BL["rendement_BL"].values, sigma, "utilite", reg["poids_max"], aversion=reg["aversion"],
                        taux_sans_risque=TMM)
    car = m.caracteristiques(w, BL["rendement_BL"].values, sigma, univ["rendement_dividende"].values, TMM)
    lignes, revenus = [], np.zeros(horizon)
    base_f = P().base_futur().set_index("isin")
    for isin, wi in zip(isins, w):
        if wi < 0.005:
            continue
        nb = int(np.floor(montant * wi / univ.loc[isin, "cours"]))
        traj = P().trajectoires(base_f.loc[[isin]].reset_index(), horizon=horizon, n=1)["central"].values
        revenus += nb * traj
        f = futur().loc[isin]
        lignes.append({"isin": isin, "nom": univ.loc[isin, "nom"], "poids": _num(wi, 4),
                       "secteur": pl.secteur(f["societe"]), "cours": _num(univ.loc[isin, "cours"], 2), "actions": nb,
                       "investi": _num(nb * univ.loc[isin, "cours"], 0), "dividende_prevu": _num(univ.loc[isin, "dpa_predit"]),
                       "dernier_dividende": _num(f["dpa_prec"]), "tendance": f["classe_predite"],
                       "confiance": _num(f["proba_max"], 3), "rendement": _num(univ.loc[isin, "rendement_dividende"], 4)})
    lignes.sort(key=lambda x: -x["poids"])
    investi = sum(x["investi"] for x in lignes)
    N = P().dernier_exercice
    return {"profil": profil, "objectif": objectif, "montant": montant, "investi": investi,
            "reste": _num(montant - investi, 0), "exclusions": list(exclure_secteurs) + list(exclure_societes),
            "secteurs": {s: _num(sum(l["poids"] for l in lignes if l["secteur"] == s), 4)
                         for s in sorted({l["secteur"] for l in lignes})},
            "rendement_attendu": _num(car["rendement attendu"], 4), "risque": _num(car["risque (volatilité)"], 4),
            "dont_dividendes": _num(car["dont dividendes"], 4), "nb_actions": len(lignes), "lignes": lignes,
            "revenus": [{"exercice": N + 1 + k, "dividendes": _num(v, 0)} for k, v in enumerate(revenus)]}


# --------------------------------------------------------------------------- #
# Portefeuille + LLM + RAG (logique du notebook 07b)
# --------------------------------------------------------------------------- #
def _llm():
    qw = m.modeles_qwen_ollama()
    if not qw:
        raise HTTPException(503, "Ollama ne répond pas : lancez l'application Ollama.")
    return qw[0][0]


def _rag_pret():
    if _rag["moteur"] is None:
        raise HTTPException(503, _rag["erreur"] or "L'index des bulletins se charge encore (environ 1 minute).")
    return _rag["moteur"]


@app.post("/api/portefeuille/comprendre")
def api_comprendre(demande: str = Body(..., embed=True)):
    """① La phrase de l'investisseur → paramètres vérifiés (le calcul se fait ensuite par /api/portefeuille)."""
    noms = sorted(set(MK().noms.dropna()) | set(futur()["societe"]))
    res = pl.comprendre(_llm(), demande, noms)
    res["llm"] = _llm()
    return res


@app.post("/api/portefeuille/expliquer")
def api_expliquer(portefeuille: dict = Body(..., embed=True)):
    """③ Explication du portefeuille calculé, avec extraits RAG et vérification des nombres (NDJSON)."""
    llm, R, N = _llm(), _rag_pret(), P().dernier_exercice
    extraits = pl.extraits_dividende(R, portefeuille, N)
    faits = pl.faits(portefeuille, N, {e["nom"]: e["n"] for e in extraits})
    ext_txt = "\n\n".join(f"[{e['n']}] ({e['societe']}, bulletin du {e['date']}, page {e['page']})\n{e['texte']}"
                          for e in extraits)

    def flux():
        yield json.dumps({"type": "sources", "sources": extraits, "faits": faits, "llm": llm}, ensure_ascii=False) + "\n"
        texte = ""
        try:
            for morceau in m.repondre_flux(llm, f"Tableau de faits :\n{faits}\n\nExtraits des bulletins :\n{ext_txt}\n\n"
                                                "Explique ce portefeuille.", 420, systeme=pl.systeme_explication(N)):
                texte += morceau
                yield json.dumps({"type": "texte", "t": morceau}, ensure_ascii=False) + "\n"
        except Exception as exc:
            yield json.dumps({"type": "erreur", "t": str(exc)}, ensure_ascii=False) + "\n"
            return
        fid, non = pl.verifier(texte, faits, ext_txt)
        yield json.dumps({"type": "controle", "fidelite": round(fid, 3), "non_verifies": non,
                          "cite_source": bool(re.search(r"\[\d\]", texte))}) + "\n"

    return StreamingResponse(flux(), media_type="application/x-ndjson")


@app.post("/api/portefeuille/veille")
def api_veille(societes: list[str] = Body(..., embed=True)):
    """④ Veille des risques : une alerte par société, envoyée dès qu'elle est prête (NDJSON)."""
    llm, R = _llm(), _rag_pret()

    def flux():
        for nom in societes[:8]:
            try:
                yield json.dumps({"type": "alerte", **pl.veiller(llm, R, nom)}, ensure_ascii=False) + "\n"
            except Exception as exc:
                yield json.dumps({"type": "alerte", "societe": nom, "niveau": "erreur", "resume": str(exc),
                                  "sources": []}, ensure_ascii=False) + "\n"

    return StreamingResponse(flux(), media_type="application/x-ndjson")


# --------------------------------------------------------------------------- #
# Marché : bougies (ouverture, plus haut, plus bas, clôture, volume)
# --------------------------------------------------------------------------- #
def _trading_pret():
    if not tr.disponible():
        raise HTTPException(503, "Données de marché absentes : lancez « python telecharger_trading.py ».")


@app.get("/api/marche/liste")
def api_marche_liste():
    _trading_pret()
    prev = futur()
    actions = []
    for a in tr.liste():
        a = dict(a)
        if a["isin"] in prev.index:                    # lien avec la prévision du dividende
            a["dividende_prevu"] = _num(prev.loc[a["isin"], "dpa_predit"])
            a["tendance"] = prev.loc[a["isin"], "classe_predite"]
        liq = liquidite().reindex([a["isin"]])["score"].iloc[0] if a["isin"] in liquidite().index else None
        a["liquidite"] = _num(liq, 0)
        actions.append(a)
    t = tr.tunindex()
    return {"tunindex": tr.stats(t), "actions": actions}


@app.get("/api/marche/tunindex")
def api_marche_tunindex():
    _trading_pret()
    t = tr.tunindex()
    return {"nom": "TUNINDEX", "stats": tr.stats(t), "bougies": tr.bougies_json(t)}


@app.get("/api/marche/action/{mnemo}")
def api_marche_action(mnemo: str):
    _trading_pret()
    if mnemo not in tr.societes().index:
        raise HTTPException(404, "Action inconnue")
    d = tr.serie(mnemo)
    s = tr.societes().loc[mnemo]
    c = d["clotures"]
    rep = {"mnemo": mnemo, "isin": s["isin"], "nom": s["nom"], "stats": tr.stats(d["bougies"]), "notes": d["notes"],
           "bougies": tr.bougies_json(d["bougies"]),
           "clotures": [{"time": f"{r.date:%Y-%m-%d}", "value": _num(r.cloture_propre)} for r in c.itertuples()]}
    if s["isin"] in futur().index:
        f = futur().loc[s["isin"]]
        rep["dividende"] = {"prevu": _num(f["dpa_predit"]), "dernier": _num(f["dpa_prec"]), "tendance": f["classe_predite"],
                            "exercice": int(P().dernier_exercice) + 1}
    return rep


@app.get("/api/assistant/etat")
def api_assistant_etat():
    qw = m.modeles_qwen_ollama()
    return {"pret": _rag["moteur"] is not None, "erreur": _rag["erreur"], "llm": qw[0][0] if qw else None}


@app.post("/api/assistant")
def api_assistant(question: str = Body(..., embed=True), societe: str | None = Body(None, embed=True),
                  annee: int | None = Body(None, embed=True)):
    R = _rag["moteur"]
    if R is None:
        raise HTTPException(503, _rag["erreur"] or "L'assistant se charge encore (environ 1 minute).")
    qw = m.modeles_qwen_ollama()
    if not qw:
        raise HTTPException(503, "Ollama ne répond pas : lancez l'application Ollama.")
    societe, annee = societe or detecter_societe(question), annee or detecter_annee_ag(question)
    trouves = R.rechercher(question, k=5, societe=societe, annee_ag=annee)
    if trouves.empty and annee:
        trouves = R.rechercher(question, k=5, societe=societe)
    if trouves.empty and societe:
        trouves = R.rechercher(question, k=5)
    if annee:                                       # rappel explicite pour le LLM
        question = (f"{question}\n(Rappel : le dividende de l'exercice {annee - 1} est décidé par l'assemblée "
                    f"générale de {annee}. Cherche dans les extraits la phrase « au titre de l'exercice {annee - 1} ».)")

    def flux():
        sources = [{"n": n, "societe": r["societe"], "date": f"{r['date']:%d/%m/%Y}", "page": int(r["page"]),
                    "bulletin": r["bulletin"], "score": round(float(r["score"]), 2), "texte": r["texte"][:600]}
                   for n, (_, r) in enumerate(trouves.iterrows(), start=1)]
        yield json.dumps({"type": "sources", "sources": sources, "llm": qw[0][0]}, ensure_ascii=False) + "\n"
        if trouves.empty:
            yield json.dumps({"type": "texte", "t": "Je n'ai trouvé aucun extrait pour cette question."}) + "\n"
            return
        try:
            for morceau in m.repondre_flux(qw[0][0], R.construire_prompt(question, trouves)):
                yield json.dumps({"type": "texte", "t": morceau}, ensure_ascii=False) + "\n"
        except Exception as exc:
            yield json.dumps({"type": "erreur", "t": str(exc)}, ensure_ascii=False) + "\n"

    return StreamingResponse(flux(), media_type="application/x-ndjson")


@lru_cache(maxsize=1)
def _noms_societes():
    noms = set(P().dividendes["societe"].dropna()) | set(MK().noms.dropna())
    return sorted(((m.normaliser(n), n) for n in noms if len(m.normaliser(n)) >= 3), key=lambda x: -len(x[0]))


def detecter_societe(question: str):
    """Nom de société cité dans la question (le plus long qui correspond), pour filtrer les extraits."""
    q = f" {m.normaliser(question)} "
    for n, nom in _noms_societes():
        if f" {n} " in q:
            return nom
    return None


def detecter_annee_ag(question: str):
    """« exercice 2024 » → assemblée générale de 2025."""
    import re
    r = re.search(r"exercice\s*(20\d\d)", question, re.I)
    return int(r.group(1)) + 1 if r else None


# --------------------------------------------------------------------------- #
# Pages du site
# --------------------------------------------------------------------------- #
app.mount("/static", StaticFiles(directory=ICI / "static"), name="static")
_PAS_DE_CACHE = {"Cache-Control": "no-store"}                                    # toujours la dernière version


def _page(nom):
    return FileResponse(ICI / nom, headers=_PAS_DE_CACHE)


@app.get("/")
def index():
    return _page("index.html")


@app.get("/dividendes")
def page_dividendes():
    return _page("dividendes.html")


@app.get("/portefeuille")
def page_portefeuille():
    return _page("portefeuille.html")


@app.get("/marche")
def page_marche():
    return _page("marche.html")


@app.get("/assistant")
def page_assistant(q: str = ""):
    """L'assistant est désormais unique et présent sur toutes les pages : on l'ouvre sur l'accueil,
    en gardant la question éventuelle (anciens liens /assistant?q=…)."""
    from urllib.parse import quote
    from fastapi.responses import RedirectResponse
    return RedirectResponse("/?chat=1" + (f"&q={quote(q)}" if q.strip() else ""))


@app.get("/module/{n}")
def page_module(n: int):
    if not 1 <= n <= 9:
        raise HTTPException(404, "Module inconnu")
    return _page("module.html")


@app.get("/risk")
def page_risk():
    return _page("risk.html")


@app.get("/macro")
def page_macro():
    return _page("macro.html")


@app.get("/action/{isin}")
def page_action(isin: str):
    return _page("action.html")


@app.get("/actionnariat")
def page_actionnariat():
    return _page("actionnariat.html")


@app.get("/documents")
def page_documents():
    return _page("documents.html")
