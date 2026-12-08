"""Hub InvestIQ : relie tous les modules autour d'une même action (ISIN).

Une action = un ISIN commun à tous les modules :
  dividendes (prévision)  ·  marché (cours, bougies)  ·  liquidité (temps pour vendre)  ·
  actionnariat (qui la détient, contagion, chocs)  ·  risque IA (ticker BVMT)  ·  macro BCT (contexte).

  GET  /api/hub/action/{isin}          fiche 360° : tous les modules + un verdict lisible
  GET  /api/hub/risque/{isin}          risque IA (plus lent, chargé à part)
  POST /api/hub/portefeuille/controle  contrôle croisé d'un portefeuille (liquidité, groupes, contagion, risque)
  POST /api/chat                       l'assistant unique : comprend la question et interroge le bon module
"""
from __future__ import annotations

import json
import re
import threading
import time
from functools import lru_cache

from django.http import StreamingHttpResponse

from investiq.http import HTTPException, Routeur

router = Routeur()      # Hub


def S():
    """Le module serveur (import tardif : serveur importe ce routeur)."""
    import serveur
    return serveur


def _p(x, nd=1):
    """0.0733 -> « 7,3 % »"""
    return f"{x * 100:.{nd}f} %".replace(".", ",") if x is not None else "—"


def _v(x):
    return str(x).replace(".", ",") if x is not None else "?"


def _n(x, nd=3):
    return S()._num(x, nd)


# --------------------------------------------------------------------------- #
# Identité d'une action dans chaque module
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _annuaire() -> dict:
    """isin -> {isin, mnemo, nom} à partir du marché (trading) et des prévisions."""
    s = S()
    out = {}
    try:
        for a in s.tr.liste():
            out[a["isin"]] = {"isin": a["isin"], "mnemo": a["mnemo"], "nom": a["nom"], "marche": a}
    except Exception:
        pass
    try:                                              # sociétés cotées connues du graphe d'actionnariat
        st = s.ownership_router.data.view_store()
        for nid, r in st.nodes.items():
            if r.get("kind") == "listed" and str(nid).startswith("TN"):
                a = out.setdefault(nid, {"isin": nid, "mnemo": r.get("ticker") or None, "nom": r.get("name") or nid,
                                         "marche": None})
                if r.get("name"):                     # nom du graphe (souvent plus propre que celui du marché)
                    a.setdefault("alias", set()).update({a["nom"], r["name"]})
                    a["nom"] = r["name"]
                    a["mnemo"] = a.get("mnemo") or r.get("ticker") or None
    except Exception:
        pass
    try:
        for isin, nom in s.futur()["societe"].items():
            out.setdefault(isin, {"isin": isin, "mnemo": None, "nom": nom, "marche": None})
            out[isin]["nom_prevision"] = nom
    except Exception:
        pass
    return out


@lru_cache(maxsize=1)
def _risk_tickers() -> set:
    try:
        return {t["ticker"] for t in S().risk_router.api_risk_tickers()["tickers"]}
    except Exception:
        return set()


def _ticker_liq(isin):
    try:
        e = S().liquidite_router._ready_engine()
        ins = e.by_isin.get(isin)
        return ins["ticker"] if ins and ins["ticker"] in e.meta else None
    except Exception:
        return None


def _mnemo(isin):
    a = _annuaire().get(isin) or {}
    if a.get("mnemo"):
        return a["mnemo"]
    try:
        st = S().ownership_router.data.view_store()
        return (st.nodes.get(isin) or {}).get("ticker") or None
    except Exception:
        return None


_GENERIQUES = {"HOLDING", "BANK", "BANQUE", "TUNISIE", "TUNISIENNE", "TUNISIEN", "GROUP", "GROUPE", "SOCIETE", "INDUSTRIES",
               "ASSURANCES", "ASSURANCE", "LEASING", "INTERNATIONAL", "INTERNATIONALE", "GENERALE", "COMPAGNIE", "SICAF",
               "FACTORING", "INDUSTRIELLE", "NOUVELLE", "MODERNE", "ARABE", "UNION", "CREDIT", "DEVELOPPEMENT", "IMMOBILIERE",
               "TELECOM", "AUTOMOBILES", "CITY", "CARS", "CEMENT", "CIMENTS", "PLACEMENT", "PLACEMENTS", "FINANCE", "CAPITAL",
               "INVEST", "TECHNOLOGIES", "SERVICES", "COMMERCE", "MAGHREB", "TUNIS", "HANNIBAL", "AMEN", "UNIVERSAL"}


@lru_cache(maxsize=1)
def _mots_distinctifs() -> dict:
    """Mot propre à une seule société cotée (ATTIJARI, POULINA, DELICE…) -> ISIN."""
    s = S()
    vu = {}
    for isin, a in _annuaire().items():
        for nom in ({a.get("nom"), a.get("nom_prevision")} | a.get("alias", set())) - {None}:
            for mot in s.m.normaliser(nom).split():
                if len(mot) >= 4 and mot not in _GENERIQUES:
                    vu.setdefault(mot, set()).add(isin)
    return {m_: next(iter(v)) for m_, v in vu.items() if len(v) == 1}


def resoudre_tous(texte: str) -> list:
    """Toutes les sociétés cotées citées dans un texte (dans l'ordre d'apparition)."""
    s = S()
    t = f" {s.m.normaliser(texte)} "
    trouves = {}
    for isin, a in _annuaire().items():
        for nom in ({a.get("nom"), a.get("nom_prevision")} | a.get("alias", set())) - {None}:
            nn = s.m.normaliser(nom)
            k = t.find(f" {nn} ")
            if len(nn) >= 3 and k >= 0:
                trouves.setdefault(isin, k)
    for mot, isin in _mots_distinctifs().items():
        k = t.find(f" {mot} ")
        if k >= 0:
            trouves.setdefault(isin, k)
    return [i for i, _ in sorted(trouves.items(), key=lambda x: x[1])]


# Mots portés par plusieurs sociétés cotées : celle qu'on désigne quand le mot est employé seul
_PAR_DEFAUT = {"ATTIJARI": "ATTIJARI BANK", "ATTUARI": "ATTIJARI BANK", "MAGHREBIA": "ASSURANCES MAGHREBIA"}


def resoudre(texte: str):
    """Nom, mnémonique ou ISIN cité dans un texte -> ISIN (le nom le plus long gagne)."""
    if not texte:
        return None
    s = S()
    t = f" {s.m.normaliser(texte)} "
    A = _annuaire()
    for isin in A:
        if isin in texte.upper():
            return isin
    noms = []
    for isin, a in A.items():
        for nom in ({a.get("nom"), a.get("nom_prevision"), a.get("mnemo")} | a.get("alias", set())) - {None}:
            nn = s.m.normaliser(nom)
            if len(nn) >= 2:
                noms.append((nn, isin))
    for nn, isin in sorted(noms, key=lambda x: -len(x[0])):
        if f" {nn} " in t and (len(nn) >= 3 or nn in ("BH", "AB", "BT", "AL")):
            return isin
    mots = _mots_distinctifs()                        # « Poulina » -> POULINA GP HOLDING, « Délice » -> ...
    for mot in t.split():
        if mot in mots:
            return mots[mot]
        if mot in _PAR_DEFAUT:                        # mot partagé : « Attijari » seul désigne la banque
            for isin, a in A.items():
                if a.get("nom") == _PAR_DEFAUT[mot]:
                    return isin
    nom = s.detecter_societe(texte)
    if nom:
        for isin, a in A.items():
            if nom in (a.get("nom"), a.get("nom_prevision")):
                return isin
    return None


# --------------------------------------------------------------------------- #
# Morceaux de la fiche, un par module (chacun tolère l'absence de son module)
# --------------------------------------------------------------------------- #
def bloc_dividende(isin):
    s = S()
    if isin not in s.futur().index:
        return None
    r = s.resume_action(isin)
    try:
        a = s.api_action(isin, horizon=3, croissance=None)
        r["previsions"] = [{"exercice": p.get("exercice"), "central": p.get("central"), "bas": p.get("bas"),
                            "haut": p.get("haut"), "rendement": p.get("rendement")} for p in a["previsions"]]
        r["historique"] = [{"exercice": h["exercice"], "dpa": h["dpa"]} for h in a["historique"]][-8:]
        r["explications"] = a.get("explications")
    except Exception:
        pass
    return r


def bloc_marche(isin):
    a = (_annuaire().get(isin) or {}).get("marche")
    if not a:
        return None
    keep = ("mnemo", "dernier", "date", "variation_jour", "variation_an", "plus_haut_an", "plus_bas_an",
            "volume_moyen", "capitaux_moyens", "bougies_recentes")
    return {k: a.get(k) for k in keep if k in a} | {k: v for k, v in a.items() if k.startswith("var")}


def bloc_liquidite(isin, montants=(10_000, 50_000, 200_000)):
    tk = _ticker_liq(isin)
    if not tk:
        return None
    e = S().liquidite_router._ready_engine()
    out = []
    for mt in montants:
        try:
            r = e.analyze({tk: float(mt)}, 0.15)
            p = r["positions"][0]
            out.append({"montant": mt, "seances_median": p["sessions_p50"], "seances_p90": p["sessions_p90"],
                        "vendu_1": _n(p["p_exit"]["1"], 1), "vendu_5": _n(p["p_exit"]["5"], 1),
                        "vendu_10": _n(p["p_exit"]["10"], 1), "echange_jour": _n(p["forecast_daily_value_tnd"], 0),
                        "freq": _n(p.get("freq"), 2), "date": r.get("as_of_date")})
        except Exception:
            continue
    return {"ticker": tk, "scenarios": out} if out else None


def contagion_de(isin, pct=-10.0, st=None) -> list:
    """Sociétés cotées touchées quand `isin` bouge de `pct` % de plus que le marché (effets moyens sur 6 séances)."""
    s = S()
    try:
        st = st or s.ownership_router.data.view_store()
        f = st.forecast(isin, shock_pct=float(pct))
        return [{"nom": x.get("company"), "id": x.get("id"), "effet": x.get("expected_move_pct_6_days"),
                 "bas": (x.get("range_95_pct") or [None, None])[0], "haut": (x.get("range_95_pct") or [None, None])[1],
                 "lien": s.ownership_router.plain(x.get("tie") or x.get("tie_used") or "")}
                for x in f.get("forecasts", [])][:6]
    except Exception:
        return []


def bloc_actionnariat(isin):
    s = S()
    try:
        data = s.ownership_router.data
        if not data.ready():
            return None
        st = data.view_store()
    except Exception:
        return None
    if isin not in st.nodes:
        return None
    ov = st.overview(isin)
    own = st.section(isin, "owners", limit=6)
    proprietaires = [{"nom": r.get("other"), "id": r.get("other_id"), "type": r.get("other_kind"),
                      "pct": r.get("value") if r.get("unit", "").startswith("%") else None}
                     for r in own.get("rows", own.get("items", []))][:6]
    g = st.group_of(isin) or {}
    ties = st.listed_ties(isin, now_only=True) or {}
    liees = [{"nom": c.get("company"), "id": c.get("id"),
              "lien": s.ownership_router.plain((c.get("reasons") or [{}])[0].get("link", ""))}
             for c in ties.get("listed_companies", [])][:8]
    contagion = contagion_de(isin, -10.0, st)
    try:
        chocs = s.ownership_router.fr(st.shocks(isin).get("shocks", [])[:4])
        chocs = [{"date": c["date"], "sens": c["direction"], "ecart": c.get("move_vs_market_pct"),
                  "cause": c.get("cause_txt") or c.get("cause"), "resume": c.get("summary")} for c in chocs]
    except Exception:
        chocs = []
    return s.ownership_router.clean({
        "secteur": ov.get("sector"), "groupe": {"tete": g.get("top"), "tete_id": g.get("top_id"),
                                               "membres": g.get("n_members"), "cotees": g.get("listed_members")},
        "proprietaires": proprietaires, "liees": liees, "nb_liees": len(ties.get("listed_companies", [])),
        "contagion": contagion, "choc_pct": -10.0, "chocs": chocs, "prochaine_publication": ov.get("next_official_publication"),
        "liens_par_rubrique": ov.get("ties_now_by_section")})


_RISQUE: dict = {}
_RISQUE_VERROU = threading.Lock()


def bloc_risque(isin):
    tk = _mnemo(isin)
    if not tk or tk not in _risk_tickers():
        return None
    if tk in _RISQUE:
        return _RISQUE[tk]
    with _RISQUE_VERROU:                       # le modèle (torch) n'aime pas les appels simultanés
        if tk in _RISQUE:
            return _RISQUE[tk]
        from src.risk_engine import predict_risk
        r = predict_risk(tk)
        d = r.get("risk_data", r)
        out = {"ticker": tk, "date": d.get("as_of_date"), "volatilite": d.get("annualized_vol_pct"),
               "proba_baisse": d.get("calibrated_drawdown_prob"), "niveau": d.get("risk_tier"),
               "regime": d.get("market_regime"), "liquidite": d.get("liquidity_tier"),
               "horizon": d.get("horizon_days")}
        _RISQUE[tk] = out
        return out


# --------------------------------------------------------------------------- #
# Verdict : les modules se répondent
# --------------------------------------------------------------------------- #
def verdict(f: dict) -> list[dict]:
    """Points forts / points d'attention tirés de plusieurs modules à la fois (information, pas conseil)."""
    S_ = S()
    P = []
    d, l, o, r = f.get("dividende"), f.get("liquidite"), f.get("actionnariat"), f.get("risque")
    if d:
        rd = d.get("rendement")
        if d.get("tendance") == "aucun":
            P.append({"ton": "neg", "module": "Dividendes", "texte": "Le modèle ne prévoit pas de dividende l'an prochain."})
        elif rd is not None and rd >= S_.TMM:
            P.append({"ton": "pos", "module": "Dividendes",
                      "texte": f"Rendement prévu {_p(rd)}, au-dessus du TMM ({_p(S_.TMM)}) : "
                               "le dividende rapporte plus qu'un placement sans risque."})
        elif rd is not None:
            P.append({"ton": "neu", "module": "Dividendes",
                      "texte": f"Rendement prévu {_p(rd)}, sous le TMM ({_p(S_.TMM)})."})
        if d.get("tendance") == "baisse":
            P.append({"ton": "neg", "module": "Dividendes", "texte": "Le modèle prévoit une baisse du dividende."})
    if l and l["scenarios"]:
        sc = next((x for x in l["scenarios"] if x["montant"] == 50_000), l["scenarios"][0])
        n = sc["seances_median"]
        mt = f"{sc['montant']:,.0f}".replace(",", " ")
        if n is not None and n <= 3:
            P.append({"ton": "pos", "module": "Liquidité", "texte": f"{mt} DT se revendent en {n} séance(s) en général."})
        elif n is not None:
            P.append({"ton": "neg" if n > 20 else "neu", "module": "Liquidité",
                      "texte": f"Il faut environ {n} séances pour revendre {mt} DT (plafond 15 % du volume du jour)."})
    if r:
        niv = {"LOW": "faible", "MODERATE": "modéré", "ELEVATED": "élevé", "MEDIUM": "moyen", "HIGH": "élevé"}.get(r.get("niveau"), r.get("niveau"))
        ton = {"LOW": "pos", "HIGH": "neg", "ELEVATED": "neg"}.get(r.get("niveau"), "neu")
        pb = r.get("proba_baisse")
        P.append({"ton": ton, "module": "Risque IA",
                  "texte": f"Risque {niv} sur {r.get('horizon') or 20} séances : volatilité {_v(r.get('volatilite'))} %/an"
                           + (f", probabilité de forte baisse {pb * 100:.0f} %." if pb is not None else ".")})
    if o:
        top = next((p for p in o["proprietaires"] if p.get("pct")), None)
        if top and top["pct"] >= 50:
            P.append({"ton": "neu", "module": "Actionnariat",
                      "texte": f"Contrôlée par {top['nom']} ({top['pct']:.0f} % du capital) : peu de titres flottent."})
        elif top:
            P.append({"ton": "neu", "module": "Actionnariat", "texte": f"Premier actionnaire : {top['nom']} ({top['pct']:.1f} %)".replace(f"{top['pct']:.1f}", f"{top['pct']:.1f}".replace(".", ",")) + "."})
        if o["contagion"]:
            noms = ", ".join(c["nom"] + (f" ({c['effet']:+.1f} % en 6 séances)".replace(".", ",") if c.get("effet") is not None else "")
                             for c in o["contagion"][:3])
            P.append({"ton": "neg", "module": "Contagion",
                      "texte": f"Si elle chute de 10 %, l'effet passe mesurablement à : {noms}."})
        elif o["nb_liees"]:
            P.append({"ton": "neu", "module": "Contagion",
                      "texte": f"Liée à {o['nb_liees']} autre(s) société(s) cotée(s), sans effet de contagion mesurable."})
        bas = [c for c in o["chocs"] if c["sens"] == "down"]
        if bas:
            P.append({"ton": "neg", "module": "Chocs",
                      "texte": f"Dernière chute brutale le {bas[0]['date']} : {bas[0]['cause'] or 'cause inconnue'}."})
    return P


def fiche(isin: str, risque: bool = False) -> dict:
    A = _annuaire()
    if isin not in A:
        try:
            st = S().ownership_router.data.view_store()
            if isin in st.nodes and st.nodes[isin].get("kind") == "listed":
                A[isin] = {"isin": isin, "mnemo": st.nodes[isin].get("ticker"), "nom": st.nodes[isin]["name"], "marche": None}
        except Exception:
            pass
    if isin not in A:
        raise HTTPException(404, "Action inconnue")
    a = A[isin]
    f = {"isin": isin, "nom": a.get("nom"), "mnemo": _mnemo(isin), "risque_disponible": (_mnemo(isin) or "") in _risk_tickers()}
    for k, fn in (("dividende", bloc_dividende), ("marche", bloc_marche), ("liquidite", bloc_liquidite),
                  ("actionnariat", bloc_actionnariat)):
        try:
            f[k] = fn(isin)
        except Exception as e:                    # un module en panne n'empêche pas la fiche
            f[k] = None
            f.setdefault("erreurs", {})[k] = f"{type(e).__name__}: {e}"[:200]
    if risque or (_mnemo(isin) in _RISQUE):
        try:
            f["risque"] = bloc_risque(isin)
        except Exception as e:
            f["risque"] = None
            f.setdefault("erreurs", {})["risque"] = f"{type(e).__name__}: {e}"[:200]
    f["verdict"] = verdict(f)
    f["modules"] = [k for k in ("dividende", "marche", "liquidite", "actionnariat", "risque") if f.get(k)]
    return f


@router.get("/api/hub/action/{isin}")
def api_hub_action(isin: str):
    return fiche(isin.upper())


@router.get("/api/hub/risque/{isin}")
def api_hub_risque(isin: str):
    isin = isin.upper()
    try:
        r = bloc_risque(isin)
    except Exception as e:
        raise HTTPException(503, f"Modèle de risque indisponible : {type(e).__name__}: {e}"[:300]) from e
    if r is None:
        raise HTTPException(404, "Le modèle de risque ne couvre pas cette action.")
    f = fiche(isin)
    return {"risque": r, "verdict": f["verdict"]}


@router.get("/api/hub/recherche")
def api_hub_recherche(q: str = ""):
    s = S()
    n = s.m.normaliser(q)
    out = []
    for isin, a in _annuaire().items():
        noms = " ".join(s.m.normaliser(x) for x in (a.get("nom"), a.get("mnemo"), a.get("nom_prevision"), isin) if x)
        if not n or n in noms:
            mk = a.get("marche") or {}
            out.append({"isin": isin, "nom": a["nom"], "mnemo": a.get("mnemo"), "dernier": mk.get("dernier"),
                        "variation_an": mk.get("variation_an"), "score": noms.find(n) if n else 0})
    out.sort(key=lambda x: (x["score"], x["nom"]))
    return {"resultats": out[:12]}


# --------------------------------------------------------------------------- #
# Contrôle croisé d'un portefeuille
# --------------------------------------------------------------------------- #
@router.post("/api/hub/portefeuille/controle")
def api_hub_controle(lignes: list[dict], risque: bool = False):
    """lignes : [{isin, investi}] (sortie de /api/portefeuille). Croise liquidité, actionnariat et risque."""
    s = S()
    lignes = [l for l in lignes if l.get("isin")][:15]
    if not lignes:
        raise HTTPException(422, "Portefeuille vide.")
    isins = [l["isin"] for l in lignes]
    noms = {l["isin"]: l.get("nom") or (_annuaire().get(l["isin"]) or {}).get("nom", l["isin"]) for l in lignes}
    out = {"lignes": {i: {"nom": noms[i]} for i in isins}, "alertes": []}

    # 1. Liquidité : combien de temps pour tout revendre ?
    try:
        e = s.liquidite_router._ready_engine()
        h = {}
        for l in lignes:
            tk = _ticker_liq(l["isin"])
            if tk and (l.get("investi") or 0) > 0:
                h[tk] = float(l["investi"])
        if h:
            r = e.analyze(h, 0.15)
            par_tk = {p["ticker"]: p for p in r["positions"]}
            for i in isins:
                p = par_tk.get(_ticker_liq(i))
                if p:
                    out["lignes"][i].update(seances=p["sessions_p50"], seances_p90=p["sessions_p90"],
                                            vendu_10=_n(p["p_exit"]["10"], 1))
            out["liquidite"] = {"vendu_1": _n(r["ladder_pct"]["1"], 1), "vendu_5": _n(r["ladder_pct"]["5"], 1),
                                "vendu_10": _n(r["ladder_pct"]["10"], 1),
                                "bloque_10": _n(r.get("trapped_beyond_10_pct"), 1),
                                "goulot": r.get("bottleneck", {}).get("name"),
                                "goulot_seances": r.get("bottleneck", {}).get("sessions_p50")}
            lents = [out["lignes"][i]["nom"] for i in isins if (out["lignes"][i].get("seances") or 0) > 20]
            if lents:
                out["alertes"].append({"module": "Liquidité", "ton": "neg",
                                       "texte": f"Lignes longues à revendre (plus de 20 séances) : {', '.join(lents)}."})
    except Exception as ex:
        out["erreur_liquidite"] = str(ex)[:200]

    # 2. Actionnariat : groupes cachés et liens entre les lignes
    try:
        data = s.ownership_router.data
        if data.ready():
            st = data.view_store()
            groupes = {}
            for i in isins:
                if i in st.nodes:
                    g = st.group_of(i) or {}
                    out["lignes"][i]["groupe"] = g.get("top")
                    if g.get("top"):
                        groupes.setdefault(g["top"], []).append(i)
            poids = {l["isin"]: float(l.get("poids") or 0) for l in lignes}
            caches = [{"groupe": k, "lignes": [noms[i] for i in v], "poids": round(sum(poids[i] for i in v), 4)}
                      for k, v in groupes.items() if len(v) > 1]
            out["groupes"] = caches
            for c in caches:
                out["alertes"].append({"module": "Actionnariat", "ton": "neg",
                                       "texte": f"{' et '.join(c['lignes'])} appartiennent au même groupe ({c['groupe']}) : "
                                                f"{c['poids'] * 100:.0f} % du portefeuille dépend d'un seul actionnaire."})
            liens, vus = [], set()
            for i in isins:
                if i not in st.nodes:
                    continue
                for c in (st.listed_ties(i, now_only=True) or {}).get("listed_companies", []):
                    j = c.get("id")
                    if j in isins and j != i and (j, i) not in vus:
                        vus.add((i, j))
                        liens.append({"a": noms[i], "b": noms[j],
                                      "lien": s.ownership_router.plain((c.get("reasons") or [{}])[0].get("link", ""))})
            out["liens"] = liens
            if liens:
                out["alertes"].append({"module": "Contagion", "ton": "neg",
                                       "texte": f"{len(liens)} lien(s) direct(s) entre vos lignes : une chute de l'une "
                                                "peut se transmettre à l'autre (" + "; ".join(f"{x['a']} ↔ {x['b']}" for x in liens[:3]) + ")."})
    except Exception as ex:
        out["erreur_actionnariat"] = str(ex)[:200]

    # 3. Risque IA (optionnel : plus lent)
    if risque:
        eleve = []
        for i in isins:
            try:
                r = bloc_risque(i)
            except Exception:
                r = None
            if r:
                out["lignes"][i]["risque"] = r["niveau"]
                out["lignes"][i]["volatilite"] = r["volatilite"]
                if r["niveau"] in ("HIGH", "ELEVATED"):
                    eleve.append(noms[i])
        if eleve:
            out["alertes"].append({"module": "Risque IA", "ton": "neg", "texte": f"Risque élevé prévu pour : {', '.join(eleve)}."})

    # 4. Dividendes vs TMM
    try:
        sous = [noms[i] for i in isins if i in s.futur().index and (s.resume_action(i).get("rendement") or 0) < s.TMM]
        if sous:
            out["alertes"].append({"module": "Dividendes", "ton": "neu",
                                   "texte": f"Rendement prévu sous le TMM ({_p(s.TMM)}) : {', '.join(sous)}."})
    except Exception:
        pass
    if not out["alertes"]:
        out["alertes"].append({"module": "Contrôle", "ton": "pos",
                               "texte": "Aucun signal croisé : lignes liquides, pas de groupe commun ni de lien de contagion."})
    return out


# --------------------------------------------------------------------------- #
# L'assistant unique
# --------------------------------------------------------------------------- #
# Questions d'économie (Rapport annuel de la BCT) : elles ne visent pas une société cotée.
_MACRO = (r"\b(inflation|ipc|indice des prix|chomage|chômage|emploi|marche du travail|marché du travail|pib|bct|banque centrale|taux directeur|tmm|budg|dette publique|"
          r"endettement|finances publiques|loi de finances|ressources de l etat|recettes fiscales|depenses publiques|dépenses publiques|deficit|déficit|"
          r"balance commerciale|balance courante|balance des paiements|compte courant|transactions courantes|commerce exterieur|commerce extérieur|echanges exterieurs|échanges extérieurs|exportation|importation|touris|"
          r"transport aérien|transport aerien|dinar|devise|taux de change|masse monétaire|masse monetaire|politique monetaire|politique monétaire|refinancement|secteur bancaire|liquidite bancaire|liquidité bancaire|creances accrochees|créances accrochées|credit .{0,20}economie|crédit .{0,20}économie|"
          r"transferts|investissements directs|ide\b|croissance.{0,18}(economique|économique|du pib|tunisie|20\d\d)|reserves|réserves|bitcoin|tunindex|indice boursier|"
          r"capitalisation boursière|capitalisation boursiere|rapport.{0,20}bct|economie|économie|macro)")

INTENTIONS = [   # (module, motif) — l'ordre compte : le premier qui correspond gagne
    ("portefeuille", r"\b(portefeuille|construi|compose|repartir|répartir|diversifi|investir \d|placer \d|j ai \d|avec \d[\d\s.,]*(k|000|mille|dinars?|dt))"),
    ("actionnariat", r"\b(actionnai|detient|détient|proprietaire|propriétaire|controle|contrôle|groupe|filiale|administrateur|conseil d administration|dirigeant|qui possede|qui possède|lien|lie a|liée|lié)"),
    ("chocs", r"\b((pourquoi|why|3lech|3lach|alech) .{0,40}(baiss|chut|hausse|mont|boug|perd|recul|plong|grimp|bondi|"
              r"effondr|tomb|drop|fall|fell|rose|rise|jump|ta7|tla3|habt)|choc|a bondi|a chute|a chuté)"),
    ("risque", r"\b(risqu|volatil|drawdown|danger|perte|regime|régime)"),
    ("liquidite", r"\b(liquidit|revendre|vendre|sortir|seances?|séances?|combien de temps|facile a vendre)"),
    ("dividende", r"\b(dividende|coupon|distribu|rendement|dpa|assemblee|assemblée|verse|versé)"),
    ("cours", r"\b(cours|prix|cote|vaut|bougie|evolution|évolution|performance|graphique)"),
    ("macro", _MACRO),
    ("synthese", r"\b(parle|presente|présente|analyse|que penses|avis|resume|résume|fiche|360|tout sur|bonne action|interessant|intéressant)"),
]


def plat(texte: str) -> str:
    """Minuscules sans accents ni apostrophes (« baissé » = « baisse ») ; l'arabe garde ses lettres."""
    import unicodedata
    t = unicodedata.normalize("NFKD", (texte or "").lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return " " + re.sub(r"['’`´]", " ", t) + " "


# Contagion : « si X baisse de 10 %, qui est touché ? » dans toutes ses formes (fautes et langues comprises)
_CHOC = (r"([-−]\s*\d+(?:[.,]\d+)?\s*(?:%|٪|pour ?cent|percent)|chut|bai?ss?e|baiss|tomb|perd|perte|recul|plong|effondr|degringol|devisse|crash|drop|fall|fell|los[et]|declin|"
         r"decreas|go(es|ing)? down|plummet|tank|sink|slump|collaps|hausse|monte|grimp|bondi|rise|jump|surge|soar|"
         r"ta7|t7at|habt|hbat|tay7|sa9t|طاح|طيح|هبط|انخفض|ينخفض|تنخفض|سقط|انهار|خسر|تراجع|ارتفع)")
_SI = r"(\bsi\b|\bif\b|\bken\b|\bkan\b|\blw\b|\blou\b|suppos|imagin|en cas|in case|scenari|hypoth|إذا|اذا|لو|في حال)"
_EFFET = (r"(affect|impact|effets? sur|effects? on|happens? to|arrive (a|aux)|touch|consequen|repercu|propag|domino|contagi|contamin|entrain|spill|knock.?on|ripple|"
          r"feel (it|the)|which (compan|stock|share|firm|other)|who (will|would|else|gets?)|qui (d autre|sera|seront|"
          r"va|vont|est|sont)|quelles? (societe|entreprise|action)|les autres|other (compan|stock)|expos|transmet|"
          r"t?a2ath|ta2ather|yt2ather|yta2ather|yetda5al|tetda5al|chkoun ytaa|تتأثر|يتأثر|متأثر|تأثير|عدوى|من سيت)")


def est_contagion(q: str) -> bool:
    t = plat(q)
    if re.search(r"\b(pourquoi|why|3lech|3lach|alech|لماذا|علاش)\b", t):
        return False                               # « pourquoi a-t-elle chuté ? » : ce sont les chocs passés
    if re.search(r"contagi|domino|عدوى|ripple|knock.?on|spill.?over", t):
        return True
    choc = re.search(_CHOC, t)
    return bool(choc and (re.search(_EFFET, t) or re.search(_SI + r".{0,80}" + _CHOC, t)))


def choc_pct(q: str) -> float:
    """Ampleur du choc demandée (en %, négative pour une baisse) ; -10 % par défaut."""
    t = plat(q)
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(%|٪|pour ?cent|pourcent|percent|per cent|pc\b|في المئة|بالمئة|بالمائة)", t)
    v = float(m.group(1).replace(",", ".")) if m else 10.0
    v = min(max(v, 1.0), 90.0)
    hausse = re.search(r"(hausse|monte|grimp|bondi|\brise|jump|surge|soar|\bup\b|tla3|tal3|ارتفع|يرتفع|صعد)", t)
    baisse = re.search(r"(chut|baiss|tomb|perd|recul|plong|effondr|crash|drop|fall|fell|los|declin|ta7|habt|هبط|انخفض|سقط|طاح)", t)
    return v if hausse and not baisse else -v


def intention(q: str, isin):
    t = plat(q)
    if isin and est_contagion(q):
        return "contagion"
    for mod, motif in INTENTIONS:
        if re.search(motif, t):
            if mod == "risque" and not re.search(r"risqu|volatil|drawdown|danger|perte|r[ée]gime", t):
                continue
            if mod in ("actionnariat", "contagion", "chocs", "risque", "liquidite", "cours", "synthese") and not isin:
                if mod == "risque" and re.search(r"pays|economi|économi|inflation|macro", t):
                    return "macro"
                continue
            return mod
    return "synthese" if isin else "bulletins"


def _montant(q: str, defaut=10_000):
    t = q.lower().replace(" ", " ").replace("\xa0", " ")
    m = re.search(r"(\d[\d\s.,]*)\s*(k|mille|000|md|m\b|millions?)?\s*(dinars?|dt|tnd)?", t)
    best = None
    for m in re.finditer(r"(\d[\d .,]*\d|\d)\s*(k|mille|millions?|m)?\b\s*(dinars?|dt|tnd)?", t):
        v = float(re.sub(r"[ .]", "", m.group(1)).replace(",", "."))
        mult = {"k": 1e3, "mille": 1e3, "m": 1e6, "million": 1e6, "millions": 1e6}.get(m.group(2) or "", 1)
        v *= mult
        if 500 <= v <= 1e9 and (m.group(3) or m.group(2) or v >= 1000):
            best = v
            break
    return best or defaut


def _ev(**k):
    return json.dumps(k, ensure_ascii=False, default=str) + "\n"


SYSTEME = ("Tu es l'assistant unique d'InvestIQ (Bourse de Tunis). Tu réponds en français simple, en 3 à 6 phrases, "
           "uniquement à partir des FAITS fournis, qui viennent des modules de la plateforme. Recopie les chiffres tels "
           "quels, n'invente rien, ne calcule rien. Si un fait manque, dis-le. Ne donne jamais d'ordre d'achat ou de "
           "vente : tu informes, tu ne conseilles pas.")


# --------------------------------------------------------------------------- #
# Langues : français, anglais, arabe, derja tunisienne en arabizi
# --------------------------------------------------------------------------- #
_ARABE = re.compile(r"[؀-ۿ]")
_MOTS_TN = set("""chnowa chnouwa chnou chniya chnia chneya kifech kifeh kifach 9adech 9addech qadech gadech bech besh bach
n7eb n7ib nheb n7abb 7abit famma fama mte3 mta3 mte3ha mta3ha mte3ou mte3i 3la 3al chkoun chkun chkon chkoon winou wino
3andi 3andek 3andha 3andou ya3tik y3tik sa7a sahit barcha barsha chwaya chwiya lezem lazem mouch mech mich tawa taw kima
5ater khater 3lech 3lach alech flous flousi floussi dourou yetla3 tla3 tal3et habet habtet 7abet ta7 ta7et ta7t tay7a fou9
nechri nchri nbi3 nbii3 nbi3ha tetba3 yetba3 a7kili e7kili 7kili ahkili 9olli 9oulli nestathmer nesthmer na3mel na3ref
3ayech yesta7a9 yeswa tsawi s7i7 behi bahi ey ih la2 ama w ken kenou walla wela ra2yek rayek ya5i yekhi 5ir khir
el fel fil lel mel 3ad 9bal ba3d chay 7aja haja hedhi hedha hethi hetha houma ahna enti inti nta hiya howa
aslema aslama ahla ahlan salam slm labes labess chbik chbi chbih chnowwa chnoua chnua chnouma chkounou kifesh qaddech
ymalk ymalkha ymalkou ymalek yemlek 3andha 3andhom nchouf nchoufou warini warrini a3tini atini 9oul 9ouli goulli
nheb nhebb nhab neb9a yesser yasser barra mrigel mriguel behy bahy kol kolha kolhom ki kif chouf choufli
tounes tunes elli eli illi lli mta3hom mte3hom fi""".split())
_MOTS_EN = set("""the what whats how is are was were of who whom which my me i have has if falls fall drop drops tell about
risk dividend dividends yield shareholders owners own owns sell selling long portfolio build should does do much many
when why price stock stocks company inflation rate unemployment economy invest want with without banks and or to in on""".split())
_MOTS_FR = set("""le la les des du de un une et est sont quel quelle quels quelles qui que quoi pour sur avec dans je j ai
mon ma mes combien pourquoi comment si chute risque actionnaires revendre dividende portefeuille banques sans parle moi
en au aux ce cette ces ou est-ce tunisie taux chômage prévu prévision donne montre explique""".split())

_SALUT = re.compile(r"(bonjour|bonsoir|salut|coucou|hello|hi|hey|good (morning|evening)|aslema|aslama|ahla|ahlan|"
                    r"salam|slm|labes|ça va|ca va|marhba|مرحبا|السلام عليكم|سلام|أهلا|اهلا|عسلامة)( (bik|bikom|labes|"
                    r"cv|ça va|ca va|there|investiq|عليكم))*")
_ACCUEIL = {
    "fr": "Bonjour ! Je suis l'assistant InvestIQ. Demandez-moi le dividende prévu d'une action, son risque, "
          "qui la possède, combien de temps pour la revendre, ou un chiffre de l'économie tunisienne.",
    "en": "Hello! I'm the InvestIQ assistant. Ask me about a stock's expected dividend, its risk, who owns it, "
          "how long it takes to sell, or a figure on the Tunisian economy.",
    "ar": "مرحبا! أنا مساعد InvestIQ. اسألني عن الأرباح المتوقعة لسهم، أو مخاطره، أو من يملكه، "
          "أو المدة اللازمة لبيعه، أو عن رقم من الاقتصاد التونسي.",
    "tn": "Aslema! Ana l'assistant mta3 InvestIQ. Is2elni 3la el dividende elli metwa9a3 l'action, el risque mte3ha, "
          "chkoun ymalkha, 9adech twalli bech tbi3ha, walla 3la ar9am el iktisad el tounsi.",
}

LANGUE_NOM = {"fr": "français", "en": "anglais", "ar": "arabe", "tn": "derja (arabizi)"}


def detecter_langue(q: str, ui: str = "fr") -> str:
    if _ARABE.search(q or ""):
        return "ar"
    mots = re.findall(r"[a-z0-9']+", (q or "").lower().replace("’", "'"))
    arabizi = sum(1 for w in mots if re.search(r"[a-z][2-9]|[2-9][a-z]", w)
                  and not re.fullmatch(r"\d+(k|m|dt|md|e|er|re|eme|%)?", w))
    tn = sum(1 for w in mots if w in _MOTS_TN) + 2 * arabizi
    en = sum(1 for w in mots if w in _MOTS_EN)
    fr = sum(1 for w in mots if w in _MOTS_FR)
    if tn >= 2 and tn >= en or (tn >= 1 and not en and not fr):
        return "tn"
    if en > fr and en >= 2:
        return "en"
    if fr > en:
        return "fr"
    if en:
        return "en"
    return ui if ui in ("fr", "en", "ar") else "fr"


# Mots d'une autre langue -> mots français que comprend le routage (INTENTIONS, _montant)
_PIVOT = [
    (r"\b(dividends?|payout)\b|أرباح|ارباح|ربح|توزيع|\b(arba7|ribe7|ribh|r?ba7)\b", "dividende"),
    (r"\byield\b|عائد|مردود", "rendement"),
    (r"\b(sell|selling|exit|liquidity|liquid|how long)\b|سيولة|بيع|أبيع|ابيع|نبيع|\b(nbi3\w*|bi3\w*|tetba3|yetba3)\b", "revendre combien de temps"),
    (r"\b(risk|risky|volatil\w*|danger\w*)\b|مخاطر|خطر|تقلب|\b(5atar|khatar|5tar|5atra)\b", "risque"),
    (r"\b(shareholders?|owners?|owns?|owned|controls?|subsidiar\w*|board)\b|مساهم|يملك|يملكها|ملكية|يسيطر|مجموعة|\b(chkoun (ymalk|3andou|mte3)\w*|mola\w*)\b", "actionnaires"),
    (r"\bif .{0,30}\b(falls?|drops?|crash\w*|collapses?)\b|إذا .{0,30}(هبط|انخفض|سقط|انهار)|عدوى|\bken .{0,30}(ta7\w*|habt\w*|tay7\w*|sa9t\w*)", "si chute contagion"),
    (r"\bwhy .{0,40}\b(fell|drop\w*|ris\w*|jump\w*|move\w*)\b|لماذا .{0,30}(ارتفع|انخفض|هبط|تحرك)|\b(3lech|3lach) .{0,30}(ta7|tla3|habt|tal3)", "pourquoi baisse"),
    (r"\b(price|chart|performance|trend)\b|سعر|أداء|\b(soum|9adech yeswa)\b", "cours"),
    (r"\b(inflation|unemployment|gdp|central bank|policy rate|budget|exports?|imports?|economy|economic|tourism|bitcoin)\b|تضخم|بطالة|البنك المركزي|ميزانية|اقتصاد|نمو|صادرات|\b(ghla|chomage|ekonomi\w*|bct)\b", "economie inflation"),
    (r"\b(portfolio|i have \d|invest \d|build me|allocate)\b|محفظة|أستثمر|استثمر|عندي \d|لدي \d|\b(3andi \d|n7eb nestathmer|nestathmer|nest?athmer)\b", "portefeuille j ai"),
    (r"\b(tell me about|analy[sz]\w*|overview|what do you think|summary|profile)\b|حدثني|حدّثني|تحليل|ما رأيك|\b(a7kili|e7kili|7kili|ahkili|9olli 3la|ra2yek)\b", "parle analyse"),
    (r"\b(vot\w*|general meeting|paid|declared)\b|صادق|الجلسة العامة|\b(sadd?9ou|9arrrou)\b", "exercice voté assemblée"),
    (r"\b(compare|together|both)\b|قارن|معا|مع بعض|\b(9aren|m3a ba3dhom)\b", "ensemble"),
]
_ALIAS_AR = {"بولينا": "Poulina", "دليس": "Délice", "ديليس": "Délice", "التجاري بنك": "Attijari", "التجاري": "Attijari",
             "بنك الأمان": "Amen Bank", "البنك الوطني الفلاحي": "BNA", "الشركة التونسية للبنوك": "STB",
             "بنك الإسكان": "BH", "البنك التونسي العربي الدولي": "BIAT", "سوتوفير": "Sotuver", "اسمنت قرطاج": "Carthage Cement",
             "الخطوط التونسية": "Tunisair", "مونوبري": "Monoprix", "شركة صنع المشروبات": "SFBT", "البنك التونسي": "BT",
             "يونيماد": "Unimed", "سيتي كارز": "City Cars", "النقل": "Ennakl", "تلنات": "Telnet", "سوتيبار": "Sotipapier"}


def pivot(q: str, lang: str) -> str:
    """Question + mots-clés français équivalents (pour le routage) + noms latins des sociétés citées en arabe."""
    if lang == "fr":
        return q
    t = q.lower()
    ajout = [fr_ for motif, fr_ in _PIVOT if re.search(motif, t)]
    ajout += [lat for ar_, lat in _ALIAS_AR.items() if ar_ in q]
    t2 = re.sub(r"(\d+)\s*(alf|ألف|الف|آلاف)", lambda m: f"{m.group(1)} 000 dinars", q)
    return t2 + (" " + " ".join(ajout) if ajout else "")


_PRONOMS = (r"\b(elle|il|cette|cet|ce titre|l action|son|sa|ses|leur|it|its|this stock|this one|them|that stock|"
            r"mte3ha|mta3ha|3liha|fiha|hedhi|hiya|hedha)\b|ها\b|هذا السهم|هذه الشركة")

_CONSIGNE = {
    "fr": "Réponds en français simple.",
    "en": "Answer in simple, clear English (translate the French facts; keep figures and company names unchanged).",
    "ar": "أجب باللغة العربية الفصحى المبسّطة (ترجم الحقائق المكتوبة بالفرنسية، واترك الأرقام وأسماء الشركات كما هي).",
    "tn": ("Réponds en derja tunisienne écrite en ARABIZI (lettres latines et chiffres : 3=ع, 7=ح, 9=ق, 5=خ, 2=ء), "
           "exactement comme un Tunisien écrit sur Messenger ; les mots financiers peuvent rester en français "
           "(dividende, rendement, TMM, actionnaire). Garde les chiffres et les noms de sociétés tels quels. "
           "Exemple de ton : « El SFBT, el dividende mte3ha yet9addar b 0,923 DT, ya3ni rendement 7,3 %, chwaya ta7t el TMM. "
           "Ama raw hedha mouch conseil. »"),
}


def systeme(lang: str) -> str:
    return SYSTEME.replace("Tu réponds en français simple, ", "") + " " + _CONSIGNE.get(lang, _CONSIGNE["fr"])


def _gemini_cle():
    try:
        from liquidite_ai import llm_client as lc
        return lc.get_api_key("gemini")
    except Exception:
        import os
        return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


GEMINI_DELAI_S = 12          # sans aucune nouvelle d'un modèle pendant ce délai, on passe au suivant
GEMINI_PAUSE_S = 600         # un modèle qui vient d'échouer n'est plus essayé en premier pendant 10 min
GEMINI_ESSAIS = 2            # au-delà, on passe au LLM local (Ollama) au lieu de faire attendre
_GEMINI = {"client": None, "cle": None, "ok": None, "echecs": {}}
_GEMINI_VERROU = threading.Lock()


def _gemini_client():
    """Client Gemini partagé, avec un délai maximum et sans nouvel essai automatique : un modèle surchargé
    chez Google (erreur 504 après de longues minutes) ne doit pas bloquer l'assistant."""
    from google import genai
    from google.genai import types
    cle = _gemini_cle()
    with _GEMINI_VERROU:
        if _GEMINI["client"] is None or _GEMINI["cle"] != cle:
            _GEMINI["client"] = genai.Client(api_key=cle, http_options=types.HttpOptions(
                timeout=GEMINI_DELAI_S * 1000, retry_options=types.HttpRetryOptions(attempts=1)))
            _GEMINI["cle"] = cle
        return _GEMINI["client"]


# Modèles rapides et stables essayés d'abord ; les plus récents de la liste du module Liquidité viennent ensuite
# (en décembre 2026, gemini-3.5 à 3.8-flash répondaient souvent « 504 Deadline expired » au bout de 18 s).
GEMINI_PREFERES = ["gemini-3.1-flash-lite", "gemini-2.5-flash"]


def _gemini_modeles() -> list[str]:
    """Ordre d'essai : modèle imposé (GEMINI_MODEL), dernier modèle qui a répondu, modèles rapides, puis la liste
    par défaut ; ceux qui ont échoué récemment passent à la fin (retentés seulement si tout le reste échoue)."""
    import os
    try:
        from liquidite_ai.llm_client import DEFAULT_GEMINI_MODELS as defaut
    except Exception:
        defaut = []
    tous = [m_ for m_ in dict.fromkeys([os.environ.get("GEMINI_MODEL"), _GEMINI["ok"], *GEMINI_PREFERES, *defaut]) if m_]
    maintenant = time.time()
    recents = {m_ for m_, t in _GEMINI["echecs"].items() if maintenant - t < GEMINI_PAUSE_S}
    return [m_ for m_ in tous if m_ not in recents] + [m_ for m_ in tous if m_ in recents]


def _morceaux(texte: str):
    """Redécoupe une réponse complète en petits morceaux, pour garder l'affichage progressif dans le chat."""
    for m_ in re.finditer(r"\S+\s*|\s+", texte):
        yield m_.group(0)


def _gemini_flux(prompt: str, sys_: str, max_jetons: int = 900):
    """Réponse de Gemini (utilisée pour la derja et l'arabe quand une clé est configurée).
    La réponse d'un modèle est d'abord reçue en entier : si Gemini s'interrompt en cours de route, on n'envoie pas
    une phrase coupée, on essaie le modèle suivant (puis le LLM local). Une réponse courte arrive en 1 à 3 s."""
    from google.genai import types
    cl = _gemini_client()
    derniere = None
    for mo in _gemini_modeles()[:GEMINI_ESSAIS]:
        texte, fin = "", None
        try:
            # Les modèles Gemini récents « réfléchissent » avant de répondre et ces jetons de réflexion
            # comptent dans max_output_tokens : on ajoute une marge, sinon la réponse est coupée.
            for ch in cl.models.generate_content_stream(
                    model=mo, contents=prompt,
                    config=types.GenerateContentConfig(system_instruction=sys_, temperature=0.3,
                                                       max_output_tokens=max_jetons + 3000)):
                texte += getattr(ch, "text", None) or ""
                if ch.candidates and ch.candidates[0].finish_reason:
                    fin = str(ch.candidates[0].finish_reason)
        except Exception as e:
            derniere = e
            texte = ""
        if texte.strip() and (fin is None or fin.endswith("STOP")):
            _GEMINI["ok"] = mo
            _GEMINI["echecs"].pop(mo, None)
            yield from _morceaux(texte)
            return
        if texte.strip():
            derniere = RuntimeError(f"réponse incomplète de {mo} ({fin})")
        _GEMINI["echecs"][mo] = time.time()
        if _GEMINI["ok"] == mo:
            _GEMINI["ok"] = None
    raise RuntimeError(f"Gemini indisponible ({derniere})")


def moteur_llm(lang: str) -> str:
    """'gemini' pour la derja et l'arabe si une clé existe (meilleur en dialecte), sinon le LLM local (Ollama)."""
    import os
    choix = os.environ.get("INVESTIQ_LLM", "").lower()
    if choix in ("gemini", "ollama"):
        return choix if (choix == "ollama" or _gemini_cle()) else "ollama"
    return "gemini" if lang in ("tn", "ar") and _gemini_cle() else "ollama"


def _faits_fiche(f: dict, focus: str) -> str:
    L = [f"Société : {f['nom']} (ISIN {f['isin']}, mnémonique {f.get('mnemo') or '?'})."]
    d, mk, l, o, r = f.get("dividende"), f.get("marche"), f.get("liquidite"), f.get("actionnariat"), f.get("risque")
    if mk and focus in ("synthese", "cours"):
        L.append(f"[Marché] Dernier cours {mk.get('dernier')} DT le {mk.get('date')} ; variation sur un an "
                 f"{(mk.get('variation_an') or 0) * 100:.1f} %.")
    if d and focus in ("synthese", "dividende", "cours"):
        L.append(f"[Dividendes] Dernier dividende {d.get('dernier_dividende')} DT ; prévu l'an prochain "
                 f"{d.get('dividende_prevu')} DT (tendance {d.get('tendance')}, confiance {d.get('confiance')}) ; "
                 f"rendement prévu {(d.get('rendement') or 0) * 100:.1f} % contre TMM {S().TMM * 100:.1f} %.")
        for p in (d.get("previsions") or [])[:3]:
            L.append(f"[Dividendes] Exercice {p['exercice']} : {p['central']} DT (fourchette {p['bas']} – {p['haut']}).")
    if l and focus in ("synthese", "liquidite"):
        for sc in l["scenarios"]:
            L.append(f"[Liquidité] Revendre {sc['montant']:,.0f} DT : environ {sc['seances_median']} séances en général "
                     f"({sc['seances_p90']} dans un cas défavorable) ; {sc['vendu_1']} % vendu dès la 1re séance, "
                     f"{sc['vendu_10']} % en 10 séances.".replace(",", " "))
    if o and focus in ("synthese", "actionnariat", "contagion", "chocs"):
        if o["proprietaires"]:
            L.append("[Actionnariat] Principaux actionnaires : " + "; ".join(
                f"{p['nom']}" + (f" {p['pct']} %" if p.get('pct') else "") for p in o["proprietaires"][:5]) + ".")
        g = o.get("groupe") or {}
        if g.get("tete"):
            L.append(f"[Actionnariat] Groupe : {g['tete']} ({g.get('membres')} entités, dont {g.get('cotees')} cotée(s)).")
        if o["liees"] and focus != "synthese":
            L.append("[Actionnariat] Sociétés cotées liées : " + "; ".join(f"{x['nom']} ({x['lien']})" for x in o["liees"]) + ".")
        if focus in ("contagion", "synthese"):
            if o["contagion"]:
                pc = o.get("choc_pct", -10.0)
                L.append(f"[Contagion] Si elle {'baisse' if pc < 0 else 'monte'} de {abs(pc):g} % de plus que le marché, "
                         "effets moyens mesurés sur 6 séances : " + "; ".join(
                    f"{c['nom']} {_v(c['effet'])} % (intervalle {_v(c['bas'])} à {_v(c['haut'])} %, lien : {c['lien']})" for c in o["contagion"]) + ".")
            else:
                L.append(f"[Contagion] {o['nb_liees']} société(s) cotée(s) liée(s), mais aucun effet de contagion mesurable sur les chocs passés.")
        if focus in ("chocs", "synthese"):
            for c in o["chocs"][:3]:
                L.append(f"[Chocs] {c['date']} : {'hausse' if c['sens'] == 'up' else 'baisse'} de {c['ecart']} % "
                         f"par rapport au marché ; cause : {c['cause']} — {c['resume']}")
    if r and focus in ("synthese", "risque"):
        niv = {"LOW": "faible", "MODERATE": "modéré", "ELEVATED": "élevé", "MEDIUM": "moyen", "HIGH": "élevé"}.get(r["niveau"], r["niveau"])
        reg = {"NORMAL": "normal", "STRESS": "tendu", "ELEVATED_VOLATILITY": "volatilité élevée"}.get(r["regime"], r["regime"])
        L.append(f"[Risque IA] Risque {niv} sur {r.get('horizon')} séances ; volatilité annualisée prévue {_v(r['volatilite'])} % ; "
                 f"probabilité de forte baisse {_p(r['proba_baisse'])} ; régime de marché {reg}.")
    if focus == "synthese":
        L += [f"[Synthèse] {v['module']} : {v['texte']}" for v in f.get("verdict", [])]
    return "\n".join(L)


def _flux_llm(prompt, max_jetons=320, lang="fr", sys_=None):
    s = S()
    sys_ = sys_ or systeme(lang)
    if moteur_llm(lang) == "gemini":
        try:
            yield _ev(type="moteur", nom="Gemini")
            for mo in _gemini_flux(prompt, sys_, max(900, max_jetons * 3)):
                yield _ev(type="texte", t=mo)
            return
        except Exception as e:                     # repli sur le LLM local
            yield _ev(type="moteur", nom="local", note=str(e)[:160])
    try:
        modele = s._llm()
    except HTTPException as e:
        yield _ev(type="erreur", t=e.detail)
        return
    try:
        for mo in s.m.repondre_flux(modele, prompt, max_jetons=max_jetons if lang == "fr" else int(max_jetons * 1.6), systeme=sys_):
            yield _ev(type="texte", t=mo)
    except Exception as e:
        yield _ev(type="erreur", t=f"LLM : {e}")


def _question_fr(q0: str, lang: str, repli: str) -> str:
    """Le module Macro cherche dans un rapport en français : on lui passe la question traduite en français."""
    if lang == "fr":
        return q0
    sys_ = ("Tu traduis des questions vers le français. Réponds uniquement par la question traduite, "
            "en une seule phrase, sans guillemets ni commentaire. Garde les chiffres et les années.")
    morceaux = []
    for ev in _flux_llm(f"Question : {q0}", max_jetons=80, lang=lang, sys_=sys_):
        e = json.loads(ev)
        if e.get("type") == "texte":
            morceaux.append(e["t"])
        elif e.get("type") == "erreur":
            return repli
    t = re.sub(r"^\s*(question\s*:\s*)", "", "".join(morceaux).strip(), flags=re.I).strip(' "«»')
    return t if 5 < len(t) < 300 else repli


MODULE_NOM = {"dividende": "Dividendes", "liquidite": "Liquidité", "actionnariat": "Actionnariat",
              "contagion": "Contagion", "chocs": "Chocs de cours", "risque": "Risque IA", "cours": "Marché",
              "macro": "Macro BCT", "portefeuille": "Portefeuille", "synthese": "Fiche 360°",
              "bulletins": "Bulletins CMF", "controle": "Contrôle croisé"}


def aiguiller(q0: str, lang: str, focus: str | None = None):
    """Question → (question enrichie pour le routage, ISIN visé, module, sociétés citées)."""
    q = pivot(q0, lang)                                # mots-clés français ajoutés pour le routage
    isin = resoudre(q)
    cite = bool(isin)
    macro_q = re.search(_MACRO, plat(q))
    # « s'est-il renforcé » contient « il » : une question d'économie ne reprend pas la société en cours
    if not isin and focus and not macro_q and re.search(_PRONOMS, q0.lower()):
        isin = focus                                   # « et son dividende ? » : on reste sur la société en cours
    mod = intention(q, isin)
    plusieurs = resoudre_tous(q)
    multi = re.search(r"portefeuille|crois|ensemble|compar|entre| et |,|،| and | w ", q.lower())
    construire = re.search(r"construi|compose|j ai \d|investir \d|placer \d", plat(q))
    if len(plusieurs) >= 2 and multi and not construire and mod != "contagion":
        mod = "controle"
    if not cite and isin and mod in ("macro", "portefeuille", "bulletins"):
        isin = None
    return q, isin, mod, plusieurs


@router.post("/api/chat")
def api_chat(question: str, focus: str | None = None, langue: str = "fr"):
    q0 = (question or "").strip()
    if not q0:
        raise HTTPException(400, "Question vide.")
    s = S()
    lang = detecter_langue(q0, langue)
    if _SALUT.fullmatch(re.sub(r"[\s!?.,؟،👋]+", " ", q0.lower()).strip()):
        def accueil():
            yield _ev(type="route", module="accueil", module_nom="Assistant", isin=None, nom=None,
                      langue=lang, langue_nom=LANGUE_NOM.get(lang, lang))
            yield _ev(type="texte", t=_ACCUEIL.get(lang, _ACCUEIL["fr"]))
            yield _ev(type="fin", duree=0.0)
        return StreamingHttpResponse(accueil(), content_type="application/x-ndjson")
    q, isin, mod, plusieurs = aiguiller(q0, lang, focus)

    def flux():
        t0 = time.time()
        nom = (_annuaire().get(isin) or {}).get("nom") if isin else None
        yield _ev(type="route", module=mod, module_nom=MODULE_NOM.get(mod, mod), isin=isin, nom=nom,
                  langue=lang, langue_nom=LANGUE_NOM.get(lang, lang))

        if mod == "macro":
            yield _ev(type="etape", t="Recherche dans le Rapport annuel 2025 de la BCT…")
            try:
                r = s.macro_router.api_macro_ask(_question_fr(q0, lang, q))
            except Exception as e:
                yield _ev(type="erreur", t=f"Module macro : {e}")
                return
            rep = r.get("reponse") or ""
            if lang == "fr":
                for mot in re.split(r"(\s+)", rep):
                    yield _ev(type="texte", t=mot)
            else:                                      # le module macro répond en français : on traduit
                yield _ev(type="etape", t="Traduction de la réponse…")
                yield from _flux_llm(f"Réponse vérifiée du module Macro BCT (en français) :\n{rep}\n\n"
                                     f"QUESTION de l'utilisateur : {q0}\nRedonne cette réponse fidèlement, sans rien ajouter.",
                                     max_jetons=300, lang=lang)
            pr = r.get("preuve")
            if pr:
                p0 = r.get("primary_page")
                autres = [p for p in (r.get("pages") or []) if p != p0]
                pages = ([p0] + autres) if p0 is not None else (r.get("pages") or [])
                yield _ev(type="sources", sources=[{"titre": "Rapport annuel BCT 2025" + (
                    f" — page(s) {', '.join(map(str, pages[:5]))}" if pages else ""),
                    "texte": (pr if isinstance(pr, str) else json.dumps(pr, ensure_ascii=False))[:400]}])
            yield _ev(type="lien", href="/macro", texte="Ouvrir la page Macro BCT")
            yield _ev(type="fin", duree=round(time.time() - t0, 1))
            return

        if mod == "controle":
            noms = {i: (_annuaire().get(i) or {}).get("nom", i) for i in plusieurs[:15]}
            yield _ev(type="etape", t=f"Contrôle croisé de {len(noms)} actions par tous les modules…")
            lignes = [{"isin": i, "nom": n, "investi": 10_000, "poids": round(1 / len(noms), 4)} for i, n in noms.items()]
            try:
                ctl = api_hub_controle(lignes, True)
            except Exception as e:
                yield _ev(type="erreur", t=f"Contrôle : {e}")
                return
            yield _ev(type="carte", carte="controle", data={"noms": noms, "controle": ctl})
            faits = [f"Actions : {', '.join(noms.values())} (10 000 DT chacune pour la simulation)."]
            for i, x in ctl["lignes"].items():
                faits.append(f"{x['nom']} : revente en {x.get('seances', '?')} séances ; risque IA {x.get('risque', 'non couvert')} ; groupe {x.get('groupe') or '?'}.")
            faits += [f"Contrôle croisé ({a['module']}) : {a['texte']}" for a in ctl["alertes"]]
            yield from _flux_llm("FAITS :\n" + "\n".join(faits) + f"\n\nQUESTION : {q0}\n"
                                 "Explique les risques croisés de ces actions prises ensemble.", lang=lang)
            yield _ev(type="fin", duree=round(time.time() - t0, 1))
            return

        if mod == "portefeuille":
            yield _ev(type="etape", t="Lecture de votre demande…")
            try:
                noms = sorted(set(s.MK().noms.dropna()) | set(s.futur()["societe"]))
                c = s.pl.comprendre(s._llm(), q, noms)
                p = c["parametres"]
                p["montant"] = p.get("montant") or 100_000
                yield _ev(type="etape", t="Optimisation (Black-Litterman) et contrôle croisé des lignes…")
                pf = s.calculer_portefeuille(p["montant"], p["profil"], (), p["horizon"], p["objectif"],
                                             p["exclure_secteurs"], p["exclure_societes"], p["inclure_societes"])
                ctl = api_hub_controle(pf["lignes"], False)
            except HTTPException as e:
                yield _ev(type="erreur", t=e.detail)
                return
            except Exception as e:
                yield _ev(type="erreur", t=f"Portefeuille : {e}")
                return
            yield _ev(type="carte", carte="portefeuille", data={"parametres": p, "pf": {k: pf[k] for k in (
                "montant", "investi", "rendement_attendu", "risque", "dont_dividendes", "lignes", "revenus", "profil", "objectif")},
                "controle": ctl})
            faits = [f"Montant {p['montant']:,.0f} DT, profil {p['profil']}, objectif {p['objectif']}, horizon {p['horizon']} ans.".replace(",", " "),
                     f"Rendement attendu {pf['rendement_attendu']}, dont dividendes {pf['dont_dividendes']}, risque (volatilité) {pf['risque']}."]
            excl = p["exclure_secteurs"] + p["exclure_societes"]
            faits.append("Exclusions demandées et appliquées : " + (", ".join(excl) if excl else "aucune") + ".")
            faits += [f"Ligne : {l['nom']} (secteur {l['secteur']}) {l['poids'] * 100:.1f} % ({l['investi']} DT), dividende prévu {l['dividende_prevu']} DT." for l in pf["lignes"][:8]]
            faits += [f"Contrôle croisé ({a['module']}) : {a['texte']}" for a in ctl["alertes"]]
            yield from _flux_llm("FAITS :\n" + "\n".join(faits) + f"\n\nQUESTION : {q0}\nPrésente ce portefeuille et ses points d'attention.", lang=lang)
            yield _ev(type="lien", href="/portefeuille", texte="Ajuster dans la page Portefeuille")
            yield _ev(type="fin", duree=round(time.time() - t0, 1))
            return

        if mod == "bulletins" or (mod == "dividende" and re.search(r"exercice|vot|assembl|quand|date|pay", q.lower())):
            R = s._rag["moteur"]
            if R is None:
                yield _ev(type="erreur", t=s._rag["erreur"] or "L'index des bulletins se charge encore (environ 1 minute).")
                return
            yield _ev(type="etape", t="Recherche dans 33 637 extraits des bulletins officiels du CMF…")
            societe = nom and s.futur().loc[isin, "societe"] if isin in s.futur().index else s.detecter_societe(q)
            annee = s.detecter_annee_ag(q)
            tr_ = R.rechercher(q, k=5, societe=societe, annee_ag=annee)
            if tr_.empty and societe:
                tr_ = R.rechercher(q, k=5, societe=societe)
            if tr_.empty:
                tr_ = R.rechercher(q, k=5)
            yield _ev(type="sources", sources=[{"titre": f"{r['societe']} — bulletin du {r['date']:%d/%m/%Y}", "page": int(r["page"]),
                                                "texte": r["texte"][:400]} for _, r in tr_.iterrows()])
            if lang == "fr":
                try:
                    for mo in s.m.repondre_flux(s._llm(), R.construire_prompt(q0, tr_)):
                        yield _ev(type="texte", t=mo)
                except Exception as e:
                    yield _ev(type="erreur", t=str(e))
            else:
                yield from _flux_llm(R.construire_prompt(q0, tr_) + f"\n\n({_CONSIGNE[lang]})", max_jetons=400, lang=lang)
            if isin:
                yield _ev(type="lien", href=f"/action/{isin}", texte=f"Fiche 360° de {nom}")
            yield _ev(type="fin", duree=round(time.time() - t0, 1))
            return

        # --- Questions sur une société : on interroge les modules concernés puis le LLM rédige
        yield _ev(type="etape", t=f"Interrogation des modules pour {nom}…")
        try:
            f = fiche(isin, risque=mod in ("risque", "synthese"))
        except Exception as e:
            yield _ev(type="erreur", t=f"{e}")
            return
        if mod == "liquidite":
            mt = _montant(q, 0)
            if mt:
                try:
                    f["liquidite"] = bloc_liquidite(isin, (mt,)) or f["liquidite"]
                except Exception:
                    pass
        if mod == "contagion" and f.get("actionnariat"):
            pc = choc_pct(q0)
            if pc != -10.0:
                f["actionnariat"]["contagion"] = contagion_de(isin, pc)
            f["actionnariat"]["choc_pct"] = pc
        yield _ev(type="carte", carte=mod, data=f)
        manque = {"dividende": "dividende", "liquidite": "liquidite", "risque": "risque",
                  "actionnariat": "actionnariat", "contagion": "actionnariat", "chocs": "actionnariat"}.get(mod)
        if manque and not f.get(manque):
            msg = {"risque": "Le modèle de risque IA ne couvre que 15 grandes valeurs ; ",
                   "dividende": "Pas de prévision de dividende pour cette société (aucun dividende récent) ; ",
                   "liquidite": "Pas de prévision de liquidité pour cette société ; ",
                   "actionnariat": "Pas de données d'actionnariat pour cette société ; "}[manque]
            yield _ev(type="note", t=msg + "voici ce que disent les autres modules.")
            mod2 = "synthese"
        else:
            mod2 = mod
        yield from _flux_llm(f"FAITS (modules InvestIQ) :\n{_faits_fiche(f, mod2)}\n\nQUESTION : {q0}", lang=lang)
        yield _ev(type="lien", href=f"/action/{isin}", texte=f"Ouvrir la fiche 360° de {nom}")
        yield _ev(type="fin", duree=round(time.time() - t0, 1))

    return StreamingHttpResponse(flux(), content_type="application/x-ndjson")


@router.get("/api/chat/suggestions")
def api_chat_suggestions():
    return {"suggestions": [
        "Parle-moi de la BIAT",
        "Si SFBT chute de 10 %, qui est touché ?",
        "Combien de temps pour revendre 100 000 DT de Poulina ?",
        "Quel dividende prévu pour Sotuver ?",
        "J'ai 50 000 dinars, construis-moi un portefeuille de dividendes sans banques",
        "Quel était le taux d'inflation en 2025 ?",
        "Qui sont les actionnaires de Délice Holding ?",
        "Quel est le risque de Attijari Bank ?",
    ]}
