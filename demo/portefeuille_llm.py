"""
LLM + RAG pour le portefeuille (même logique que le notebook 07b, branchée sur l'application).

① comprendre : phrase de l'investisseur → paramètres JSON, vérifiés par des règles
② le calcul reste Black-Litterman (serveur) — le LLM ne choisit aucun poids
③ expliquer : le LLM explique à partir des chiffres du calcul + extraits RAG ; chaque nombre est vérifié
④ veiller : le RAG cherche les événements récents d'une société ; le LLM les classe et les résume
"""
from __future__ import annotations

import difflib
import json
import re
import time

import pandas as pd

import moteur as m

SECTEURS = {
    "Banques": ["AMEN BANK", "ATB", "ATTUARI BANK", "BH BANK", "BIAT", "BNA", "BT", "BTE (ADP)", "STB", "UBCI", "UIB",
                "WIFACK INT BANK"],
    "Leasing": ["ATL", "ATTUARI LEASING", "BEST LEASE", "BH LEASING", "CIL", "HANNIBAL LEASE", "TUNISIE LEASING F"],
    "Assurances": ["ASSU MAGHREBIA VIE", "ASSUR MAGHREBIA", "ASTREE", "BH ASSURANCE", "BNA ASSURANCES", "STAR", "TUNIS RE"],
    "Sociétés d'investissement": ["PLAC. TSIE-SICAF", "SPDIT - SICAF", "TUNINVEST-SICAR"],
    "Agroalimentaire": ["SFBT", "DELICE HOLDING", "LAND OR", "POULINA GP HOLDING"],
    "Distribution": ["MONOPRIX", "MAGASIN GENERAL", "SOTUMAG"],
    "Automobile": ["ARTES", "CITY CARS", "ENNAKL AUTOMOBILES", "UADH", "STA", "STIP"],
    "Industrie et matériaux": ["CARTHAGE CEMENT", "CIMENTS DE BIZERTE", "SOMOCER", "SOTEMAIL", "SANIMED", "SOTUVER", "TPR",
                               "SOTIPAPIER", "ALKIMIA", "AIR LIQUIDE TSIE", "ICF", "MPBS", "ATELIER MEUBLE INT",
                               "OFFICEPLAST", "EURO-CYCLES"],
    "Équipements électriques": ["AETECH", "ASSAD", "SIAME", "ONE TECH HOLDING"],
    "Santé": ["UNIMED", "SIPHAT"],
    "Biens de consommation": ["SAH", "NEW BODY LINE"],
    "Technologie et télécoms": ["SOTETEL", "TELNET HOLDING", "SMART TUNISIE", "CELLCOM"],
    "Immobilier": ["ESSOUKNA", "SIMPAR", "SITS"],
    "Transport et énergie": ["TUNISAIR", "SOTRAPIL"],
    "Holdings diversifiées": ["TAWASOL GP HOLDING"],
}
FINANCE = ["Banques", "Leasing", "Assurances", "Sociétés d'investissement"]
SECTEUR_DE = {nom: s for s, liste in SECTEURS.items() for nom in liste}
PROFILS = ("prudent", "equilibre", "dynamique")
OBJECTIFS = ("dividendes", "croissance", "equilibre")


def secteur(nom: str) -> str:
    return SECTEUR_DE.get(nom, "Autres")


# --------------------------------------------------------------------------- #
# LLM (Ollama, local)
# --------------------------------------------------------------------------- #
def demander(modele: str, systeme: str, message: str, max_jetons: int = 350) -> str:
    return "".join(m.repondre_flux(modele, message, max_jetons, systeme=systeme))


def lire_json(texte: str):
    t = re.search(r"\{.*\}", texte or "", re.S)
    if not t:
        return None
    for essai in (t.group(0), re.sub(r",\s*([}\]])", r"\1", t.group(0))):
        try:
            return json.loads(essai)
        except json.JSONDecodeError:
            pass
    return None


# --------------------------------------------------------------------------- #
# ① Comprendre la demande
# --------------------------------------------------------------------------- #
def systeme_demande() -> str:
    return f"""Tu convertis la demande d'un investisseur de la Bourse de Tunis en paramètres.
Réponds UNIQUEMENT par un objet JSON avec exactement ces clés :
- "montant" : nombre en dinars (convertis « 50 mille » en 50000, « 1,2 million » en 1200000, « 80k » en 80000) ; null si absent
- "profil" : "prudent" (peu de risque, sécurité, retraite), "equilibre" (par défaut) ou "dynamique" (accepte le risque, veut plus de rendement)
- "objectif" : "dividendes" (revenus réguliers, dividendes, rente), "croissance" ou "equilibre" (par défaut)
- "exclure_secteurs" : secteurs que l'investisseur REFUSE explicitement (« sans », « pas de », « évitez »), parmi {list(SECTEURS)} ; liste vide sinon
- "exclure_societes" : sociétés que l'investisseur refuse explicitement ; liste vide sinon
- "inclure_societes" : sociétés que l'investisseur veut explicitement ; liste vide sinon
- "horizon" : nombre d'années (1 à 5), 3 par défaut
N'invente rien qui n'est pas dans la demande."""


EXEMPLE = """Exemples :
Demande : « J'ai 30 mille dinars, je veux des revenus réguliers sans les assurances »
JSON : {"montant": 30000, "profil": "equilibre", "objectif": "dividendes", "exclure_secteurs": ["Assurances"], "exclure_societes": [], "inclure_societes": [], "horizon": 3}
Demande : « Placer 80 000 DT, je veux BNA et Delice »
JSON : {"montant": 80000, "profil": "equilibre", "objectif": "equilibre", "exclure_secteurs": [], "exclure_societes": [], "inclure_societes": ["BNA", "DELICE HOLDING"], "horizon": 3}
Demande : « 200k sur 4 ans »
JSON : {"montant": 200000, "profil": "equilibre", "objectif": "equilibre", "exclure_secteurs": [], "exclure_societes": [], "inclure_societes": [], "horizon": 4}"""

# Règles d'ancrage : un champ n'est gardé que s'il s'appuie sur des mots réellement présents dans la demande
MOTS_PROFIL = {"prudent": r"prudent|peu de risque|risque faible|faible risque|s[ée]curit|retraite|perdre|sans risque|d[ée]bute",
               "dynamique": r"dynamique|risque accept|accepte\w* (le |du )?risque|agressi|rendement max|maximum de rendement"}
MOTS_OBJECTIF = {"dividendes": r"dividende|revenu|rente|r[ée]gulier", "croissance": r"croissance|plus.value|valoris"}
MOTS_SECTEUR = {"Banques": r"banque|bancaire", "Leasing": r"leasing", "Assurances": r"assurance",
                "Sociétés d'investissement": r"sicaf|sicar|soci[ée]t[ée]s? d.investissement",
                "Agroalimentaire": r"agro|alimentaire|boisson", "Distribution": r"distribution|grande surface",
                "Automobile": r"automobile|voiture", "Industrie et matériaux": r"industri|ciment|mat[ée]riau",
                "Équipements électriques": r"[ée]lectri", "Santé": r"sant[ée]|pharma|m[ée]dic",
                "Biens de consommation": r"consommation", "Technologie et télécoms": r"t[ée]l[ée]com|technolog|informatique",
                "Immobilier": r"immobili", "Transport et énergie": r"transport|[ée]nergie|a[ée]rien",
                "Holdings diversifiées": r"holdings? diversifi"}
NEGATION = r"\b(pas|sans|[ée]vit\w*|ni|hors|exclu\w*|aucun\w*|n.aime|refuse\w*|eviter)\b"


def _nie(texte, debut, fenetre=40):
    """Le mot qui commence à `debut` est-il précédé d'une négation dans la même proposition ?"""
    avant = texte[max(0, debut - fenetre):debut]
    avant = re.split(r"[.;:!?]|\bmais\b|\bet je\b", avant)[-1]
    return re.search(NEGATION, avant) is not None


def secteurs_exclus(demande):
    t = demande.lower()
    out = set()
    for mt in re.finditer(r"financ", t):
        if _nie(t, mt.start()):
            out |= set(FINANCE)
    for s, motif in MOTS_SECTEUR.items():
        if any(_nie(t, mt.start()) for mt in re.finditer(motif, t)):
            out.add(s)
    return out


def montants(demande):
    """Montants écrits dans la demande (en dinars) : « 50 000 DT », « 80k », « 1,5 million », « 25 mille »."""
    out = []
    for mt in re.finditer(r"(\d+(?:[  .]\d{3})*(?:,\d+)?)\s*(k\b|mille|millions?|m\b|md\b)?", demande.lower()):
        v = float(mt.group(1).replace(" ", "").replace(" ", "").replace(".", "").replace(",", "."))
        mult = {"k": 1e3, "mille": 1e3, "million": 1e6, "millions": 1e6, "m": 1e6, "md": 1e6}.get(mt.group(2) or "", 1)
        if v * mult >= 1000:
            out.append(v * mult)
    return out


def _cite(nom, demande):
    """La société est-elle vraiment citée dans la demande (nom complet ou mot distinctif) ?"""
    t = f" {m.normaliser(demande)} "
    n = m.normaliser(nom)
    if f" {n} " in t:
        return True
    generiques = {"HOLDING", "GP", "BANK", "GROUP", "INT", "TSIE", "SICAF", "SICAR", "DE", "LA", "LE", "ADP", "TUNIS",
                  "TUNISIE", "GENERAL", "NEW", "ONE", "LINE", "BODY", "CITY", "LAND", "VIE", "LEASING", "ASSURANCE",
                  "ASSURANCES", "CIMENTS", "MEUBLE", "ATELIER", "PLAC"}
    mots = [w for w in n.split() if len(w) >= 3 and w not in generiques]
    return any(f" {w} " in t for w in mots)


def rapprocher(nom, liste, seuil=0.72):
    n = m.normaliser(nom)
    norm = [m.normaliser(x) for x in liste]
    if n in norm:                                            # égalité d'abord (« SFBT » ne doit pas devenir « BT »)
        return liste[norm.index(n)]
    for x, nx in sorted(zip(liste, norm), key=lambda z: -len(z[1])):
        if len(n) >= 4 and len(nx) >= 4 and (n in nx or nx in n):
            return x
    r = difflib.get_close_matches(n, norm, n=1, cutoff=seuil)
    return liste[norm.index(r[0])] if r else None


def valider(brut, noms_societes, demande=None):
    """Règles appliquées à la sortie du LLM. Avec `demande`, chaque champ est aussi ancré dans le texte."""
    p, notes = {}, []
    brut = brut or {}
    try:
        p["montant"] = float(brut.get("montant"))
        assert 1_000 <= p["montant"] <= 50_000_000
    except Exception:
        p["montant"] = None
    p["profil"] = brut.get("profil") if brut.get("profil") in PROFILS else "equilibre"
    p["objectif"] = brut.get("objectif") if brut.get("objectif") in OBJECTIFS else "equilibre"
    sect = []
    for s in brut.get("exclure_secteurs") or []:
        if m.normaliser(s) in ("FINANCE", "SECTEUR FINANCIER", "FINANCIER"):
            sect += FINANCE
            continue
        r = rapprocher(s, list(SECTEURS))
        sect.append(r) if r else notes.append(f"secteur inconnu ignoré : {s}")
    p["exclure_secteurs"] = sorted(set(sect))
    for cle in ("exclure_societes", "inclure_societes"):
        ok = []
        for s in brut.get(cle) or []:
            r = rapprocher(s, noms_societes, 0.8)
            ok.append(r) if r else notes.append(f"société inconnue ignorée : {s}")
        p[cle] = sorted(set(ok))
    try:
        p["horizon"] = int(min(5, max(1, int(brut.get("horizon") or 3))))
    except Exception:
        p["horizon"] = 3
    if demande is None:
        return p, notes

    # --- Ancrage dans le texte de la demande
    t = demande.lower()
    cands = montants(demande)
    if cands and (p["montant"] is None or all(abs(p["montant"] - c) > 0.5 for c in cands)):
        if p["montant"] is not None:
            notes.append(f"montant corrigé : {p['montant']:,.0f} → {cands[0]:,.0f} DT".replace(",", " "))
        p["montant"] = cands[0]
    if p["montant"] is None:
        notes.append("montant non compris")
    profil = next((k for k, mo in MOTS_PROFIL.items() if re.search(mo, t)), "equilibre")
    objectif = next((k for k, mo in MOTS_OBJECTIF.items() if re.search(mo, t)), "equilibre")
    for cle, val in (("profil", profil), ("objectif", objectif)):
        if p[cle] != val:
            notes.append(f"{cle} « {p[cle]} » non justifié par la demande → « {val} »")
            p[cle] = val
    texte_sect = secteurs_exclus(demande)
    retires = [s for s in p["exclure_secteurs"] if s not in texte_sect]
    ajoutes = [s for s in texte_sect if s not in p["exclure_secteurs"]]
    if retires:
        notes.append("exclusion inventée retirée : " + ", ".join(retires))
    if ajoutes:
        notes.append("exclusion ajoutée (lue dans la demande) : " + ", ".join(ajoutes))
    p["exclure_secteurs"] = sorted(texte_sect)
    for cle in ("exclure_societes", "inclure_societes"):
        faux = [s for s in p[cle] if not _cite(s, demande)]
        if faux:
            notes.append(f"société non citée retirée ({cle.split('_')[0]}) : " + ", ".join(faux))
        p[cle] = [s for s in p[cle] if s not in faux]
    t_norm = f" {m.normaliser(demande)} ".lower()
    for nom in noms_societes:                                # sociétés citées mais oubliées par le LLM
        if nom in p["exclure_societes"] or nom in p["inclure_societes"] or not _cite(nom, demande):
            continue
        n = m.normaliser(nom).lower()
        if f" {n} " not in t_norm and any(                     # « BNA » écrit seul désigne BNA, pas BNA ASSURANCES
                o != nom and f" {m.normaliser(o).lower()} " in t_norm and m.normaliser(o).lower() in n.split()
                for o in noms_societes):
            continue
        pos = t_norm.find(f" {n} ")
        if pos < 0:
            pos = min((t_norm.find(f" {w} ") for w in n.split() if f" {w} " in t_norm), default=-1)
        cle = "exclure_societes" if pos >= 0 and _nie(t_norm, pos) else "inclure_societes"
        p[cle].append(nom)
        notes.append(f"société ajoutée (lue dans la demande) : {nom}")
    for cle in ("exclure_societes", "inclure_societes"):
        p[cle] = sorted(set(p[cle]))
    mh = re.search(r"(\d)\s*ans?\b", t)
    if mh and 1 <= int(mh.group(1)) <= 5:
        p["horizon"] = int(mh.group(1))
    return p, notes


def comprendre(modele, demande, noms_societes):
    t0 = time.perf_counter()
    rep = demander(modele, systeme_demande(), f"{EXEMPLE}\n\nDemande : « {demande} »\nJSON :", 200)
    brut = lire_json(rep)
    params, notes = valider(brut, noms_societes, demande)
    return {"parametres": params, "notes": notes, "json_lisible": brut is not None,
            "duree_s": round(time.perf_counter() - t0, 1)}


# --------------------------------------------------------------------------- #
# ③ Expliquer, avec vérification des nombres
# --------------------------------------------------------------------------- #
def systeme_explication(N: int) -> str:
    return (f"Tu es l'assistant d'InvestIQ. Tu expliques un portefeuille d'actions de la Bourse de Tunis à un "
            f"investisseur débutant, en français simple, en 6 à 8 phrases. Règles : (1) recopie les chiffres du "
            f"tableau de faits tels quels, ne calcule AUCUN pourcentage ni aucune évolution ; (2) « voté » = "
            f"dividende déjà décidé par l'assemblée pour {N}, « prévu » = prévision du modèle pour {N + 1} : ne "
            f"les confonds pas ; (3) quand tu cites un dividende voté, recopie aussi sa référence entre "
            f"crochets, par exemple [1] ; (4) termine par une phrase rappelant que ce n'est pas un conseil en "
            f"investissement.")


def pct(x):
    return f"{x * 100:.1f} %".replace(".", ",")


def faits(pf: dict, N: int, refs: dict | None = None) -> str:
    """pf : réponse de /api/portefeuille ; refs = {société: numéro d'extrait}. Chaque chiffre a une étiquette claire."""
    refs = refs or {}
    dec = lambda v: str(round(float(v), 3)).replace(".", ",")
    mil = lambda v: f"{v:,.0f}".replace(",", " ")          # 100 000 (séparateur des milliers seulement)
    L = [f"Montant à placer : {mil(pf['montant'])} DT ; montant investi : {mil(pf['investi'])} DT ; profil : "
         f"{pf['profil']} ; objectif : {pf.get('objectif', 'equilibre')}",
         f"Nombre d'actions : {pf['nb_actions']} ; rendement attendu du portefeuille : {pct(pf['rendement_attendu'])} "
         f"(dont dividendes : {pct(pf['dont_dividendes'])}) ; risque (volatilité annuelle) : {pct(pf['risque'])} ; "
         f"dividendes prévus pour l'exercice {N + 1} : {mil(pf['revenus'][0]['dividendes'])} DT",
         "Exclusions demandées : " + (", ".join(pf.get("exclusions") or []) or "aucune")]
    for l in pf["lignes"][:8]:
        ref = f" [{refs[l['nom']]}]" if l["nom"] in refs else ""
        L.append(f"- {l['nom']} ({l['secteur']}) : part du portefeuille {pct(l['poids'])} ; dividende voté pour {N} : "
                 f"{dec(l['dernier_dividende'])} DT{ref} ; dividende prévu pour {N + 1} : {dec(l['dividende_prevu'])} DT ; "
                 f"tendance prévue : {l['tendance']} (probabilité {pct(l['confiance'])}) ; rendement de dividende "
                 f"prévu : {pct(l['rendement'])}")
    return "\n".join(L)


def nombres(texte):
    vus = set()
    for t in re.finditer(r"\d[\d\s ]*(?:[.,]\d+)?", texte):
        b = t.group(0).strip()
        try:
            vus.add(round(float(b.replace(" ", "").replace(" ", "").replace(",", ".")), 3))
        except ValueError:
            pass
    return vus


def verifier(reponse, faits_txt, extraits_txt):
    permis = nombres(faits_txt) | nombres(extraits_txt)
    tous = nombres(reponse)
    a_verifier = [x for x in tous if x > 9 and not (2000 <= x <= 2035 and float(x).is_integer())]
    a_verifier += [x for x in tous if 0 < x <= 9 and not float(x).is_integer()]
    non = sorted(x for x in a_verifier if not any(abs(x - p) <= max(0.051, 0.005 * p) for p in permis))
    return (1 - len(non) / len(a_verifier)) if a_verifier else 1.0, non


def extraits_dividende(R, pf, N, k=3):
    out = []
    for l in pf["lignes"][:k]:
        for _, x in R.rechercher(f"dividende par action décidé par l'assemblée générale au titre de l'exercice {N}",
                                 k=1, societe=l["nom"], annee_ag=N + 1).iterrows():
            out.append({"n": len(out) + 1, "nom": l["nom"], "societe": x["societe"], "date": f"{x['date']:%d/%m/%Y}",
                        "page": int(x["page"]), "texte": x["texte"][:700]})
    return out


# --------------------------------------------------------------------------- #
# ④ Veille des risques
# --------------------------------------------------------------------------- #
# Le LLM nomme l'événement et recopie la phrase qui le prouve ; une RÈGLE en déduit le niveau.
EVENEMENTS = {
    "aucun": "rien de notable",
    "augmentation de capital": "à surveiller", "baisse du résultat": "à surveiller", "retard de publication": "à surveiller",
    "pertes": "important", "réserves des commissaires aux comptes": "important", "litige": "important",
    "report de l'assemblée": "important", "suspension de cotation": "important",
}
SYSTEME_VEILLE = ("Tu lis des extraits du bulletin du CMF sur une société cotée à la Bourse de Tunis. Réponds UNIQUEMENT "
                  "par un JSON : {\"evenement\": un de " + json.dumps(list(EVENEMENTS), ensure_ascii=False) + ", "
                  "\"citation\": \"la phrase exacte de l'extrait qui prouve l'événement, recopiée mot pour mot\", "
                  "\"source\": numéro de l'extrait, \"resume\": \"une phrase simple\"}. Si les extraits ne parlent "
                  "que de communiqués ordinaires (comptes approuvés, dividende, assemblée tenue normalement, chiffres "
                  "en hausse), réponds \"aucun\" avec une citation vide. N'invente rien.")
QUESTION_VEILLE = ("augmentation de capital, report de l'assemblée générale, réserves des commissaires aux comptes, "
                   "pertes, litige, retard de publication des états financiers, baisse du résultat")


PREUVE = {   # mots que la citation doit contenir pour prouver l'événement annoncé
    "augmentation de capital": r"augmentation (du|de|de son) capital|augmenter (le|son) capital",
    "baisse du résultat": r"baisse|diminution|recul|repli",
    "retard de publication": r"retard|d[ée]lai|n.a pas (publi|d[ée]pos)|non publi",
    "pertes": r"perte|d[ée]ficit|r[ée]sultat n[ée]gatif",
    "réserves des commissaires aux comptes": r"r[ée]serve|absence d.une situation|ne (sommes|pouvons) pas en mesure|refus de certifi",
    "litige": r"litige|contentieux|proc[èe]s|tribunal|redressement",
    "report de l'assemblée": r"report|ajourn",
    "suspension de cotation": r"suspen",
}


def normaliser_evenement(ev):
    """« Aucun événement », « Augmentation du capital »… → la clé connue la plus proche (None si rien ne correspond)."""
    if not isinstance(ev, str) or not ev.strip():
        return None
    n = m.normaliser(ev)
    if n.startswith("AUCUN") or n in ("RIEN", "RIEN DE NOTABLE", "NEANT"):
        return "aucun"
    cles = [m.normaliser(k) for k in EVENEMENTS]
    for k, nk in zip(EVENEMENTS, cles):
        if nk == n or nk in n or n in nk:
            return k
    r = difflib.get_close_matches(n, cles, n=1, cutoff=0.7)
    return list(EVENEMENTS)[cles.index(r[0])] if r else None


def preuve_coherente(evenement, citation):
    motif = PREUVE.get(evenement)
    return motif is None or re.search(motif, citation or "", re.I) is not None


def citation_verifiee(citation, textes):
    """La citation figure-t-elle vraiment dans les extraits ? (au moins 8 mots consécutifs, ou toute la citation)"""
    c = m.normaliser(citation).split()
    if len(c) < 4:
        return False
    corpus = [f" {m.normaliser(t)} " for t in textes]
    n = min(8, len(c))
    return any(f" {' '.join(c[i:i + n])} " in t for i in range(len(c) - n + 1) for t in corpus)


def veiller(modele, R, nom, mois=18):
    depuis = (R.passages["date"].max() - pd.DateOffset(months=mois)).normalize()
    filtre = (R.societes_norm.str.contains(m.normaliser(nom), regex=False) & (R.passages["date"] >= depuis)).values
    idx = filtre.nonzero()[0]
    if len(idx):                                   # recherche limitée aux bulletins récents de la société
        s = R.vecteurs[idx] @ R.encoder_question(QUESTION_VEILLE)
        ordre = s.argsort()[::-1][:4]
        tr = R.passages.iloc[idx[ordre]].copy()
    else:
        tr = R.passages.iloc[0:0]
    if tr.empty:
        return {"societe": nom, "niveau": "aucun extrait récent", "evenement": None, "resume": "", "sources": [],
                "verifie": True, "duree_s": 0}
    ext = "\n\n".join(f"[{i}] (bulletin du {r['date']:%d/%m/%Y}, page {r['page']})\n{r['texte'][:600]}"
                      for i, (_, r) in enumerate(tr.iterrows(), start=1))
    t0 = time.perf_counter()
    rep = lire_json(demander(modele, SYSTEME_VEILLE, f"Société : {nom}\n\nExtraits :\n{ext}", 200)) or {}
    ev = normaliser_evenement(rep.get("evenement"))
    textes = [r["texte"][:600] for _, r in tr.iterrows()]
    if ev is None:
        niveau, verifie = "réponse rejetée", False
    elif ev == "aucun":
        niveau, verifie = EVENEMENTS[ev], True
    else:
        verifie = citation_verifiee(rep.get("citation", ""), textes) and preuve_coherente(ev, rep.get("citation", ""))
        niveau = EVENEMENTS[ev] if verifie else "non vérifié"
    s = rep.get("source")
    src = [s] if isinstance(s, int) and 1 <= s <= len(tr) and ev not in (None, "aucun") else []
    return {"societe": nom, "niveau": niveau, "evenement": ev, "resume": rep.get("resume", "") if ev else "",
            "citation": rep.get("citation", "") if verifie and ev != "aucun" else "", "verifie": verifie,
            "sources": [{"date": f"{tr.iloc[i - 1]['date']:%d/%m/%Y}", "page": int(tr.iloc[i - 1]["page"]),
                         "texte": tr.iloc[i - 1]["texte"][:400]} for i in src],
            "duree_s": round(time.perf_counter() - t0, 1)}
