"""
Étape 3 — Reconstruction heuristique des tableaux + pré-annotation (v2).

À partir des JSON produits par representer.py (mots + bbox), ce script :
  1. fusionne les nombres coupés par les espaces de milliers ("678" "876" "691,7" -> 678876691.7)
     et reconnaît pourcentages ("4,5 %"), tirets et marqueurs vides ("n.d", "néant")
  2. détecte les lignes de valeurs (même si un long libellé déborde vers la droite)
     et rejette les phrases du texte qui contiennent des chiffres
  3. regroupe les valeurs en colonnes (alignement à droite, au centre ou à gauche : le plus net)
  4. lit les en-têtes (y compris les en-têtes sur deux niveaux qui couvrent plusieurs colonnes)
     et classe les colonnes : TRIM_N, TRIM_N1, CUMUL_N, CUMUL_N1, EXERCICE_N1, VARIATION, PERIODE_N...
  5. rattache chaque ligne de valeurs à son libellé (y compris sur plusieurs lignes)
  6. détecte sections, lignes parent/enfant et totaux
  7. vérifie les contraintes comptables
  8. produit une étiquette par mot (pré-annotation)

Usage :
    python src/reconstruire.py --fichier data/pages/<doc_id>/p001.json   # une page, affichage détaillé
    python src/reconstruire.py                                          # tout le corpus
"""
import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
from tqdm import tqdm

INDEX = Path("data/pages_index.csv")
SORTIE = Path("data/preannotations")

TOL_LIGNE = 4          # écart vertical max (unités 0-1000) entre mots d'une même ligne
GAP_MILLIERS = 8       # écart horizontal max entre deux groupes d'un même nombre
GAP_COLONNES = 20      # écart min entre deux colonnes
DIST_LIBELLE = 12      # distance verticale max entre une ligne de valeurs et son libellé
FENETRE_ENTETE = 110   # hauteur de la zone d'en-tête au-dessus de la première ligne de valeurs
GAP_PHRASE = 12        # écart max entre deux mots d'un même groupe d'en-tête
GAP_PARAGRAPHE = 15    # une ligne dont tous les écarts sont < 15 et qui est large = phrase de texte

RE_NOMBRE = re.compile(r"^(?:\([-−+]?\d+(?:[.,]\d+)*\)|[-−+]?\d+(?:[.,]\d+)*)\*?$")  # "1)" n'est pas un nombre
RE_GROUPE_MILLIERS = re.compile(r"^\d{3}(?:[.,]\d+)?\)?\*?$")
RE_POURCENT = re.compile(r"^\(?[-−+]?\d+(?:[.,]\d+)?\s?%\)?$")
VIDES = {"-", "–", "—", "--", "_", "n.d", "n.d.", "nd", "n.s", "n.s.", "ns", "na", "n.a", "néant", "neant", "///"}
PUCES = {"·", "•", "-", "–", "", "", "▪", "►", "Ø", "o", "*", "➢", "✓", "", ""}
RE_NUMEROTATION = re.compile(r"^(\d{1,2}|[IVX]{1,4}|[a-z])[-.)/]$", re.IGNORECASE)
RE_ANNEE = re.compile(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)")
RE_DATE = re.compile(r"(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4}|\d{2})(?!\d)")
FIN_TRIMESTRE = {1: (31, 3), 2: (30, 6), 3: (30, 9), 4: (31, 12)}
MOIS = ["janvier", "fevrier", "mars", "avril", "mai", "juin", "juillet", "aout",
        "septembre", "octobre", "novembre", "decembre"]


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def sans_accents(texte):
    texte = unicodedata.normalize("NFKC", texte)
    texte = unicodedata.normalize("NFKD", texte)
    return "".join(c for c in texte if not unicodedata.combining(c)).lower()


def yc(b):
    return (b[1] + b[3]) / 2


def xc(b):
    return (b[0] + b[2]) / 2


def est_annee_seule(texte):
    return bool(re.fullmatch(r"(19|20)\d{2}\*?", texte))


def valeur_numerique(texte):
    """'678 876 691,7' -> 678876691.7 ; '(1 234)' -> -1234 ; '1.234.567,8' -> 1234567.8 ; '4,5%' -> 4.5"""
    t = texte.replace(" ", "").replace(" ", "").replace("\xa0", "").replace("−", "-")
    t = t.rstrip("*").replace("%", "")
    negatif = (t.startswith("(") and t.endswith(")")) or t.startswith("-")
    t = t.strip("()-+")
    if "," in t and "." in t:
        t = t.replace(".", "").replace(",", ".")
    elif t.count(",") > 1:
        t = t.replace(",", "")
    elif "," in t:
        t = t.replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(\.\d{3})+", t):
        t = t.replace(".", "")
    try:
        v = float(t)
    except ValueError:
        return None
    return -v if negatif else v


def grouper_en_lignes(elements):
    """Regroupe des éléments {'bbox': ...} en lignes visuelles (par centre vertical)."""
    lignes = []
    for e in sorted(elements, key=lambda e: yc(e["bbox"])):
        if lignes and abs(yc(e["bbox"]) - lignes[-1]["yc"]) <= TOL_LIGNE:
            lignes[-1]["elements"].append(e)
            n = len(lignes[-1]["elements"])
            lignes[-1]["yc"] = (lignes[-1]["yc"] * (n - 1) + yc(e["bbox"])) / n
        else:
            lignes.append({"yc": yc(e["bbox"]), "elements": [e]})
    for l in lignes:
        l["elements"].sort(key=lambda e: e["bbox"][0])
        l["bbox"] = [
            min(e["bbox"][0] for e in l["elements"]),
            min(e["bbox"][1] for e in l["elements"]),
            max(e["bbox"][2] for e in l["elements"]),
            max(e["bbox"][3] for e in l["elements"]),
        ]
    return lignes


def est_paragraphe(ligne):
    els = ligne["elements"]
    if len(els) < 6 or ligne["bbox"][2] - ligne["bbox"][0] < 450:
        return False
    ecarts = [els[i + 1]["bbox"][0] - els[i]["bbox"][2] for i in range(len(els) - 1)]
    return max(ecarts) < GAP_PARAGRAPHE


def texte_ligne(ligne):
    return " ".join(e["texte"] for e in ligne["elements"]).strip()


# ---------------------------------------------------------------------------
# 1. Fusion des nombres et typage des éléments
# ---------------------------------------------------------------------------
def typer(texte):
    t = texte.strip()
    tl = sans_accents(t)
    if tl in VIDES:
        return "VIDE"
    if re.fullmatch(r"\(\d{1,2}\)", t) or re.fullmatch(r"\*+", t):
        return "NOTE"
    if RE_POURCENT.match(t):
        return "POURCENT"
    if RE_NOMBRE.match(t.replace(" ", "")) and not (est_annee_seule(t) and " " not in t):
        return "NOMBRE"
    return "TEXTE"


def fusionner_nombres(mots):
    elements = [
        {"texte": m["texte"], "bbox": list(m["bbox"]), "bloc": m.get("bloc"), "ids": [i]}
        for i, m in enumerate(mots) if m["texte"].strip()
    ]
    fusionnes = []
    for ligne in grouper_en_lignes(elements):
        courant = None
        for e in ligne["elements"]:
            colle = courant is not None and e["bbox"][0] - courant["bbox"][2] <= GAP_MILLIERS
            if (
                colle
                and re.fullmatch(r"\(?[-−+]?\d+(?:[.,]\d+)*", courant["texte"].replace(" ", ""))
                and RE_GROUPE_MILLIERS.match(e["texte"])
                and not re.search(r"[.,]\d{1,2}$", courant["texte"])
                and "," not in courant["texte"]
            ):
                courant["texte"] += " " + e["texte"]
            elif colle and e["texte"].strip() == "%" and RE_NOMBRE.match(courant["texte"].replace(" ", "")):
                courant["texte"] += "%"
            else:
                if courant is not None:
                    fusionnes.append(courant)
                courant = dict(e)
                courant["bbox"] = list(e["bbox"])
                courant["ids"] = list(e["ids"])
                continue
            courant["bbox"][2] = e["bbox"][2]
            courant["bbox"][1] = min(courant["bbox"][1], e["bbox"][1])
            courant["bbox"][3] = max(courant["bbox"][3], e["bbox"][3])
            courant["ids"] += e["ids"]
        if courant is not None:
            fusionnes.append(courant)

    for e in fusionnes:
        e["type"] = typer(e["texte"])
        if e["type"] in ("NOMBRE", "POURCENT"):
            e["valeur"] = valeur_numerique(e["texte"])
    return fusionnes


# ---------------------------------------------------------------------------
# 2. Lignes de valeurs
# ---------------------------------------------------------------------------
VALEURS = ("NOMBRE", "POURCENT", "VIDE")


def detecter_x_coupure(lignes):
    candidats = []
    for ligne in lignes:
        if est_paragraphe(ligne):
            continue
        nombres = [e for e in ligne["elements"] if e["type"] == "NOMBRE"]
        if len(nombres) >= 2:
            candidats.append(min(e["bbox"][0] for e in nombres))
    if not candidats:
        return None
    candidats.sort()
    return candidats[len(candidats) // 10] - 5


def separer_ligne(ligne, x_coupure):
    """Renvoie (tokens_valeurs, tokens_libelle) si la ligne est une ligne de valeurs, sinon None."""
    els = ligne["elements"]
    droite = [e for e in els if e["bbox"][2] > x_coupure + 5]
    i_premiere = next((i for i, e in enumerate(droite) if e["type"] in VALEURS), None)
    if i_premiere is None:
        return None
    valeurs = [e for e in droite[i_premiere:] if e["type"] != "NOTE"]
    if any(e["type"] == "TEXTE" for e in valeurs):
        return None  # du texte à droite des valeurs : c'est une phrase, pas une ligne de tableau
    nb_nombres = sum(e["type"] == "NOMBRE" for e in valeurs)
    nb_vides = sum(e["type"] == "VIDE" for e in valeurs)
    if nb_nombres == 0 and nb_vides < 2:
        return None
    if est_paragraphe(ligne):
        return None
    libelle = [e for e in els if e not in valeurs]
    return valeurs, libelle


def rattacher_signes_moins(lignes_valeurs):
    """Un tiret isolé juste avant un nombre, et qui n'est pas aligné sur une colonne, est un signe moins.
    Ex. Office Plast : '-      340 948' -> -340948."""
    nombres = [e for l in lignes_valeurs for e in l["valeurs"] if e["type"] in ("NOMBRE", "POURCENT")]
    for l in lignes_valeurs:
        vals = l["valeurs"]
        a_retirer = []
        for i, e in enumerate(vals[:-1]):
            suivant = vals[i + 1]
            if e["texte"].strip() not in ("-", "–", "−") or suivant["type"] != "NOMBRE":
                continue
            if suivant["bbox"][0] - e["bbox"][2] > 60:
                continue
            alignes = sum(1 for n in nombres if abs(n["bbox"][2] - e["bbox"][2]) <= 8 or abs(xc(n["bbox"]) - xc(e["bbox"])) <= 8)
            if alignes >= 2:
                continue
            suivant["valeur"] = -abs(suivant["valeur"]) if suivant["valeur"] is not None else None
            suivant["texte"] = "-" + suivant["texte"]
            suivant["ids"] = e["ids"] + suivant["ids"]
            suivant["bbox"][0] = e["bbox"][0]
            a_retirer.append(i)
        l["valeurs"] = [e for i, e in enumerate(vals) if i not in a_retirer]


# ---------------------------------------------------------------------------
# 3. Colonnes
# ---------------------------------------------------------------------------
ANCRES = {"droite": lambda b: b[2], "centre": xc, "gauche": lambda b: b[0]}


def grouper_1d(valeurs, gap):
    groupes = []
    for v in sorted(valeurs):
        if groupes and v - groupes[-1][-1] <= gap:
            groupes[-1].append(v)
        else:
            groupes.append([v])
    return groupes


def detecter_colonnes(lignes_valeurs):
    tokens = [e for l in lignes_valeurs for e in l["valeurs"]]
    meilleur = None
    for nom, f in ANCRES.items():
        groupes = grouper_1d([f(e["bbox"]) for e in tokens], GAP_COLONNES)
        if meilleur is None or len(groupes) < len(meilleur[1]):
            meilleur = (nom, groupes)
    ancre, groupes = meilleur
    f = ANCRES[ancre]
    colonnes = []
    for g in groupes:
        membres = [e for e in tokens if g[0] <= f(e["bbox"]) <= g[-1]]
        colonnes.append({
            "ancre": sorted(g)[len(g) // 2],
            "x0": min(e["bbox"][0] for e in membres),
            "x1": max(e["bbox"][2] for e in membres),
            "part_pourcent": sum(e["type"] == "POURCENT" for e in membres) / len(membres),
            "entete": [],
        })
    return ancre, colonnes


def colonne_de(e, colonnes, ancre):
    v = ANCRES[ancre](e["bbox"])
    return min(range(len(colonnes)), key=lambda i: abs(colonnes[i]["ancre"] - v))


def groupes_entete(tokens):
    """Regroupe les mots d'en-tête en petites phrases (même ligne, mots proches)."""
    groupes = []
    for ligne in grouper_en_lignes(tokens):
        courant = None
        for e in ligne["elements"]:
            hauteur = e["bbox"][3] - e["bbox"][1]
            if courant and e["bbox"][0] - courant["bbox"][2] <= min(GAP_PHRASE, 0.5 * hauteur):
                courant["elements"].append(e)
                courant["bbox"][2] = e["bbox"][2]
            else:
                courant = {"elements": [e], "bbox": list(e["bbox"]), "yc": ligne["yc"]}
                groupes.append(courant)
    return groupes


def classer_colonne(texte_entete, annee_n, trimestre_n, part_pourcent):
    h = sans_accents(texte_entete)
    if part_pourcent >= 0.6 or re.search(r"\bvar|evol|ecart|\%|taux de croissance", h):
        return "VARIATION", None

    annees = [int(a) for a in RE_ANNEE.findall(h)]
    dates = []
    for j, m, a in RE_DATE.findall(h):
        a = int(a) if len(a) == 4 else 2000 + int(a)
        dates.append((int(j), int(m), a))
        annees.append(a)
    annee = max(annees) if annees else None
    if len(set(annees)) > 1 and dates:
        annee = dates[-1][2]  # "du 01/01/26 au 30/09/26" -> date de fin

    annees_completes = {a for (j, m, a) in dates if (j, m) == (31, 12)} & {a for (j, m, a) in dates if (j, m) == (1, 1)}
    if annees_completes:
        a = max(annees_completes)
        if annee_n is not None and a == annee_n:
            return ("CUMUL_N" if trimestre_n == 4 else "EXERCICE_N"), a
        if annee_n is not None and a == annee_n - 1:
            return ("CUMUL_N1" if trimestre_n == 4 else "EXERCICE_N1"), a
        return "EXERCICE", a

    # "du 01/07/2026 au 30/09/2026" : période qui commence en début de trimestre (hors janvier) = trimestre
    if any(j == 1 and m in (4, 7, 10) for (j, m, a) in dates):
        genre = "TRIM"
        if annee_n is not None and annee == annee_n:
            return "TRIM_N", annee
        if annee_n is not None and annee == annee_n - 1:
            return "TRIM_N1", annee
        return "TRIM", annee

    debut = "debut" in h or "01/01" in h or "depuis" in h or "cumul" in h
    trim = ("trim" in h or re.search(r"\b(t|q)\s?[1-4]\b|\b[1-4]\s?(er|eme|e|°)?\s?t\b", h)) and not debut
    mois = any(m in h for m in MOIS) or "mois" in h or "semestre" in h or re.search(r"\ba fin\b|\bfin\b", h)

    genre = None
    if trim:
        genre = "TRIM"
    elif debut or mois:
        genre = "CUMUL"
    elif dates:
        j, m, a = dates[-1]
        if (j, m) == (31, 12) and annee_n is not None and a == annee_n - 1 and trimestre_n != 4:
            genre = "EXERCICE"
        elif trimestre_n and (j, m) == FIN_TRIMESTRE[trimestre_n]:
            genre = "CUMUL"
        elif (j, m) == (31, 12):
            genre = "EXERCICE"
        else:
            genre = "DATE"
    elif "exercice" in h or "annee" in h or "annuel" in h:
        genre = "EXERCICE"
    elif annee is not None:
        genre = "PERIODE"
    else:
        return "INCONNU", None

    if genre == "EXERCICE" and annee_n is not None and annee == annee_n - 1:
        return "EXERCICE_N1", annee
    if annee is None or annee_n is None:
        return genre, annee
    if annee == annee_n:
        return f"{genre}_N", annee
    if annee == annee_n - 1:
        return f"{genre}_N1", annee
    return f"{genre}_AUTRE", annee


ORDRE_PAR_DEFAUT = {5: ["TRIM_N", "TRIM_N1", "CUMUL_N", "CUMUL_N1", "EXERCICE_N1"]}


def type_incomplet(t):
    return t.startswith(("INCONNU", "PERIODE", "DATE")) or t.endswith("?") or "AUTRE" in t or t in ("TRIM", "CUMUL", "EXERCICE")


# ---------------------------------------------------------------------------
# 5-6. Libellés, hiérarchie
# ---------------------------------------------------------------------------
def detecter_unite(texte):
    t = sans_accents(texte)
    if re.search(r"millier|\bkdt\b|\bk dt\b|mille dinar|1000 dinar|1 000 dinar|\ben mdt\b(?!.*million)", t):
        return "KDT"
    if re.search(r"million|\bmd\b|\bm dt\b", t):
        return "MDT"
    if re.search(r"\(?en (dinars?|dt|tnd)\b|\bdinars?\b|\(en dt\)", t):
        return "DT"
    m = re.search(r"\(en ([a-z][a-z. ]{0,15})\)|\ben (hl|tonnes?|pieces?|unites?|caisses?|m3|kwh)\b", t)
    if m:
        return (m.group(1) or m.group(2)).strip().upper()
    return None


def niveau_libelle(ligne_libelle, x_min_libelles):
    premier = ligne_libelle["elements"][0]["texte"].strip()
    if premier in PUCES or premier[:1] in PUCES:
        return 1
    if RE_NUMEROTATION.match(premier):
        return 0
    return 1 if ligne_libelle["bbox"][0] > x_min_libelles + 15 else 0


def commence_par_puce(libelle):
    return libelle[:1] in PUCES


def libelle_sans_numero(libelle):
    return re.sub(r"^\s*([ivx]{1,4}|\d{1,2}|[a-z])\s*[.\-)/]\s*", "", sans_accents(libelle))


# ---------------------------------------------------------------------------
# Reconstruction d'une page
# ---------------------------------------------------------------------------
def reconstruire_page(page):
    periode = page.get("periode") or ""
    annee_n = int(periode[:4]) if re.match(r"\d{4}-T[1-4]", periode) else None
    trimestre_n = int(periode[-1]) if annee_n else None
    mots = page["mots"]
    elements = fusionner_nombres(mots)
    resultat = {"doc_id": page["doc_id"], "page": page["page"], "emetteur": page.get("emetteur"),
                "periode": periode, "colonnes": [], "lignes": [], "controles": []}
    etiquettes = ["AUTRE"] * len(mots)
    resultat["etiquettes"] = etiquettes

    lignes = grouper_en_lignes(elements)
    x_coupure = detecter_x_coupure(lignes)
    if x_coupure is None:
        return resultat

    lignes_valeurs, zone_g, autres_droite = [], [], []
    for l in lignes:
        sep = separer_ligne(l, x_coupure)
        if sep:
            valeurs, libelle = sep
            if (libelle and libelle[-1]["texte"].strip() in ("-", "–", "−") and valeurs[0]["type"] == "NOMBRE"
                    and 0 <= valeurs[0]["bbox"][0] - libelle[-1]["bbox"][2] <= 60
                    and libelle[-1]["bbox"][0] > x_coupure - 80):
                signe = libelle.pop()
                v = valeurs[0]
                v["valeur"] = -abs(v["valeur"]) if v["valeur"] is not None else None
                v["texte"] = "-" + v["texte"]
                v["ids"] = signe["ids"] + v["ids"]
                v["bbox"][0] = signe["bbox"][0]
            lignes_valeurs.append({"yc": l["yc"], "valeurs": valeurs,
                                   "bbox": [min(e["bbox"][0] for e in valeurs), l["bbox"][1],
                                            max(e["bbox"][2] for e in valeurs), l["bbox"][3]]})
            zone_g += libelle
        else:
            paragraphe = est_paragraphe(l)
            for e in l["elements"]:
                if e["bbox"][2] <= x_coupure + 5:
                    zone_g.append(e)
                elif not paragraphe:
                    autres_droite.append(e)
    if not lignes_valeurs:
        return resultat

    rattacher_signes_moins(lignes_valeurs)
    y_debut = min(l["bbox"][1] for l in lignes_valeurs)
    y_fin = max(l["bbox"][3] for l in lignes_valeurs)
    ancre, colonnes = detecter_colonnes(lignes_valeurs)

    # En-têtes : groupes de mots au-dessus des valeurs, rattachés à toutes les colonnes qu'ils couvrent
    candidats = [e for e in autres_droite if y_debut - FENETRE_ENTETE < e["bbox"][3] <= y_debut + 2]
    # Territoire de chaque colonne : de la mi-distance avec la voisine gauche à la mi-distance avec la droite
    for i, c in enumerate(colonnes):
        c["t0"] = (colonnes[i - 1]["x1"] + c["x0"]) / 2 if i > 0 else c["x0"] - 60
        c["t1"] = (c["x1"] + colonnes[i + 1]["x0"]) / 2 if i < len(colonnes) - 1 else c["x1"] + 60
    for g in groupes_entete(candidats):
        texte_g = " ".join(e["texte"] for e in g["elements"])
        if detecter_unite(texte_g) in ("DT", "KDT", "MDT") and not RE_ANNEE.search(texte_g):
            continue
        largeur_g = max(g["bbox"][2] - g["bbox"][0], 1)
        cibles = []
        for i, c in enumerate(colonnes):
            rec = max(0, min(g["bbox"][2], c["t1"]) - max(g["bbox"][0], c["t0"]))
            if rec >= 0.25 * largeur_g or rec >= 0.5 * (c["t1"] - c["t0"]):
                cibles.append(i)
        for i in cibles:
            colonnes[i]["entete"].append(g)
        if cibles:
            for e in g["elements"]:
                for k in e["ids"]:
                    etiquettes[k] = "ENTETE"
    for c in colonnes:
        c["entete"].sort(key=lambda g: (round(g["yc"]), g["bbox"][0]))
        c["texte_entete"] = " ".join(e["texte"] for g in c["entete"] for e in g["elements"])
        c["type"], c["annee"] = classer_colonne(c["texte_entete"], annee_n, trimestre_n, c["part_pourcent"])
    if all(c["type"] == "INCONNU" for c in colonnes) and len(colonnes) in ORDRE_PAR_DEFAUT:
        for c, t in zip(colonnes, ORDRE_PAR_DEFAUT[len(colonnes)]):
            c["type"] = t + "?"
    # Colonne avec seulement une année ("2026") à côté d'une colonne typée de l'année voisine
    # ("3e trimestre 2025") : elle hérite du même genre (en-tête à deux niveaux mal centré)
    for i, c in enumerate(colonnes):
        if c["type"] != "PERIODE_N1" or trimestre_n == 4:
            continue
        typees = [v["type"] for v in colonnes if v is not c and v["type"] != "VARIATION"]
        if "CUMUL_N1" in typees and "EXERCICE_N1" not in typees and i == len(colonnes) - 1:
            c["type"] = "EXERCICE_N1"
    for i, c in enumerate(colonnes):
        if not c["type"].startswith("PERIODE") or c["annee"] is None or annee_n is None:
            continue
        for j in (i + 1, i - 1):
            if 0 <= j < len(colonnes):
                v = colonnes[j]
                genre_v = v["type"].split("_")[0]
                if genre_v in ("TRIM", "CUMUL", "EXERCICE") and v["annee"] and abs(v["annee"] - c["annee"]) == 1:
                    suffixe = "N" if c["annee"] == annee_n else "N1" if c["annee"] == annee_n - 1 else "AUTRE"
                    c["type"] = f"{genre_v}_{suffixe}"
                    break
    if trimestre_n == 4:
        # Au T4, cumul N-1 et exercice N-1 couvrent la même période : un seul nom, CUMUL_N1
        noms = [c["type"] for c in colonnes]
        if "EXERCICE_N1" in noms and "CUMUL_N1" not in noms:
            for c in colonnes:
                if c["type"] == "EXERCICE_N1":
                    c["type"] = "CUMUL_N1"
        elif noms.count("CUMUL_N1") > 1:
            derniere = max(i for i, c in enumerate(colonnes) if c["type"] == "CUMUL_N1")
            colonnes[derniere]["type"] = "EXERCICE_N1"
    types = [c["type"] for c in colonnes]
    for i, c in enumerate(colonnes):
        c["cle"] = c["type"] if types.count(c["type"]) == 1 else f"{c['type']}#{i + 1}"
    resultat["colonnes"] = [{k: c[k] for k in ("cle", "type", "annee", "texte_entete")} for c in colonnes]
    resultat["ancrage_colonnes"] = ancre

    # Libellés
    lignes_g = [l for l in grouper_en_lignes(zone_g) if y_debut - 30 <= l["yc"] <= y_fin + 15]
    x_min_libelles = min((l["bbox"][0] for l in lignes_g), default=0)
    for l in lignes_g:
        l["bloc"] = l["elements"][0].get("bloc")
        l["pris"] = False

    paires = sorted(
        ((abs(lv["yc"] - lg["yc"]), i, j) for i, lv in enumerate(lignes_valeurs) for j, lg in enumerate(lignes_g)),
        key=lambda t: t[0],
    )
    principal = {}
    for d, i, j in paires:
        if d > DIST_LIBELLE:
            break
        if i in principal or lignes_g[j]["pris"]:
            continue
        principal[i] = j
        lignes_g[j]["pris"] = True

    libelles_de = {i: [j] for i, j in principal.items()}
    for i, j in principal.items():
        for k, lg in enumerate(lignes_g):
            if lg["pris"] or lg["bloc"] is None or lg["bloc"] != lignes_g[j]["bloc"]:
                continue
            if abs(lg["yc"] - lignes_g[j]["yc"]) > 25:
                continue
            premier = lg["elements"][0]["texte"]
            if RE_NUMEROTATION.match(premier) or premier in PUCES:
                continue
            libelles_de[i].append(k)
            lg["pris"] = True

    lignes_tableau = []
    for i, lv in enumerate(lignes_valeurs):
        js = sorted(libelles_de.get(i, []), key=lambda j: lignes_g[j]["yc"])
        libelle = " ".join(texte_ligne(lignes_g[j]) for j in js)
        valeurs, cellules_pourcent = {}, set()
        for e in lv["valeurs"]:
            c = colonnes[colonne_de(e, colonnes, ancre)]
            valeurs[c["cle"]] = e.get("valeur") if e["type"] in ("NOMBRE", "POURCENT") else None
            if e["type"] == "POURCENT":
                cellules_pourcent.add(c["cle"])
            for k in e["ids"]:
                etiquettes[k] = f"VALEUR_{c['type']}".rstrip("?")
        for j in js:
            for e in lignes_g[j]["elements"]:
                for k in e["ids"]:
                    etiquettes[k] = "LIBELLE"
        est_total = not js or libelle_sans_numero(libelle).startswith("total")
        ids_ligne = [k for e in lv["valeurs"] for k in e["ids"]] + \
                    [k for j in js for e in lignes_g[j]["elements"] for k in e["ids"]]
        lignes_tableau.append({
            "y": lv["yc"], "libelle": libelle, "valeurs": valeurs, "pourcent": sorted(cellules_pourcent),
            "ids": ids_ligne,
            "niveau": niveau_libelle(lignes_g[js[0]], x_min_libelles) if js else 0,
            "genre": "TOTAL" if est_total else "LIGNE",
        })
    for lg in lignes_g:
        if not lg["pris"]:
            t = texte_ligne(lg)
            tl = sans_accents(t)
            genre = "SECTION" if t.rstrip().endswith(":") or re.search(r"\(en [a-z]", tl) else "LIGNE_VIDE"
            lignes_tableau.append({"y": lg["yc"], "libelle": t, "valeurs": {}, "pourcent": [],
                                   "ids": [k for e in lg["elements"] for k in e["ids"]],
                                   "niveau": niveau_libelle(lg, x_min_libelles), "genre": genre})
            for e in lg["elements"]:
                for k in e["ids"]:
                    etiquettes[k] = "SECTION" if genre == "SECTION" else "LIBELLE"
    lignes_tableau.sort(key=lambda l: l["y"])

    section = ""
    texte_hors_paragraphes = " ".join(texte_ligne(l) for l in lignes if not est_paragraphe(l))
    unite_page = detecter_unite(texte_hors_paragraphes) or ""
    resultat["unite_page"] = unite_page
    for l in lignes_tableau:
        if l["genre"] == "SECTION":
            section = l["libelle"]
        l["section"] = section
        l["unite"] = detecter_unite(l["libelle"]) or detecter_unite(section) or unite_page

    exclues = {c["cle"] for c in colonnes if c["type"] == "VARIATION"}
    resultat["lignes"] = lignes_tableau
    resultat["controles"] = controles_comptables(lignes_tableau, exclues)
    statuts_lignes(lignes_tableau, resultat["controles"])
    resultat["masque_silver"] = masque_silver(resultat, len(mots), mots)
    return resultat


# ---------------------------------------------------------------------------
# 7. Contrôles comptables (uniquement quand le document l'indique clairement)
# ---------------------------------------------------------------------------
def tolerance(attendu, nb_termes):
    # chaque montant publié est arrondi : l'écart d'arrondi peut atteindre 0,5 unité par terme
    return max(0.5 * (nb_termes + 1), 2e-4 * abs(attendu))


def comparer(i_parent, i_membres, lignes, mode, nom, exclues):
    parent = lignes[i_parent]
    controles = []
    for col, vp in parent["valeurs"].items():
        if vp is None or col in exclues or col in parent["pourcent"]:
            continue
        utiles = [k for k in i_membres
                  if lignes[k]["valeurs"].get(col) is not None and col not in lignes[k]["pourcent"]]
        if not utiles:
            continue
        s = sum(lignes[k]["valeurs"][col] for k in utiles)
        tol = tolerance(vp, len(utiles))
        ok = abs(s - vp) <= tol if mode == "egal" else s <= vp + tol
        controles.append({"controle": nom, "colonne": col, "attendu": vp, "somme": round(s, 3),
                          "mode": mode, "ok": ok, "lignes": [i_parent] + utiles,
                          "type_ecart": "" if ok else type_ecart(s, vp)})
    return controles


def type_ecart(somme, attendu):
    if attendu == 0:
        return "attendu_nul"
    r = somme / attendu
    if abs(abs(r) - 1) < 0.01 and r < 0:
        return "signe"
    if abs(r - 1) < 0.01:
        return "petit_ecart"
    if abs(r - 2) < 0.02:
        return "double_comptage"
    if r < 1:
        return "somme_trop_petite"
    return "somme_trop_grande"


def controles_comptables(lignes, exclues):
    controles = []
    n = len(lignes)
    ys = [l["y"] for l in lignes if l["valeurs"]]
    ecarts = sorted(b - a for a, b in zip(ys, ys[1:]))
    seuil_bloc = 1.8 * ecarts[len(ecarts) // 2] if ecarts else 1e9

    def coupure(k1, k2):
        return abs(lignes[k2]["y"] - lignes[k1]["y"]) > seuil_bloc

    for i, l in enumerate(lignes):
        if l["genre"] == "LIGNE" and l["niveau"] == 0 and l["valeurs"]:
            enfants = []
            for k in range(i + 1, n):
                if coupure(k - 1, k):
                    break
                if lignes[k]["niveau"] == 1 and lignes[k]["genre"] in ("LIGNE", "LIGNE_VIDE"):
                    enfants.append(k)
                else:
                    break
            if enfants:
                lib = sans_accents(l["libelle"])
                if "dont" in lib:
                    mode = "inferieur"
                elif (lib.rstrip().endswith(":") or re.search(r"repart|ventil|compos|detail", lib)
                      or all(commence_par_puce(lignes[k]["libelle"]) for k in enfants)):
                    mode = "egal"
                else:
                    mode = None
                if mode:
                    controles += comparer(i, enfants, lignes, mode, f"enfants de '{l['libelle'][:40]}'", exclues)
        if l["genre"] == "TOTAL":
            membres = []
            for k in range(i - 1, -1, -1):
                if lignes[k]["genre"] in ("SECTION", "TOTAL") or coupure(k, k + 1):
                    break
                if lignes[k]["genre"] == "LIGNE" and lignes[k]["valeurs"]:
                    membres.append(k)
            if membres:
                niveau_min = min(lignes[k]["niveau"] for k in membres)
                membres = [k for k in membres if lignes[k]["niveau"] == niveau_min]
                controles += comparer(i, membres, lignes, "egal",
                                      f"total de '{(l['libelle'] or l['section'])[:40]}'", exclues)
    return controles


def statuts_lignes(lignes, controles):
    """verifiee : la ligne participe à au moins un contrôle réussi et à aucun contrôle raté."""
    ok, ko = set(), set()
    for c in controles:
        (ok if c["ok"] else ko).update(c["lignes"])
    for i, l in enumerate(lignes):
        l["statut"] = "contestee" if i in ko else "verifiee" if i in ok else "non_verifiee"


def masque_silver(page_resultat, nb_mots, mots):
    """Mots dont l'étiquette automatique est fiable (utilisables pour l'entraînement silver)."""
    masque = [False] * nb_mots
    lignes = page_resultat["lignes"]
    colonnes_ok = page_resultat["colonnes"] and not any(type_incomplet(c["type"]) for c in page_resultat["colonnes"])
    if not lignes:
        return masque
    y_min = min(l["y"] for l in lignes) - 40
    y_max = max(l["y"] for l in lignes) + 15
    etiquettes = page_resultat["etiquettes"]
    for k in range(nb_mots):
        y = yc(mots[k]["bbox"])
        if etiquettes[k] == "AUTRE" and not (y_min <= y <= y_max):
            masque[k] = True                       # texte hors du tableau
        elif etiquettes[k] == "ENTETE" and colonnes_ok:
            masque[k] = True
    if colonnes_ok:
        for l in lignes:
            if l["statut"] == "verifiee":
                for k in l["ids"]:
                    masque[k] = True
    return masque


# ---------------------------------------------------------------------------
# Affichage et traitement du corpus
# ---------------------------------------------------------------------------
def formater(v):
    return "—" if v is None else f"{v:,.3f}".replace(",", " ")


def afficher(res):
    print(f"\n=== {res['emetteur']} {res['periode']} page {res['page']} "
          f"(colonnes alignées : {res.get('ancrage_colonnes', '-')}) ===")
    print("Colonnes :")
    for c in res["colonnes"]:
        print(f"  {c['cle']:<16} année={c['annee']}  en-tête='{c['texte_entete']}'")
    print("Lignes :")
    for l in res["lignes"]:
        vals = "  ".join(f"{k}={formater(v)}" for k, v in l["valeurs"].items())
        retrait = "    " * l["niveau"]
        print(f"  [{l['genre']:<10}] {retrait}{l['libelle'][:55]:<55} {vals}")
    ok = sum(c["ok"] for c in res["controles"])
    print(f"Contrôles comptables : {ok}/{len(res['controles'])} OK")
    for c in res["controles"]:
        if not c["ok"]:
            print(f"  ECHEC ({c['type_ecart']}) {c['controle']} [{c['colonne']}] "
                  f"attendu={formater(c['attendu'])} somme={formater(c['somme'])}")
    statuts = [l.get("statut") for l in res["lignes"] if l["valeurs"]]
    print(f"Lignes vérifiées : {statuts.count('verifiee')} / {len(statuts)}  |  "
          f"mots utilisables en silver : {sum(res.get('masque_silver', []))} / {len(res['etiquettes'])}")


def main(fichier):
    if fichier:
        page = json.loads(Path(fichier).read_text(encoding="utf-8"))
        afficher(reconstruire_page(page))
        return

    index = pd.read_csv(INDEX, dtype=str).fillna("")
    index = index[index["source_texte"] == "natif"]
    stats, tous_controles = [], []
    for row in tqdm(index.to_dict("records")):
        page = json.loads(Path(row["json"]).read_text(encoding="utf-8"))
        res = reconstruire_page(page)
        dossier = SORTIE / row["doc_id"]
        dossier.mkdir(parents=True, exist_ok=True)
        (dossier / f"p{int(row['page']):03d}.json").write_text(
            json.dumps(res, ensure_ascii=False), encoding="utf-8")
        types = [c["type"] for c in res["colonnes"]]
        stats.append({
            "doc_id": row["doc_id"], "emetteur": row["emetteur"], "periode": row["periode"],
            "page": row["page"], "json": row["json"], "image": row["image"],
            "nb_lignes_valeurs": sum(1 for l in res["lignes"] if l["valeurs"]),
            "nb_colonnes": len(types), "colonnes": "|".join(types),
            "colonnes_incompletes": sum(type_incomplet(t) for t in types),
            "nb_controles": len(res["controles"]),
            "nb_controles_ok": sum(c["ok"] for c in res["controles"]),
            "nb_lignes_verifiees": sum(1 for l in res["lignes"] if l.get("statut") == "verifiee" and l["valeurs"]),
            "nb_lignes_contestees": sum(1 for l in res["lignes"] if l.get("statut") == "contestee" and l["valeurs"]),
            "nb_mots_silver": sum(res.get("masque_silver", [])),
            "nb_mots": len(res["etiquettes"]),
        })
        tous_controles.extend({**c, "emetteur": row["emetteur"]} for c in res["controles"])
    df = pd.DataFrame(stats)
    df.to_csv("data/reconstruction_stats.csv", index=False)

    avec = df[df["nb_lignes_valeurs"] > 0]
    docs_sans = sorted(set(df["doc_id"]) - set(avec["doc_id"]))
    print(f"Pages natives traitées         : {len(df)}")
    print(f"Pages avec tableau reconstruit : {len(avec)}")
    print(f"Documents sans aucun tableau   : {len(docs_sans)} / {df['doc_id'].nunique()}")
    print(f"Lignes de valeurs extraites    : {df['nb_lignes_valeurs'].sum()}")
    print(f"Pages où toutes les colonnes sont identifiées : {(avec['colonnes_incompletes'] == 0).mean():.1%}")
    print(f"Contrôles comptables           : {df['nb_controles_ok'].sum()} / {df['nb_controles'].sum()} OK "
          f"({df['nb_controles_ok'].sum() / max(df['nb_controles'].sum(), 1):.1%})")
    print(f"Lignes de valeurs vérifiées    : {df['nb_lignes_verifiees'].sum()} "
          f"(contestées : {df['nb_lignes_contestees'].sum()})")
    print(f"Mots utilisables en silver     : {df['nb_mots_silver'].sum()} / {df['nb_mots'].sum()} "
          f"({df['nb_mots_silver'].sum() / max(df['nb_mots'].sum(), 1):.1%})")
    ctrl = pd.DataFrame(tous_controles)
    if len(ctrl):
        echecs_ctrl = ctrl[~ctrl["ok"]]
        echecs_ctrl.drop(columns=["lignes"]).to_csv("data/controles_en_echec.csv", index=False)
        print("\nTypes d'écart des contrôles en échec :")
        print(echecs_ctrl["type_ecart"].value_counts().to_string())
        print("\nÉmetteurs avec le plus de contrôles en échec :")
        print(echecs_ctrl["emetteur"].value_counts().head(10).to_string())
    print("\nSchémas de colonnes les plus fréquents :")
    print(avec["colonnes"].value_counts().head(12).to_string())

    # Exemples à examiner pour chaque type d'échec
    echecs = {
        "documents_sans_tableau": df[df["doc_id"].isin(docs_sans) & (df["page"] == "1")],
        "colonnes_incompletes": avec[avec["colonnes_incompletes"] > 0],
        "controles_en_echec": df[df["nb_controles_ok"] < df["nb_controles"]],
    }
    lignes_ex = []
    for nom, sous in echecs.items():
        ex = sous.drop_duplicates("emetteur").sample(n=min(5, sous["emetteur"].nunique()), random_state=0) if len(sous) else sous
        for r in ex.to_dict("records"):
            lignes_ex.append({"categorie": nom, "emetteur": r["emetteur"], "periode": r["periode"],
                              "json": r["json"], "image": r["image"]})
    pd.DataFrame(lignes_ex).to_csv("data/exemples_echecs.csv", index=False)
    print("\nExemples à examiner (data/exemples_echecs.csv) :")
    for r in lignes_ex:
        print(f"  [{r['categorie']}] {r['emetteur']} {r['periode']} -> {r['json']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fichier", default="")
    main(parser.parse_args().fichier)