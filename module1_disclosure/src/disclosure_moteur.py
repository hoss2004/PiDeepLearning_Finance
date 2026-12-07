"""
Moteur du Disclosure Reader (module 1 d'InvestIQ), sans interface.

Utilisé par :
  - src/app.py                 la démo Gradio autonome
  - site/documents_router.py   la page /documents du site InvestIQ (FastAPI)

    import disclosure_moteur as moteur
    moteur.charger_modele("module1_disclosure/modele_disclosure_reader")
    resultat = moteur.analyser_pdf("rapport.pdf")      # page du tableau trouvée automatiquement
"""
import base64
import io
import threading
import re
import sys
from pathlib import Path

import pandas as pd
import pymupdf
import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, LayoutLMv3ForTokenClassification

sys.path.insert(0, str(Path(__file__).parent))
import reconstruire as R  # noqa: E402
import redaction  # noqa: E402

# Même découpage qu'à l'entraînement (copie de entrainer.py, pour ne pas dépendre de scikit-learn)
MOTS_CONTEXTE = 60
RE_ENTETE = re.compile(r"(?<!\d)(19|20)\d{2}(?!\d)|\d{1,2}/\d{1,2}/\d{2,4}|trim|cumul|exercice|semestre|"
                       r"var|[ée]vol|ann[ée]e|p[ée]riode|mois|janvier|d[ée]cembre|septembre|juin|mars", re.I)


def mots_contexte(words, bboxes):
    lignes = {}
    for k, b in enumerate(bboxes):
        lignes.setdefault(round((b[1] + b[3]) / 8), []).append(k)
    choisis = []
    for cle in sorted(lignes):
        ks = lignes[cle]
        if len(ks) <= 25 and any(RE_ENTETE.search(words[k]) for k in ks):
            choisis += sorted(ks, key=lambda k: bboxes[k][0])
        if len(choisis) >= MOTS_CONTEXTE:
            break
    return choisis[:MOTS_CONTEXTE]

pymupdf.TOOLS.mupdf_display_errors(False)

DPI = 150
MOTS_PAR_MORCEAU = 120
GAP_CELLULE = 12

COULEURS = {
    "ENTETE_COLONNE": "#757575", "SECTION": "#6d4c41", "LIBELLE": "#1565c0", "LIBELLE_ENFANT": "#64b5f6",
    "UNITE": "#8e24aa", "VAL_TRIM_N": "#2e7d32", "VAL_TRIM_N1": "#81c784", "VAL_CUMUL_N": "#ef6c00",
    "VAL_CUMUL_N1": "#ffb74d", "VAL_EXERCICE_N1": "#c62828", "VAL_VARIATION": "#00838f", "VAL_AUTRE": "#f9a825",
}
COLONNES = {
    "VAL_TRIM_N": "Trimestre N", "VAL_TRIM_N1": "Trimestre N-1", "VAL_CUMUL_N": "Cumul N",
    "VAL_CUMUL_N1": "Cumul N-1", "VAL_EXERCICE_N1": "Exercice N-1", "VAL_VARIATION": "Variation",
    "VAL_AUTRE": "Autre",
}
COLONNES_REGLES = {
    "TRIM_N": "Trimestre N", "TRIM_N1": "Trimestre N-1", "CUMUL_N": "Cumul N", "CUMUL_N1": "Cumul N-1",
    "EXERCICE_N1": "Exercice N-1", "VARIATION": "Variation",
}
NOMS_UNITES = {"DT": "dinars", "KDT": "milliers de dinars", "MDT": "millions de dinars"}

MODELE, PROCESSOR, APPAREIL = None, None, "cpu"


# ---------------------------------------------------------------------------
# Lecture de la page et prédiction
# ---------------------------------------------------------------------------
def lire_page(page):
    l, h = page.rect.width, page.rect.height
    mots = []
    for x0, y0, x1, y1, texte, bloc, ligne, _ in page.get_text("words"):
        if texte.strip():
            mots.append({"texte": texte, "bloc": bloc, "ligne": ligne,
                         "bbox": [max(0, min(1000, int(round(1000 * v / d))))
                                  for v, d in ((x0, l), (y0, h), (x1, l), (y1, h))]})
    pix = page.get_pixmap(dpi=DPI)
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return mots, image


@torch.no_grad()
def predire(mots, image):
    """Même découpage qu'à l'entraînement : morceaux de 120 mots + lignes d'en-tête en contexte."""
    id2label = MODELE.config.id2label
    textes, boites = [m["texte"] for m in mots], [m["bbox"] for m in mots]
    contexte = mots_contexte(textes, boites)
    labels, confiances = ["AUTRE"] * len(mots), [0.0] * len(mots)
    for debut in range(0, len(mots), MOTS_PAR_MORCEAU):
        fin = min(debut + MOTS_PAR_MORCEAU, len(mots))
        ids = sorted(set(contexte) | set(range(debut, fin)))
        enc = PROCESSOR(image, [textes[k] for k in ids], boxes=[boites[k] for k in ids],
                        truncation=True, max_length=512, return_tensors="pt")
        ids_mots = enc.word_ids(batch_index=0)
        probas = MODELE(**{k: v.to(APPAREIL) for k, v in enc.items()}).logits[0].softmax(-1).cpu()
        vus = set()
        for pos, w in enumerate(ids_mots):
            if w is not None and w not in vus:
                vus.add(w)
                k = ids[w]
                if debut <= k < fin:
                    c, i = probas[pos].max(-1)
                    labels[k] = id2label[int(i)]
                    confiances[k] = float(c)
    return labels, confiances


# ---------------------------------------------------------------------------
# Assemblage : des étiquettes par mot -> un tableau
# ---------------------------------------------------------------------------
def segments_de_ligne(ligne):
    """Regroupe les mots voisins de même étiquette (ex. '678' '876' '691,7' -> une cellule)."""
    segs = []
    for e in ligne["elements"]:
        ecart = e["bbox"][0] - segs[-1]["bbox"][2] if segs else 1e9
        signe_moins = segs and segs[-1]["texte"].strip() in ("-", "–", "−") and ecart <= 60
        if segs and segs[-1]["label"] == e["label"] and (ecart <= GAP_CELLULE or signe_moins):
            s = segs[-1]
            s["texte"] += " " + e["texte"]
            s["bbox"][2] = e["bbox"][2]
            s["confs"].append(e["conf"])
        else:
            segs.append({"texte": e["texte"], "label": e["label"], "bbox": list(e["bbox"]), "confs": [e["conf"]]})
    return segs


def valeur(texte):
    t = texte.strip()
    if R.sans_accents(t) in R.VIDES:
        return None
    return R.valeur_numerique(t)


def assembler(mots, labels, confs):
    elements = [{**m, "label": l, "conf": c} for m, l, c in zip(mots, labels, confs)]
    lignes = R.grouper_en_lignes(elements)
    rangees, libelles_seuls = [], []
    for ligne in lignes:
        segs = segments_de_ligne(ligne)
        cellules = [s for s in segs if s["label"].startswith("VAL_")]
        libs = [s for s in segs if s["label"] in ("LIBELLE", "LIBELLE_ENFANT", "SECTION")]
        if cellules:
            rangees.append({"y": ligne["yc"], "cellules": cellules, "libs": libs})
        elif libs:
            libelles_seuls.append({"y": ligne["yc"], "libs": libs, "pris": False})

    # Lignes de valeurs sans libellé sur la même ligne : on prend le libellé le plus proche
    for r in rangees:
        if not r["libs"]:
            proches = [l for l in libelles_seuls if not l["pris"] and abs(l["y"] - r["y"]) <= 12]
            if proches:
                choix = min(proches, key=lambda l: abs(l["y"] - r["y"]))
                choix["pris"] = True
                r["libs"] = choix["libs"]
    # Libellés sur plusieurs lignes : on les rattache à la ligne de valeurs voisine
    for l in libelles_seuls:
        if l["pris"] or any(s["label"] == "SECTION" for s in l["libs"]):
            continue
        voisines = [r for r in rangees if abs(r["y"] - l["y"]) <= 14]
        if voisines:
            r = min(voisines, key=lambda r: abs(r["y"] - l["y"]))
            r["libs"] = r["libs"] + l["libs"] if l["y"] > r["y"] else l["libs"] + r["libs"]
            l["pris"] = True

    sortie = []
    for l in libelles_seuls:
        if not l["pris"]:
            sortie.append({"y": l["y"], "Type": "Section" if any(s["label"] == "SECTION" for s in l["libs"]) else "Ligne",
                           "Libellé": " ".join(s["texte"] for s in l["libs"])})
    for r in rangees:
        d = {"y": r["y"],
             "Type": "Détail" if any(s["label"] == "LIBELLE_ENFANT" for s in r["libs"]) else "Ligne",
             "Libellé": " ".join(s["texte"] for s in r["libs"])}
        for c in r["cellules"]:
            nom = COLONNES.get(c["label"], "Autre")
            if nom in d:
                nom = f"{nom} (2)"
            d[nom] = valeur(c["texte"])
        confs = [x for c in r["cellules"] for x in c["confs"]]
        d["Confiance"] = round(100 * sum(confs) / len(confs))
        sortie.append(d)
    sortie.sort(key=lambda d: d["y"])
    df = pd.DataFrame(sortie).drop(columns=["y"]) if sortie else pd.DataFrame()
    ordre = ["Type", "Libellé"] + [c for c in COLONNES.values() if c in df.columns] + \
            [c for c in df.columns if c not in ("Type", "Libellé", "Confiance") and c not in COLONNES.values()] + \
            (["Confiance"] if "Confiance" in df.columns else [])
    return df[ordre] if len(df) else df


def dessiner(image, mots, labels):
    img = image.copy()
    d = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    for m, l in zip(mots, labels):
        if l == "AUTRE":
            continue
        x0, y0, x1, y1 = m["bbox"]
        c = COULEURS.get(l, "#000000")
        rgb = tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))
        box = [x0 * w / 1000 - 1, y0 * h / 1000 - 1, x1 * w / 1000 + 1, y1 * h / 1000 + 1]
        d.rectangle(box, outline=rgb + (255,), fill=rgb + (40,), width=2)
    return img


# ---------------------------------------------------------------------------
# Comparaison avec les règles
# ---------------------------------------------------------------------------
def detecter_periode(texte):
    t = R.sans_accents(texte)
    m = re.search(r"\b([1-4])\s*(?:er|eme|e|°)?\s*trimestre\s*(?:de\s*l'annee\s*|de\s*)?(20\d{2})", t)
    if m:
        return f"{m.group(2)}-T{m.group(1)}"
    mots = {"premier": 1, "deuxieme": 2, "second": 2, "troisieme": 3, "quatrieme": 4}
    m = re.search(r"\b(premier|deuxieme|second|troisieme|quatrieme)\s+trimestre\s*(20\d{2})", t)
    if m:
        return f"{m.group(2)}-T{mots[m.group(1)]}"
    return ""


def tableau_regles(mots, periode, num_page):
    res = R.reconstruire_page({"doc_id": "demo", "page": num_page, "periode": periode, "mots": mots})
    cle_vers_type = {c["cle"]: c["type"] for c in res["colonnes"]}
    lignes = []
    for l in res["lignes"]:
        d = {"Type": {"SECTION": "Section", "TOTAL": "Ligne"}.get(l["genre"], "Détail" if l["niveau"] == 1 else "Ligne"),
             "Libellé": l["libelle"]}
        for cle, v in l["valeurs"].items():
            t = cle_vers_type.get(cle, cle).rstrip("?")
            nom = COLONNES_REGLES.get(t, "Autre")
            d[nom if nom not in d else f"{nom} (2)"] = v
        lignes.append(d)
    return pd.DataFrame(lignes)


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
def formater(df):
    def f(v):
        if isinstance(v, float):
            if v != v:
                return ""
            s = f"{v:,.3f}".rstrip("0").rstrip(".")
            return s.replace(",", " ").replace(".", ",")
        return v
    return df.apply(lambda col: col.map(f)) if len(df) else df


# ---------------------------------------------------------------------------
# Interprétation en langage simple (sans IA générative : uniquement des calculs sur les chiffres lus)
# ---------------------------------------------------------------------------
FACTEURS = {"DT": 1, "KDT": 1_000, "MDT": 1_000_000}
MOTS_CLES = ["chiffre d", "produit net bancaire", "pnb", "revenu", "vente", "production", "prime",
             "depot", "credit", "encours", "resultat", "total", "investissement", "endettement",
             "marge", "mise en force", "approbation", "capitaux propres"]
RE_NON_MONETAIRE = re.compile(r"quantite|\bhl\b|nombre|effectif|ratio|\btaux\b|%|\bpieces?\b|tonnes?|"
                              r"\bunites?\b|caisses?|\bjours?\b|\ben j\b|coefficient|marge d.ebitda")
RE_STOCK = re.compile(r"encours|depot|capitaux propres|emprunt|endettement|portefeuille|tresorerie|effectif|"
                      r"ressources|structure|dette|creances|solde")
FIN_MOIS = {1: "mars", 2: "juin", 3: "septembre", 4: "décembre"}


def detecter_societe(texte):
    """Le nom qui précède « publie ci-dessous ses indicateurs »."""
    m = re.search(r"([^.:\n]{2,120}?)\s+publie", texte)
    if not m:
        return ""
    avant = m.group(1)
    debuts = [x.end() for x in re.finditer(r"\b(?:La|Le|L['’])\s*", avant)]
    nom = avant[debuts[-1]:] if debuts else avant
    nom = nom.strip(" «»\"–-")
    nom = re.sub(r"^soci[ée]t[ée]\s+(?=[A-Z«])", "", nom)
    return (nom[:1].upper() + nom[1:])[:80]


def nettoyer_libelle(lib):
    lib = re.sub(r"^\s*([ivx]{1,4}|\d{1,2}|[a-z])\s*[.\-)]\s*", "", lib, flags=re.I)
    lib = lib.lstrip("·•-–*  ").strip()
    lib = re.sub(r"\s*(,\s*dont|dont|r[ée]partis?\s+en|r[ée]parties\s+en)\s*:?\s*$", "", lib, flags=re.I)
    lib = lib.rstrip(" :*").strip()
    if lib.isupper():
        lib = lib[:1] + lib[1:].lower()
    return lib


def montant_lisible(v, facteur, monetaire):
    if not monetaire:
        return f"{v:,.0f}".replace(",", " ")
    dinars = v * facteur
    a = abs(dinars)
    if a >= 1e9:
        t = f"{dinars / 1e9:,.2f} milliards de dinars"
    elif a >= 1e6:
        t = f"{dinars / 1e6:,.1f} millions de dinars"
    elif a >= 1e3:
        t = f"{dinars / 1e3:,.0f} mille dinars"
    else:
        t = f"{dinars:,.0f} dinars"
    return t.replace(",", " ").replace(".", ",")


def noms_periodes(periode):
    if not re.match(r"\d{4}-T[1-4]", periode or ""):
        return None
    an, q = int(periode[:4]), int(periode[-1])
    ordinal = {1: "1er", 2: "2e", 3: "3e", 4: "4e"}[q]
    mois = 3 * q
    return {
        "an": an, "q": q,
        "trim": f"au {ordinal} trimestre {an}", "trim1": f"au {ordinal} trimestre {an - 1}",
        "cumul": (f"au {ordinal} trimestre {an}" if q == 1 else
                  f"sur l'année {an}" if q == 4 else f"sur les {mois} premiers mois de {an}"),
        "cumul1": f"à la même période de {an - 1}",
        "colonnes": {"Trimestre N": f"T{q} {an}", "Trimestre N-1": f"T{q} {an - 1}",
                     "Cumul N": f"Cumul {an}" if q > 1 else f"T1 {an} (cumul)",
                     "Cumul N-1": f"Cumul {an - 1}" if q > 1 else f"T1 {an - 1} (cumul)",
                     "Exercice N-1": f"Année {an - 1}"},
    }


def nombre(v):
    return isinstance(v, (int, float)) and v == v


def interpreter(df, periode, unite, societe, confiance):
    P = noms_periodes(periode)
    facteur = FACTEURS.get(unite, 1)
    unite_connue = unite in FACTEURS
    constats = []
    if len(df):
        for _, r in df.iterrows():
            if r.get("Type") == "Section" or not r.get("Libellé"):
                continue
            lib = nettoyer_libelle(str(r["Libellé"]))
            if len(lib) < 3:
                continue
            paires = [("Trimestre N", "Trimestre N-1", "trim", "trim1"), ("Cumul N", "Cumul N-1", "cumul", "cumul1")]
            for cn, cn1, pn, pn1 in paires:
                vn, vn1 = r.get(cn), r.get(cn1)
                if nombre(vn) and nombre(vn1):
                    cle = R.sans_accents(lib)
                    monetaire = unite_connue and not RE_NON_MONETAIRE.search(cle)
                    evol = (vn - vn1) / abs(vn1) * 100 if vn1 else None
                    priorite = 0 if r.get("Type") == "Détail" else (2 if any(k in cle for k in MOTS_CLES) else 1)
                    if P and pn == "cumul" and RE_STOCK.search(cle):
                        # un solde (dépôts, encours...) se lit à une date, pas sur une période
                        periode_n = f"à fin {FIN_MOIS[P['q']]} {P['an']}"
                        periode_n1 = f"à fin {FIN_MOIS[P['q']]} {P['an'] - 1}"
                    else:
                        periode_n = P[pn] if P else "sur la période"
                        periode_n1 = P[pn1] if P else "à la période précédente"
                    constats.append({"libelle": lib, "vn": vn, "vn1": vn1, "evol": evol, "monetaire": monetaire,
                                     "periode": periode_n, "periode1": periode_n1, "priorite": priorite})
                    break

    titre = f"## {societe or 'Rapport analysé'}"
    if P:
        titre += f" — {P['trim'].replace('au ', '').capitalize()}"
    lignes = [titre]
    niveau = "élevée ✅" if confiance >= 90 else "moyenne ⚠️ (à vérifier)" if confiance >= 75 else "faible ❌ (à vérifier)"
    lignes.append(f"Montants exprimés en **{NOMS_UNITES.get(unite, 'unité non détectée')}** dans le rapport · "
                  f"Fiabilité de la lecture : **{niveau}**")

    if not constats:
        lignes.append("\n> Aucun indicateur comparable n'a été trouvé sur cette page. "
                      "Essayez une autre page du rapport (celle qui contient le tableau).")
        return "\n\n".join(lignes), [], []

    for c in constats:
        c["texte_n"] = montant_lisible(c["vn"], facteur, c["monetaire"])
        c["texte_n1"] = montant_lisible(c["vn1"], facteur, c["monetaire"])
        if c["evol"] is None:
            c["texte_evol"] = ""
        elif abs(c["evol"]) <= 1:
            c["texte_evol"] = "stable"
        else:
            c["texte_evol"] = f"{c['evol']:+.1f} %".replace(".", ",")

    hausses = sum(1 for c in constats if c["evol"] is not None and c["evol"] > 1)
    baisses = sum(1 for c in constats if c["evol"] is not None and c["evol"] < -1)
    lignes.append(f"### En bref\nSur **{len(constats)} indicateurs** comparés à l'an dernier : "
                  f"**{hausses} en hausse** 📈, **{baisses} en baisse** 📉, "
                  f"{len(constats) - hausses - baisses} stable(s).")

    principaux = sorted(constats, key=lambda c: -c["priorite"])[:5]
    lignes.append("### Les chiffres à retenir")
    for c in principaux:
        if c["evol"] is None:
            tendance = ""
        elif abs(c["evol"]) <= 1:
            tendance = "stable ➖ par rapport"
        elif c["evol"] > 0:
            tendance = f"**en hausse de {c['evol']:.1f} %** 📈 par rapport".replace(".", ",")
        else:
            tendance = f"**en baisse de {abs(c['evol']):.1f} %** 📉 par rapport".replace(".", ",")
        phrase = f"- **{c['libelle']}** : {montant_lisible(c['vn'], facteur, c['monetaire'])} {c['periode']}"
        if tendance:
            phrase += f", {tendance} {c['periode1']} ({montant_lisible(c['vn1'], facteur, c['monetaire'])})."
        lignes.append(phrase)

    avec_evol = [c for c in constats if c["evol"] is not None and abs(c["vn1"]) > 0]
    if len(avec_evol) >= 3:
        haut = max(avec_evol, key=lambda c: c["evol"])
        bas = min(avec_evol, key=lambda c: c["evol"])
        lignes.append("### Ce qui ressort")
        if haut["evol"] > 1:
            lignes.append(f"- La plus forte progression : **{haut['libelle']}** "
                          f"(+{haut['evol']:.1f} %).".replace(".", ",", 1))
        if bas["evol"] < -1:
            lignes.append(f"- Le plus fort recul : **{bas['libelle']}** ({bas['evol']:.1f} %).".replace(".", ",", 1))

    lignes.append("\n<sub>Ces phrases sont calculées directement à partir des chiffres lus par le modèle : "
                  "aucun chiffre n'est inventé. Le détail complet est dans l'onglet « Tableau complet ».</sub>")
    return "\n\n".join(lignes), sorted(constats, key=lambda c: -c["priorite"])[:8], constats


# ---------------------------------------------------------------------------
# Présentation simple : en-tête, cartes de chiffres clés, phrases
# ---------------------------------------------------------------------------
VERT, ROUGE, GRIS_TXT = "#1b873f", "#c62828", "#6b7280"


def evolution_badge(c):
    if c["evol"] is None:
        return ""
    if abs(c["evol"]) <= 1:
        return f"<span style='color:{GRIS_TXT};font-weight:600'>= stable</span>"
    couleur, fleche = (VERT, "▲") if c["evol"] > 0 else (ROUGE, "▼")
    return f"<span style='color:{couleur};font-weight:700'>{fleche} {c['texte_evol']}</span>"


def entete_html(societe, titre_periode, fiabilite, unite):
    badge = {"élevée": ("#e7f6ec", VERT, "Lecture fiable"),
             "moyenne": ("#fff4e5", "#b45309", "Lecture à vérifier"),
             "faible": ("#fdecec", ROUGE, "Lecture incertaine")}[fiabilite]
    return f"""
<div style="padding:18px 20px;border-radius:14px;border:1px solid rgba(128,128,128,.25)">
  <div style="font-size:26px;font-weight:700">{societe or "Rapport analysé"}</div>
  <div style="font-size:16px;opacity:.8;margin-top:4px">Résultats du {titre_periode}</div>
  <div style="margin-top:10px">
    <span style="background:{badge[0]};color:{badge[1]};padding:4px 10px;border-radius:999px;font-size:13px;font-weight:600">
      {badge[2]}</span>
    <span style="font-size:13px;opacity:.7;margin-left:8px">Montants convertis en dinars
      {"(le rapport est en " + NOMS_UNITES[unite] + ")" if unite in NOMS_UNITES and unite != "DT" else ""}</span>
  </div>
</div>"""


def cartes_html(constats):
    cartes = []
    for c in constats[:4]:
        d = redaction.definition(c["libelle"])
        cartes.append(f"""
<div style="padding:16px;border-radius:14px;border:1px solid rgba(128,128,128,.25)">
  <div style="font-size:15px;font-weight:600">{c['libelle']}</div>
  <div style="font-size:12.5px;opacity:.65;min-height:32px;margin-top:2px">{d[:1].upper() + d[1:] if d else "&nbsp;"}</div>
  <div style="font-size:21px;font-weight:700;margin-top:8px;line-height:1.2">{c['texte_n']}</div>
  <div style="font-size:12.5px;opacity:.7">{c['periode']}</div>
  <div style="font-size:16px;margin-top:8px">{evolution_badge(c)}</div>
  <div style="font-size:12.5px;opacity:.7">contre {c['texte_n1']} {c['periode1']}</div>
</div>""")
    return ("<div style='display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px;"
            f"margin-top:12px'>{''.join(cartes)}</div>")


def phrases_simples(societe, constats, tous):
    hausses = sum(1 for c in tous if c["evol"] is not None and c["evol"] > 1)
    baisses = sum(1 for c in tous if c["evol"] is not None and c["evol"] < -1)
    nom = societe or "la société"
    if hausses >= 2 * max(baisses, 1):
        tendance = f"📈 **Dans l'ensemble, l'activité de {nom} progresse par rapport à l'an dernier**"
    elif baisses >= 2 * max(hausses, 1):
        tendance = f"📉 **Dans l'ensemble, l'activité de {nom} recule par rapport à l'an dernier**"
    else:
        tendance = "↕️ **Les résultats sont contrastés** : certains chiffres progressent, d'autres reculent"
    lignes = [tendance + f" ({hausses} chiffres en hausse, {baisses} en baisse).", ""]
    for c in constats[:5]:
        d = redaction.definition(c["libelle"])
        sujet = f"**{c['libelle']}**" + (f" ({d})" if d else "")
        if c["evol"] is None or abs(c["evol"]) <= 1:
            suite = "est stable"
        elif c["evol"] > 0:
            suite = f"augmente de **{c['texte_evol'].lstrip('+')}**"
        else:
            suite = f"baisse de **{c['texte_evol'].lstrip('-')}**"
        lignes.append(f"- {sujet} : {c['texte_n']} {c['periode']}. Ce chiffre {suite} par rapport {c['periode1']}.")
    avec = [c for c in tous if c["evol"] is not None]
    if len(avec) >= 3:
        haut, bas = max(avec, key=lambda c: c["evol"]), min(avec, key=lambda c: c["evol"])
        lignes.append("")
        if haut["evol"] > 1:
            lignes.append(f"🔼 Plus forte hausse : **{haut['libelle']}** ({haut['texte_evol']}).")
        if bas["evol"] < -1:
            lignes.append(f"🔽 Plus forte baisse : **{bas['libelle']}** ({bas['texte_evol']}).")
    return "\n".join(lignes)


# ---------------------------------------------------------------------------
# Analyse d'un PDF
# ---------------------------------------------------------------------------
RE_NB = re.compile(r"^\(?-?\d[\d\s.,]*\)?%?$")


def meilleure_page(doc):
    """La page qui contient le plus de nombres = la page du tableau."""
    scores = [sum(1 for w in p.get_text("words") if RE_NB.match(w[4])) for p in doc]
    return scores.index(max(scores)) + 1


LEGENDE_LABELS = [("Nom d'une ligne", "LIBELLE"), ("Ligne de détail", "LIBELLE_ENFANT"),
                  ("Titre de colonne", "ENTETE_COLONNE"), ("Chiffre du trimestre", "VAL_TRIM_N"),
                  ("Même trimestre l'an dernier", "VAL_TRIM_N1"), ("Depuis janvier", "VAL_CUMUL_N"),
                  ("Depuis janvier l'an dernier", "VAL_CUMUL_N1"), ("Année précédente", "VAL_EXERCICE_N1"),
                  ("Évolution", "VAL_VARIATION")]

LEGENDE = " ".join(
    f"<span style='display:inline-block;margin:2px 6px;padding:1px 6px;border:2px solid {c};border-radius:4px'>{n}</span>"
    for n, c in [("Nom d'une ligne", COULEURS["LIBELLE"]), ("Ligne de détail", COULEURS["LIBELLE_ENFANT"]),
                 ("Titre de colonne", COULEURS["ENTETE_COLONNE"]), ("Chiffre du trimestre", COULEURS["VAL_TRIM_N"]),
                 ("Même trimestre l'an dernier", COULEURS["VAL_TRIM_N1"]), ("Depuis janvier", COULEURS["VAL_CUMUL_N"]),
                 ("Depuis janvier l'an dernier", COULEURS["VAL_CUMUL_N1"]), ("Année précédente", COULEURS["VAL_EXERCICE_N1"]),
                 ("Évolution", COULEURS["VAL_VARIATION"])])




# ---------------------------------------------------------------------------
# Chargement du modèle et analyse complète d'un PDF (sans interface)
# ---------------------------------------------------------------------------
_VERROU = threading.Lock()


def charger_modele(chemin):
    """Charge le modèle une seule fois (appel sans effet s'il est déjà chargé)."""
    global MODELE, PROCESSOR, APPAREIL
    with _VERROU:
        if MODELE is not None:
            return
        chemin = Path(chemin)
        if not (chemin / "config.json").exists():
            raise FileNotFoundError(f"Modèle introuvable dans {chemin.resolve()} "
                                    "(lancez : python telecharger_disclosure.py)")
        APPAREIL = "cuda" if torch.cuda.is_available() else "cpu"
        PROCESSOR = AutoProcessor.from_pretrained(str(chemin), apply_ocr=False)
        MODELE = LayoutLMv3ForTokenClassification.from_pretrained(str(chemin)).to(APPAREIL).eval()
        print(f"Disclosure Reader : modèle chargé depuis {chemin} ({APPAREIL})")


def modele_pret():
    return MODELE is not None


class ErreurAnalyse(ValueError):
    """Erreur à montrer telle quelle à l'utilisateur."""


def _image_base64(image, largeur_max=1100):
    img = image.copy()
    if img.width > largeur_max:
        img = img.resize((largeur_max, round(img.height * largeur_max / img.width)))
    tampon = io.BytesIO()
    img.save(tampon, format="JPEG", quality=82)
    return base64.b64encode(tampon.getvalue()).decode()


def _tableau(df):
    df = formater(df).fillna("") if len(df) else df
    return {"colonnes": [str(c) for c in df.columns], "lignes": df.astype(str).values.tolist() if len(df) else []}


def analyser_pdf(chemin_pdf, num_page=0, avec_llm=True):
    """Lit un PDF d'indicateurs trimestriels et renvoie tout ce qu'il faut pour l'afficher (dict JSON)."""
    if MODELE is None:
        raise RuntimeError("Modèle non chargé : appelez charger_modele() d'abord.")
    try:
        doc = pymupdf.open(chemin_pdf)
    except Exception as exc:
        raise ErreurAnalyse("Ce fichier n'est pas un PDF lisible.") from exc
    n = len(doc)
    if n == 0:
        raise ErreurAnalyse("Ce PDF est vide.")
    num_page = meilleure_page(doc) if not num_page else int(max(1, min(n, num_page)))
    mots, image = lire_page(doc[num_page - 1])
    if len(mots) < 5:
        raise ErreurAnalyse("Cette page ne contient pas de texte lisible (c'est peut-être une image scannée).")

    labels, confs = predire(mots, image)
    df = assembler(mots, labels, confs)
    texte_doc = " ".join(p.get_text() for p in doc)
    periode = detecter_periode(texte_doc)
    unite = R.detecter_unite(" ".join(m["texte"] for m in mots)) or ""
    societe = detecter_societe(texte_doc)
    confiance = round(df["Confiance"].mean()) if "Confiance" in df.columns and df["Confiance"].notna().any() else 0
    fiabilite = "élevée" if confiance >= 90 else "moyenne" if confiance >= 75 else "faible"

    _, principaux, tous = interpreter(df, periode, unite, societe, confiance)
    P = noms_periodes(periode)
    titre_periode = P["trim"].replace("au ", "") if P else "dernier trimestre"

    resume, resume_ia = "", False
    if principaux:
        texte_llm, statut = redaction.rediger(societe, titre_periode, principaux) if avec_llm else ("", "indisponible")
        if statut == "ok":
            resume, resume_ia = texte_llm, True
        else:
            if texte_llm:
                print("Rédaction IA indisponible :", texte_llm)
            resume = phrases_simples(societe, principaux, tous)

    affichage = df.rename(columns=P["colonnes"]) if P and len(df) else df
    affichage = affichage.drop(columns=["Confiance"], errors="ignore")
    df_regles = tableau_regles(mots, periode, num_page)
    if P and len(df_regles):
        df_regles = df_regles.rename(columns=P["colonnes"])

    cartes = []
    for c in principaux[:4]:
        d = redaction.definition(c["libelle"])
        cartes.append({"libelle": c["libelle"], "definition": d[:1].upper() + d[1:] if d else "",
                       "valeur": c["texte_n"], "periode": c["periode"],
                       "valeur_avant": c["texte_n1"], "periode_avant": c["periode1"],
                       "evolution": None if c["evol"] is None else round(c["evol"], 1),
                       "evolution_texte": c["texte_evol"]})
    hausses = sum(1 for c in tous if c["evol"] is not None and c["evol"] > 1)
    baisses = sum(1 for c in tous if c["evol"] is not None and c["evol"] < -1)

    return {
        "societe": societe or "Rapport analysé",
        "periode": periode,
        "titre_periode": titre_periode,
        "page": num_page, "nb_pages": n,
        "unite": unite, "unite_texte": NOMS_UNITES.get(unite, ""),
        "fiabilite": fiabilite, "confiance": confiance,
        "nb_indicateurs": len(tous), "hausses": hausses, "baisses": baisses,
        "cartes": cartes,
        "resume": resume, "resume_ia": resume_ia,
        "tableau": _tableau(affichage),
        "tableau_regles": _tableau(df_regles),
        "csv": affichage.to_csv(index=False, sep=";", decimal=",") if len(affichage) else "",
        "image": _image_base64(dessiner(image, mots, labels)),
        "legende": [{"nom": n_, "couleur": COULEURS[k]} for n_, k in LEGENDE_LABELS],
    }
