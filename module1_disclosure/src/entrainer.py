"""
Interface de démonstration du Disclosure Reader.

On dépose un PDF d'indicateurs trimestriels -> le modèle lit la page et affiche :
  1. la page avec des cadres colorés (ce que le modèle a reconnu)
  2. le tableau extrait, propre et chiffré, téléchargeable en CSV
  3. le tableau obtenu par les règles, pour comparer

Usage (depuis le dossier du projet) :
    python src/app.py --modele modele_disclosure_reader
puis ouvrir l'adresse affichée (http://127.0.0.1:7860)
"""
import argparse
import re
import sys
import tempfile
from pathlib import Path

import gradio as gr
import pandas as pd
import pymupdf
import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, LayoutLMv3ForTokenClassification

sys.path.insert(0, str(Path(__file__).parent))
import reconstruire as R  # noqa: E402

pymupdf.TOOLS.mupdf_display_errors(False)

DPI = 150
MOTS_PAR_MORCEAU = 150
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
    id2label = MODELE.config.id2label
    labels, confiances = ["AUTRE"] * len(mots), [0.0] * len(mots)
    for debut in range(0, len(mots), MOTS_PAR_MORCEAU):
        fin = min(debut + MOTS_PAR_MORCEAU, len(mots))
        enc = PROCESSOR(image, [m["texte"] for m in mots[debut:fin]], boxes=[m["bbox"] for m in mots[debut:fin]],
                        truncation=True, max_length=512, return_tensors="pt")
        ids_mots = enc.word_ids(batch_index=0)
        probas = MODELE(**{k: v.to(APPAREIL) for k, v in enc.items()}).logits[0].softmax(-1).cpu()
        vus = set()
        for pos, w in enumerate(ids_mots):
            if w is not None and w not in vus:
                vus.add(w)
                c, i = probas[pos].max(-1)
                labels[debut + w] = id2label[int(i)]
                confiances[debut + w] = float(c)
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


def analyser(fichier, num_page):
    if fichier is None:
        raise gr.Error("Dépose d'abord un fichier PDF.")
    doc = pymupdf.open(fichier)
    n = len(doc)
    num_page = int(max(1, min(n, num_page or 1)))
    page = doc[num_page - 1]
    mots, image = lire_page(page)
    if len(mots) < 5:
        raise gr.Error("Cette page ne contient pas de texte lisible (c'est peut-être une image scannée).")

    labels, confs = predire(mots, image)
    df = assembler(mots, labels, confs)
    texte_page = " ".join(m["texte"] for m in mots)
    periode = detecter_periode(" ".join(p.get_text() for p in doc))
    unite = R.detecter_unite(texte_page) or "non détectée"
    df_regles = tableau_regles(mots, periode, num_page)

    nb_valeurs = sum(1 for l in labels if l.startswith("VAL_"))
    infos = (f"**Page {num_page} / {n}** · Période détectée : **{periode or 'non détectée'}** · "
             f"Unité : **{NOMS_UNITES.get(unite, unite)}** · "
             f"{len(df)} lignes extraites, {nb_valeurs} mots reconnus comme chiffres")
    csv = Path(tempfile.gettempdir()) / f"extraction_{Path(fichier).stem}_p{num_page}.csv"
    df.to_csv(csv, index=False, sep=";", decimal=",", encoding="utf-8-sig")
    return infos, dessiner(image, mots, labels), formater(df), formater(df_regles), str(csv)


LEGENDE = " ".join(
    f"<span style='display:inline-block;margin:2px 6px;padding:1px 6px;border:2px solid {c};border-radius:4px'>{n}</span>"
    for n, c in [("Libellé", COULEURS["LIBELLE"]), ("Détail", COULEURS["LIBELLE_ENFANT"]), ("Section", COULEURS["SECTION"]),
                 ("En-tête", COULEURS["ENTETE_COLONNE"]), ("Trimestre N", COULEURS["VAL_TRIM_N"]),
                 ("Trimestre N-1", COULEURS["VAL_TRIM_N1"]), ("Cumul N", COULEURS["VAL_CUMUL_N"]),
                 ("Cumul N-1", COULEURS["VAL_CUMUL_N1"]), ("Exercice N-1", COULEURS["VAL_EXERCICE_N1"]),
                 ("Variation", COULEURS["VAL_VARIATION"]), ("Autre", COULEURS["VAL_AUTRE"])])


def construire_interface():
    with gr.Blocks(title="Disclosure Reader") as demo:
        gr.Markdown("# Disclosure Reader\nDépose un PDF d'indicateurs trimestriels publié par une société cotée : "
                    "le modèle repère les lignes, les colonnes et les chiffres, et reconstruit le tableau.")
        with gr.Row():
            fichier = gr.File(label="Rapport PDF", file_types=[".pdf"], type="filepath")
            with gr.Column():
                num_page = gr.Number(label="Page", value=1, precision=0, minimum=1)
                bouton = gr.Button("Analyser", variant="primary")
        infos = gr.Markdown()
        with gr.Tabs():
            with gr.Tab("Tableau extrait par le modèle"):
                table = gr.Dataframe(wrap=True)
                csv = gr.File(label="Télécharger le tableau (CSV, s'ouvre dans Excel)")
            with gr.Tab("Ce que le modèle a vu"):
                gr.HTML(LEGENDE)
                image = gr.Image(label="Page annotée par le modèle", type="pil")
            with gr.Tab("Comparaison : règles"):
                gr.Markdown("Le même tableau lu par les règles fixes (la méthode de départ), pour comparer.")
                table_regles = gr.Dataframe(wrap=True)
        bouton.click(analyser, [fichier, num_page], [infos, image, table, table_regles, csv])
    return demo


def main():
    global MODELE, PROCESSOR, APPAREIL
    parser = argparse.ArgumentParser()
    parser.add_argument("--modele", default="modele_disclosure_reader")
    parser.add_argument("--partager", action="store_true", help="crée un lien public temporaire")
    args = parser.parse_args()
    APPAREIL = "cuda" if torch.cuda.is_available() else "cpu"
    PROCESSOR = AutoProcessor.from_pretrained(args.modele, apply_ocr=False)
    MODELE = LayoutLMv3ForTokenClassification.from_pretrained(args.modele).to(APPAREIL).eval()
    print(f"Modèle chargé depuis {args.modele} ({APPAREIL})")
    construire_interface().launch(inbrowser=True, share=args.partager)


if __name__ == "__main__":
    main()
