"""
Étape 2 — Représentation multimodale des pages.

Pour chaque page de chaque PDF du manifest :
  - image  : PNG de la page (modalité vision)
  - texte  : mots extraits de la couche texte (modalité texte)
  - layout : bounding box de chaque mot, normalisée 0-1000 (modalité layout)
  - tables : tableaux détectés par PyMuPDF (baseline heuristique, utile pour pré-annoter)

Les pages sans couche texte, et toutes les pages des PDF signalés comme suspects
par qualite_texte.py (texte mal encodé), sont marquées "a_ocr" : on ne garde que
leur image, le texte sera obtenu par OCR plus tard.

Usage :
    python src/representer.py                # tout le manifest
    python src/representer.py --limite 20    # test rapide sur 20 PDF
"""
import argparse
import json
from pathlib import Path

import pymupdf as fitz
import pandas as pd
from tqdm import tqdm

fitz.TOOLS.mupdf_display_errors(False)

MANIFEST = Path("data/manifest.csv")
QUALITE = Path("data/qualite_texte.csv")
DOSSIER_PAGES = Path("data/pages")
INDEX = Path("data/pages_index.csv")
DPI = 200
SEUIL_CHARS_PAGE = 50


def bbox_normalisee(x0, y0, x1, y1, largeur, hauteur):
    def borne(v):
        return max(0, min(1000, int(round(v))))
    return [
        borne(1000 * x0 / largeur),
        borne(1000 * y0 / hauteur),
        borne(1000 * x1 / largeur),
        borne(1000 * y1 / hauteur),
    ]


def extraire_tables(page):
    try:
        tables = page.find_tables()
    except Exception:
        return []
    resultat = []
    for t in tables.tables:
        try:
            lignes = t.extract()
        except Exception:
            continue
        resultat.append({
            "bbox": [round(v, 1) for v in t.bbox],
            "nb_lignes": len(lignes),
            "nb_colonnes": max((len(l) for l in lignes), default=0),
            "cellules": lignes,
        })
    return resultat


def traiter_pdf(row, texte_fiable=True):
    doc_id = row["sha256"][:12]
    dossier = DOSSIER_PAGES / doc_id
    dossier.mkdir(parents=True, exist_ok=True)
    lignes_index = []

    doc = fitz.open(row["fichier"])
    for num, page in enumerate(doc, start=1):
        largeur, hauteur = page.rect.width, page.rect.height
        chemin_png = dossier / f"p{num:03d}.png"
        chemin_json = dossier / f"p{num:03d}.json"

        if not chemin_png.exists():
            page.get_pixmap(dpi=DPI).save(chemin_png)

        texte_brut = page.get_text("text").strip()
        a_texte = texte_fiable and len(texte_brut) >= SEUIL_CHARS_PAGE

        mots = []
        tables = []
        if a_texte:
            for x0, y0, x1, y1, mot, bloc, ligne, rang in page.get_text("words"):
                mots.append({
                    "texte": mot,
                    "bbox": bbox_normalisee(x0, y0, x1, y1, largeur, hauteur),
                    "bloc": bloc,
                    "ligne": ligne,
                })
            tables = extraire_tables(page)

        contenu = {
            "doc_id": doc_id,
            "fichier_pdf": row["fichier"],
            "emetteur": row.get("emetteur", ""),
            "periode": row.get("periode", ""),
            "page": num,
            "largeur_pt": largeur,
            "hauteur_pt": hauteur,
            "image": str(chemin_png),
            "source_texte": "natif" if a_texte else "a_ocr",
            "mots": mots,
            "tables": tables,
        }
        chemin_json.write_text(json.dumps(contenu, ensure_ascii=False), encoding="utf-8")

        lignes_index.append({
            "doc_id": doc_id,
            "emetteur": row.get("emetteur", ""),
            "periode": row.get("periode", ""),
            "page": num,
            "source_texte": contenu["source_texte"],
            "nb_mots": len(mots),
            "nb_tables": len(tables),
            "image": str(chemin_png),
            "json": str(chemin_json),
        })
    doc.close()
    return lignes_index


def main(limite):
    manifest = pd.read_csv(MANIFEST, dtype=str).fillna("")

    suspects = set()
    if QUALITE.exists():
        qualite = pd.read_csv(QUALITE, dtype=str).fillna("")
        suspects = set(qualite.loc[qualite["suspect"] == "True", "fichier"])
    print(f"PDF au texte suspect (traités comme a_ocr) : {len(suspects)}")
    if limite:
        manifest = manifest.sample(n=min(limite, len(manifest)), random_state=42)

    index, erreurs = [], []
    for row in tqdm(manifest.to_dict("records")):
        try:
            index.extend(traiter_pdf(row, texte_fiable=row["fichier"] not in suspects))
        except Exception as e:
            erreurs.append({"fichier": row["fichier"], "erreur": str(e)})

    df = pd.DataFrame(index)
    df.to_csv(INDEX, index=False)
    if erreurs:
        pd.DataFrame(erreurs).to_csv("data/representer_erreurs.csv", index=False)

    print(f"PDF traités        : {len(manifest) - len(erreurs)} / {len(manifest)}")
    print(f"Pages              : {len(df)}")
    if len(df):
        print(f"Pages natives      : {(df['source_texte'] == 'natif').mean():.1%}")
        print(f"Pages à OCRiser    : {(df['source_texte'] == 'a_ocr').sum()}")
        natives = df[df["source_texte"] == "natif"]
        print(f"Mots / page native : {natives['nb_mots'].mean():.0f}")
        print(f"Pages avec tableau détecté : {(natives['nb_tables'] > 0).mean():.1%} des pages natives")
    print(f"Erreurs            : {len(erreurs)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limite", type=int, default=0)
    main(parser.parse_args().limite)