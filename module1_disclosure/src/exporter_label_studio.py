"""
Étape 4b — Export des pages à annoter vers Label Studio, avec pré-annotations.

Chaque page devient une tâche : l'image PNG + des rectangles pré-remplis par reconstruire.py
(un rectangle par libellé de ligne, par cellule de valeur, par groupe d'en-tête).
L'annotateur ne fait que corriger : changer une étiquette, supprimer, ajouter, ajuster.

Usage :
    python src/exporter_label_studio.py
    -> data/label_studio/taches.json         (à importer dans le projet)
    -> data/label_studio/config.xml          (configuration d'étiquetage à coller dans le projet)
"""
import json
from pathlib import Path

import pandas as pd

DPI = 200
SORTIE = Path("data/label_studio")
GAP_CELLULE = 15  # écart horizontal (0-1000) qui sépare deux cellules d'une même ligne

ETIQUETTES_VALEUR = ["VAL_TRIM_N", "VAL_TRIM_N1", "VAL_CUMUL_N", "VAL_CUMUL_N1",
                     "VAL_EXERCICE_N1", "VAL_VARIATION", "VAL_AUTRE"]
COULEURS = {
    "ENTETE_COLONNE": "#757575", "SECTION": "#6d4c41", "LIBELLE": "#1565c0", "LIBELLE_ENFANT": "#64b5f6",
    "UNITE": "#8e24aa", "VAL_TRIM_N": "#2e7d32", "VAL_TRIM_N1": "#81c784", "VAL_CUMUL_N": "#ef6c00",
    "VAL_CUMUL_N1": "#ffb74d", "VAL_EXERCICE_N1": "#c62828", "VAL_VARIATION": "#00838f", "VAL_AUTRE": "#f9a825",
}

CONFIG = """<View>
  <Header value="$info"/>
  <Image name="image" value="$image" zoom="true" zoomControl="true" rotateControl="false"/>
  <RectangleLabels name="label" toName="image" strokeWidth="1" opacity="0.2">
{labels}
  </RectangleLabels>
  <Choices name="statut_page" toName="image" choice="single" showInline="true" required="true">
    <Choice value="Tableau corrigé"/>
    <Choice value="Pas de tableau sur cette page"/>
    <Choice value="Page à exclure"/>
  </Choices>
</View>
"""


def etiquette_valeur(etiquette_mot):
    nom = "VAL_" + etiquette_mot.removeprefix("VALEUR_")
    return nom if nom in ETIQUETTES_VALEUR else "VAL_AUTRE"


def union(bboxes):
    return [min(b[0] for b in bboxes), min(b[1] for b in bboxes),
            max(b[2] for b in bboxes), max(b[3] for b in bboxes)]


def rectangle(rid, bbox, etiquette, largeur_px, hauteur_px):
    marge = 2  # un peu d'air autour des mots (unités 0-1000)
    x0, y0 = max(0, bbox[0] - marge), max(0, bbox[1] - marge)
    x1, y1 = min(1000, bbox[2] + marge), min(1000, bbox[3] + marge)
    return {
        "id": rid, "from_name": "label", "to_name": "image", "type": "rectanglelabels",
        "original_width": largeur_px, "original_height": hauteur_px, "image_rotation": 0,
        "value": {"x": x0 / 10, "y": y0 / 10, "width": (x1 - x0) / 10, "height": (y1 - y0) / 10,
                  "rotation": 0, "rectanglelabels": [etiquette]},
    }


def decouper_en_groupes(ids, mots, gap):
    """Sépare une liste de mots en groupes horizontaux contigus."""
    ids = sorted(ids, key=lambda k: mots[k]["bbox"][0])
    groupes = []
    for k in ids:
        if groupes and mots[k]["bbox"][0] - mots[groupes[-1][-1]]["bbox"][2] <= gap:
            groupes[-1].append(k)
        else:
            groupes.append([k])
    return groupes


def pre_annotations(page, pre):
    mots = page["mots"]
    etiquettes = pre.get("etiquettes", [])
    largeur_px = round(page["largeur_pt"] * DPI / 72)
    hauteur_px = round(page["hauteur_pt"] * DPI / 72)
    resultats = []

    def ajouter(ids, etiquette):
        if ids:
            resultats.append(rectangle(f"r{len(resultats)}", union([mots[k]["bbox"] for k in ids]),
                                       etiquette, largeur_px, hauteur_px))

    for ligne in pre.get("lignes", []):
        ids = ligne.get("ids", [])
        libelle = [k for k in ids if etiquettes[k] in ("LIBELLE", "SECTION")]
        if ligne["genre"] == "SECTION":
            ajouter(libelle, "SECTION")
        else:
            ajouter(libelle, "LIBELLE_ENFANT" if ligne["niveau"] == 1 else "LIBELLE")
        par_colonne = {}
        for k in ids:
            if etiquettes[k].startswith("VALEUR_"):
                par_colonne.setdefault(etiquettes[k], []).append(k)
        for etiquette_mot, valeurs in par_colonne.items():
            for groupe in decouper_en_groupes(valeurs, mots, GAP_CELLULE):
                ajouter(groupe, etiquette_valeur(etiquette_mot))

    entetes = [k for k, e in enumerate(etiquettes) if e == "ENTETE"]
    par_ligne = {}
    for k in entetes:
        par_ligne.setdefault(round((mots[k]["bbox"][1] + mots[k]["bbox"][3]) / 8), []).append(k)
    for ids in par_ligne.values():
        for groupe in decouper_en_groupes(ids, mots, 10):
            ajouter(groupe, "ENTETE_COLONNE")
    return resultats


def main():
    SORTIE.mkdir(parents=True, exist_ok=True)
    a_annoter = pd.read_csv("data/a_annoter.csv", dtype=str).fillna("")
    taches = []
    for r in a_annoter.to_dict("records"):
        chemin_json = Path(r["json"])
        page = json.loads(chemin_json.read_text(encoding="utf-8"))
        chemin_pre = Path("data/preannotations") / r["doc_id"] / f"p{int(r['page']):03d}.json"
        pre = json.loads(chemin_pre.read_text(encoding="utf-8")) if chemin_pre.exists() else {}
        image = Path(r["image"]).as_posix()
        taches.append({
            "data": {
                "image": f"/data/local-files/?d={image}",
                "info": f"{r['emetteur']} — {r['periode']} — page {r['page']} — {r['split']} ({r['raison']})",
                "doc_id": r["doc_id"], "page": r["page"], "emetteur": r["emetteur"],
                "periode": r["periode"], "split": r["split"], "json": chemin_json.as_posix(),
            },
            "predictions": [{"model_version": "regles_v4", "result": pre_annotations(page, pre)}],
        })

    # Les pages de test d'abord : ce sont les plus importantes à annoter avec soin
    ordre = {"test": 0, "val": 1, "train": 2}
    taches.sort(key=lambda t: (ordre.get(t["data"]["split"], 3), t["data"]["emetteur"]))
    (SORTIE / "taches.json").write_text(json.dumps(taches, ensure_ascii=False), encoding="utf-8")

    labels = "\n".join(f'    <Label value="{nom}" background="{c}"/>' for nom, c in COULEURS.items())
    (SORTIE / "config.xml").write_text(CONFIG.format(labels=labels), encoding="utf-8")

    nb_rect = sum(len(t["predictions"][0]["result"]) for t in taches)
    print(f"Tâches exportées : {len(taches)}  ({nb_rect} rectangles pré-remplis, "
          f"{nb_rect / max(len(taches), 1):.0f} par page en moyenne)")
    print(f"Fichiers : {SORTIE / 'taches.json'} et {SORTIE / 'config.xml'}")


if __name__ == "__main__":
    main()
