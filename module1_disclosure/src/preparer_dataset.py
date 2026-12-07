"""
Étape 5a — Construire le jeu de données d'entraînement pour LayoutLMv3.

Sources :
  - silver : pages fiables des émetteurs train/val (étiquettes automatiques + masque)
  - gold   : pages corrigées dans Label Studio (data/label_studio/export.json), si présent
  - test_auto : pages des émetteurs de TEST, en ne gardant que les lignes vérifiées par les additions
                (évaluation automatique provisoire, en attendant plus de pages gold)

Sortie : data/dataset/ (compact, à zipper pour Colab si besoin)
    train.jsonl, val.jsonl, test_gold.jsonl, test_auto.jsonl, labels.json, images/*.png

Chaque ligne : {"id", "image", "words", "bboxes", "labels", "source"}
labels = indice de classe, ou -100 pour un mot ignoré (étiquette non fiable)

Usage :
    python src/preparer_dataset.py
"""
import json
import shutil
from pathlib import Path

import pandas as pd

LABELS = ["AUTRE", "ENTETE_COLONNE", "SECTION", "LIBELLE", "LIBELLE_ENFANT", "UNITE",
          "VAL_TRIM_N", "VAL_TRIM_N1", "VAL_CUMUL_N", "VAL_CUMUL_N1", "VAL_EXERCICE_N1",
          "VAL_VARIATION", "VAL_AUTRE"]
ID = {l: i for i, l in enumerate(LABELS)}
IGNORE = -100
SORTIE = Path("data/dataset")


def etiquette_valeur(etiquette_mot):
    nom = "VAL_" + etiquette_mot.removeprefix("VALEUR_")
    return nom if nom in ID else "VAL_AUTRE"


def charger_page(chemin_json):
    return json.loads(Path(chemin_json).read_text(encoding="utf-8"))


def mots_valides(page):
    """Indices des mots non vides (les mots vides n'apportent rien et gênent le découpage en sous-mots)."""
    return [k for k, m in enumerate(page["mots"]) if m["texte"].strip()]


def copier_image(page, doc_id, num_page):
    nom = f"{doc_id}_p{int(num_page):03d}.png"
    cible = SORTIE / "images" / nom
    if not cible.exists():
        shutil.copy(page["image"], cible)
    return f"images/{nom}"


def classes_regles(doc_id, num_page, nb_mots):
    """Étiquette proposée par les règles pour chaque mot (None si pas de pré-annotation)."""
    pre_path = Path("data/preannotations") / doc_id / f"p{int(num_page):03d}.json"
    if not pre_path.exists():
        return None, None
    pre = json.loads(pre_path.read_text(encoding="utf-8"))
    etiquettes = pre["etiquettes"]
    niveau_de_mot = {}
    for ligne in pre.get("lignes", []):
        for k in ligne.get("ids", []):
            niveau_de_mot[k] = ligne["niveau"]

    def classe(k):
        e = etiquettes[k]
        if e.startswith("VALEUR_"):
            return etiquette_valeur(e)
        if e == "LIBELLE":
            return "LIBELLE_ENFANT" if niveau_de_mot.get(k) == 1 else "LIBELLE"
        return {"ENTETE": "ENTETE_COLONNE", "SECTION": "SECTION"}.get(e, "AUTRE")

    return [classe(k) for k in range(nb_mots)], pre.get("masque_silver", [False] * nb_mots)


def exemple_silver(row, source):
    page = charger_page(row["json"])
    classes, masque = classes_regles(row["doc_id"], row["page"], len(page["mots"]))
    if classes is None:
        return None
    ids = mots_valides(page)
    labels = [ID[classes[k]] if masque[k] else IGNORE for k in ids]
    if sum(l != IGNORE for l in labels) < 20:
        return None
    return {
        "id": f"{row['doc_id']}_p{int(row['page']):03d}",
        "image": copier_image(page, row["doc_id"], row["page"]),
        "words": [page["mots"][k]["texte"] for k in ids],
        "bboxes": [page["mots"][k]["bbox"] for k in ids],
        "labels": labels,
        "labels_regles": [ID[classes[k]] for k in ids],
        "source": source,
    }


def exemples_gold(chemin_export):
    """Convertit les rectangles Label Studio en une étiquette par mot (le centre du mot doit être dans le cadre)."""
    taches = json.loads(Path(chemin_export).read_text(encoding="utf-8"))
    exemples = []
    for t in taches:
        annotations = [a for a in t.get("annotations", []) if not a.get("was_cancelled")]
        if not annotations:
            continue
        resultat = annotations[-1]["result"]
        statut = next((r["value"]["choices"][0] for r in resultat if r.get("type") == "choices"), "")
        if statut == "Page à exclure":
            continue
        rects = []
        for r in resultat:
            if r.get("type") != "rectanglelabels":
                continue
            v = r["value"]
            x0, y0 = v["x"] * 10, v["y"] * 10
            rects.append((x0, y0, x0 + v["width"] * 10, y0 + v["height"] * 10, v["rectanglelabels"][0]))
        d = t["data"]
        page = charger_page(d["json"])
        ids = mots_valides(page)
        labels = []
        for k in ids:
            b = page["mots"][k]["bbox"]
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            dedans = [r for r in rects if r[0] <= cx <= r[2] and r[1] <= cy <= r[3]]
            if dedans:
                plus_petit = min(dedans, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
                labels.append(ID.get(plus_petit[4], ID["AUTRE"]))
            else:
                labels.append(ID["AUTRE"])
        classes, _ = classes_regles(d["doc_id"], d["page"], len(page["mots"]))
        exemples.append({
            "labels_regles": [ID[classes[k]] for k in ids] if classes else [ID["AUTRE"]] * len(ids),
            "id": f"{d['doc_id']}_p{int(d['page']):03d}",
            "image": copier_image(page, d["doc_id"], d["page"]),
            "words": [page["mots"][k]["texte"] for k in ids],
            "bboxes": [page["mots"][k]["bbox"] for k in ids],
            "labels": labels,
            "source": "gold",
            "split": d["split"],
        })
    return exemples


def ecrire(nom, exemples):
    with open(SORTIE / f"{nom}.jsonl", "w", encoding="utf-8") as f:
        for e in exemples:
            f.write(json.dumps({k: v for k, v in e.items() if k != "split"}, ensure_ascii=False) + "\n")


def main():
    (SORTIE / "images").mkdir(parents=True, exist_ok=True)
    stats = pd.read_csv("data/reconstruction_stats.csv", dtype={"page": str, "doc_id": str}).fillna("")
    splits = pd.read_csv("data/splits.csv")
    stats = stats.merge(splits[["emetteur", "split"]], on="emetteur")
    silver = pd.read_csv("data/silver.csv", dtype={"page": str, "doc_id": str}).fillna("")

    gold = []
    export = Path("data/label_studio/export.json")
    if export.exists():
        gold = exemples_gold(export)
    ids_gold = {g["id"] for g in gold}

    jeux = {"train": [], "val": [], "test_gold": [], "test_auto": []}
    for row in silver.to_dict("records"):
        e = exemple_silver(row, "silver")
        if e and e["id"] not in ids_gold:
            jeux["train" if row["split"] == "train" else "val"].append(e)
    for g in gold:
        jeux["test_gold" if g["split"] == "test" else g["split"]].append(g)

    test_auto = stats[(stats["split"] == "test") & (stats["colonnes_incompletes"] == 0)
                      & (stats["nb_lignes_verifiees"] >= 3)]
    for row in test_auto.to_dict("records"):
        e = exemple_silver(row, "test_auto")
        if e and e["id"] not in ids_gold:
            jeux["test_auto"].append(e)

    for nom, exemples in jeux.items():
        ecrire(nom, exemples)
    (SORTIE / "labels.json").write_text(json.dumps(LABELS, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"{'jeu':<10} {'pages':>6} {'mots étiquetés':>15}")
    for nom, exemples in jeux.items():
        n_mots = sum(sum(l != IGNORE for l in e["labels"]) for e in exemples)
        print(f"{nom:<10} {len(exemples):>6} {n_mots:>15}")
    print(f"\nDossier prêt : {SORTIE}  (images incluses)")


if __name__ == "__main__":
    main()