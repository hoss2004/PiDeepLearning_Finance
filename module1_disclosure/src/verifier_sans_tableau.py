"""
Pour les documents où reconstruire.py n'a trouvé aucun tableau : le tableau est-il une image
(capture Excel collée dans le PDF) ? Si oui, il faudra l'OCR + la vision pour le lire.

Usage :
    python src/verifier_sans_tableau.py
"""
import pandas as pd
import pymupdf
from tqdm import tqdm

pymupdf.TOOLS.mupdf_display_errors(False)

stats = pd.read_csv("data/reconstruction_stats.csv", dtype=str).fillna("")
stats["nb_lignes_valeurs"] = stats["nb_lignes_valeurs"].astype(int)
par_doc = stats.groupby("doc_id")["nb_lignes_valeurs"].sum()
docs_sans = set(par_doc[par_doc == 0].index)

manifest = pd.read_csv("data/manifest.csv", dtype=str).fillna("")
manifest["doc_id"] = manifest["sha256"].str[:12]
manifest = manifest[manifest["doc_id"].isin(docs_sans)]

resultats = []
for row in tqdm(manifest.to_dict("records")):
    doc = pymupdf.open(row["fichier"])
    surface_images, nb_mots = 0.0, 0
    for page in doc:
        aire_page = page.rect.width * page.rect.height
        for info in page.get_image_info():
            x0, y0, x1, y1 = info["bbox"]
            surface_images = max(surface_images, (x1 - x0) * (y1 - y0) / aire_page)
        nb_mots += len(page.get_text("words"))
    doc.close()
    resultats.append({
        "doc_id": row["doc_id"], "emetteur": row["emetteur"], "periode": row["periode"],
        "fichier": row["fichier"], "plus_grande_image_pct_page": round(100 * surface_images, 1),
        "nb_mots": nb_mots,
    })

df = pd.DataFrame(resultats)
df["tableau_en_image"] = df["plus_grande_image_pct_page"] >= 15
df.to_csv("data/documents_sans_tableau.csv", index=False)

print(f"Documents sans tableau détecté : {len(df)}")
print(f"  dont tableau probablement en image (image >= 15 % de la page) : {df['tableau_en_image'].sum()}")
print(f"  dont sans grande image (autre cause, à examiner)              : {(~df['tableau_en_image']).sum()}")
print("\nÉmetteurs concernés :")
print(df.groupby(["emetteur", "tableau_en_image"]).size().unstack(fill_value=0).to_string())