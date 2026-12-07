import re

import fitz
import pandas as pd
from tqdm import tqdm

ARABE = re.compile(r"[\u0600-\u06FF]")
SEUIL_CHARS_PAGE = 50

manifest = pd.read_csv("data/manifest.csv")
resultats = []

for row in tqdm(manifest.to_dict("records")):
    try:
        doc = fitz.open(row["fichier"])
    except Exception as e:
        resultats.append({**row, "erreur": str(e)})
        continue

    textes = [page.get_text("text") for page in doc]
    nb_pages = len(textes)
    chars = [len(t.strip()) for t in textes]
    pages_sans_texte = sum(c < SEUIL_CHARS_PAGE for c in chars)
    ratio_scanne = pages_sans_texte / max(nb_pages, 1)
    nb_images = sum(len(page.get_images()) for page in doc)
    doc.close()

    resultats.append({
        **row,
        "nb_pages": nb_pages,
        "chars_moy_par_page": round(sum(chars) / max(nb_pages, 1)),
        "ratio_pages_sans_texte": round(ratio_scanne, 2),
        "scanne": ratio_scanne > 0.5,
        "nb_images": nb_images,
        "contient_arabe": bool(ARABE.search("".join(textes))),
        "erreur": "",
    })

audit = pd.DataFrame(resultats)
audit.to_csv("data/audit.csv", index=False)

ok = audit[audit["erreur"] == ""]
print(f"PDF analysés : {len(ok)} / {len(audit)} (erreurs : {len(audit) - len(ok)})")
print(f"Scannés      : {ok['scanne'].mean():.1%}")
print(f"Avec arabe   : {ok['contient_arabe'].mean():.1%}")
print(f"Pages        : moyenne {ok['nb_pages'].mean():.1f}, max {ok['nb_pages'].max()}")
print("\nPar typ e de document :")
print(ok.groupby("type_doc")[["nb_pages", "scanne", "contient_arabe"]].mean().round(2))
print("\nSociétés couvertes :", ok["emetteur"].nunique())