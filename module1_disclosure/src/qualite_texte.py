import re

import pandas as pd
import pymupdf
from tqdm import tqdm

pymupdf.TOOLS.mupdf_display_errors(False)

CARACTERES_ATTENDUS = re.compile(
    r"[0-9A-Za-zÀ-ÿ\u0600-\u06FF\s.,;:!?%()\-/'’\"«»&+*=€$°]"
)
NOMBRE = re.compile(r"\d[\d\s.,]{2,}")

audit = pd.read_csv("data/audit.csv", dtype=str).fillna("")
resultats = []

for row in tqdm(audit.to_dict("records")):
    doc = pymupdf.open(row["fichier"])
    texte = "".join(page.get_text("text") for page in doc)
    doc.close()

    nb_chars = len(texte)
    resultats.append({
        "fichier": row["fichier"],
        "emetteur": row["emetteur"],
        "periode": row["periode"],
        "nb_chars": nb_chars,
        "ratio_caracteres_valides": round(len(CARACTERES_ATTENDUS.findall(texte)) / max(nb_chars, 1), 3),
        "nb_caracteres_remplacement": texte.count("\ufffd"),
        "nb_nombres": len(NOMBRE.findall(texte)),
    })

df = pd.DataFrame(resultats)
df["suspect"] = (
    (df["ratio_caracteres_valides"] < 0.9)
    | (df["nb_caracteres_remplacement"] > 0)
    | (df["nb_nombres"] < 5)
)
df.to_csv("data/qualite_texte.csv", index=False)

print(f"PDF analysés : {len(df)}")
print(f"PDF suspects : {df['suspect'].sum()} ({df['suspect'].mean():.1%})")
print(f"  - texte mal encodé (ratio < 0.9)     : {(df['ratio_caracteres_valides'] < 0.9).sum()}")
print(f"  - caractères de remplacement         : {(df['nb_caracteres_remplacement'] > 0).sum()}")
print(f"  - moins de 5 nombres (chiffres en image ?) : {(df['nb_nombres'] < 5).sum()}")
print("\nLes 15 plus suspects :")
colonnes = ["emetteur", "periode", "ratio_caracteres_valides", "nb_caracteres_remplacement", "nb_nombres"]
print(df[df["suspect"]].sort_values("ratio_caracteres_valides")[colonnes].head(15).to_string(index=False))