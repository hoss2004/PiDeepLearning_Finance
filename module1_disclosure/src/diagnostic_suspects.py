import collections
import re

import pandas as pd
import pymupdf

pymupdf.TOOLS.mupdf_display_errors(False)
ATTENDUS = re.compile(r"[0-9A-Za-zÀ-ÿ\u0600-\u06FF\s.,;:!?%()\-/'’\"«»&+*=€$°]")

qualite = pd.read_csv("data/qualite_texte.csv")
suspects = qualite[qualite["suspect"]].sort_values("ratio_caracteres_valides")

for row in suspects.head(5).to_dict("records"):
    doc = pymupdf.open(row["fichier"])
    texte = doc[0].get_text("text")
    polices = sorted({f[3] for f in doc[0].get_fonts()})
    doc.close()

    inattendus = collections.Counter(c for c in texte if not ATTENDUS.match(c))
    print("=" * 80)
    print(row["emetteur"], row["periode"], "->", row["fichier"])
    print("Polices :", polices)
    print("Extrait :", repr(texte[:200]))
    print("Caractères inattendus :", [(c, hex(ord(c)), n) for c, n in inattendus.most_common(8)])