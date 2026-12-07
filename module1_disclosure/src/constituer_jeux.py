"""
Étape 4a — Constitution des jeux de données.

1. Découpage par ÉMETTEUR (et non par page) en train / val / test :
   un même émetteur garde la même mise en page d'un trimestre à l'autre ;
   si ses pages étaient à la fois en train et en test, le score serait gonflé.
2. Jeu "silver" : pages dont toutes les colonnes sont identifiées et qui ont au moins 3 lignes
   vérifiées par un contrôle comptable. Seuls les mots fiables (masque_silver) comptent dans la loss :
   en-têtes, lignes vérifiées, texte hors tableau. Le reste est ignoré à l'entraînement.
3. File d'annotation "gold" : pages à corriger à la main dans Label Studio.
   - val et test : échantillon varié (ce sont les juges du modèle, donc 100 % humain)
   - train : priorité aux pages où les règles échouent (c'est là que le modèle doit apprendre)

Usage :
    python src/constituer_jeux.py
"""
import numpy as np
import pandas as pd

GRAINE = 42
PART_TEST, PART_VAL = 0.15, 0.15
PAGES_GOLD_PAR_EMETTEUR = {"test": 3, "val": 3}
PAGES_GOLD_TRAIN = 170
MAX_PAR_EMETTEUR_TRAIN = 4

SECTEURS = {
    "banque": ["amen_bank", "atb", "attijari_bank", "banque_de_tunisie", "bh_bank", "biat", "bna",
               "bte", "stb", "ubci", "uib", "wifak_bank"],
    "leasing": ["atl", "attijari_leasing", "best_lease", "bh_leasing", "cil", "hannibal_lease", "tlf"],
    "assurance": ["ami_assurances", "assurances_mag", "assurances_mag_vie", "astree", "bh_assurance",
                  "bna_assurances", "star", "tunis_re"],
    "investissement": ["placements_de_tunisie_sicaf", "spdit_sicaf", "tuninvest_sicar", "tunisie_valeurs"],
}
SECTEUR_DE = {e: s for s, liste in SECTEURS.items() for e in liste}
EXCLUS_V1 = {"sits", "sotumag"}  # documents en arabe : extension ultérieure

rng = np.random.default_rng(GRAINE)

stats = pd.read_csv("data/reconstruction_stats.csv", dtype={"page": str, "doc_id": str}).fillna("")
stats = stats[~stats["emetteur"].isin(EXCLUS_V1) & (stats["emetteur"].str.strip() != "")]
stats["secteur"] = stats["emetteur"].map(SECTEUR_DE).fillna("industrie_commerce")
stats["a_tableau"] = stats["nb_lignes_valeurs"] > 0

# Documents où les règles n'ont trouvé aucun tableau : on garde leur page 1 comme candidate à l'annotation,
# sauf si le tableau est une image (il faudra d'abord l'OCR : traité plus tard)
docs_sans = set(stats.groupby("doc_id")["nb_lignes_valeurs"].sum().loc[lambda s: s == 0].index)
docs_image = set()
try:
    sans = pd.read_csv("data/documents_sans_tableau.csv", dtype=str)
    docs_image = set(sans.loc[sans["tableau_en_image"] == "True", "doc_id"])
except FileNotFoundError:
    pass
stats["sans_tableau_detecte"] = stats["doc_id"].isin(docs_sans - docs_image) & (stats["page"] == "1")
stats["candidate"] = stats["a_tableau"] | stats["sans_tableau_detecte"]
stats["fiable"] = (
    stats["a_tableau"]
    & (stats["colonnes_incompletes"] == 0)
    & (stats["nb_controles"] > 0)
    & (stats["nb_controles_ok"] == stats["nb_controles"])
)

# 1. Découpage par émetteur, stratifié par secteur
splits = []
for secteur, groupe in stats.groupby("secteur"):
    emetteurs = sorted(groupe["emetteur"].unique())
    rng.shuffle(emetteurs)
    n = len(emetteurs)
    n_test = max(1, round(n * PART_TEST))
    n_val = max(1, round(n * PART_VAL)) if n >= 3 else 0
    for i, e in enumerate(emetteurs):
        split = "test" if i < n_test else "val" if i < n_test + n_val else "train"
        splits.append({"emetteur": e, "secteur": secteur, "split": split})
splits = pd.DataFrame(splits)
splits.to_csv("data/splits.csv", index=False)
stats = stats.merge(splits[["emetteur", "split"]], on="emetteur")

# 2. Silver : pages exploitables des émetteurs d'entraînement et de validation (jamais du test)
stats["silver"] = (stats["a_tableau"] & (stats["colonnes_incompletes"] == 0)
                   & (stats["nb_lignes_verifiees"] >= 3))
silver = stats[stats["silver"] & stats["split"].isin(["train", "val"])]
silver[["doc_id", "page", "emetteur", "secteur", "periode", "split", "json", "image"]].to_csv(
    "data/silver.csv", index=False)

# 3. File d'annotation gold
gold = []
for split in ("test", "val"):
    pages = stats[(stats["split"] == split) & stats["candidate"]]
    for emetteur, g in pages.groupby("emetteur"):
        # des années différentes pour couvrir les changements de mise en page
        g = g.sort_values("periode")
        idx = np.linspace(0, len(g) - 1, num=min(PAGES_GOLD_PAR_EMETTEUR[split], len(g))).round().astype(int)
        for r in g.iloc[sorted(set(idx))].to_dict("records"):
            gold.append({**r, "raison": "evaluation"})

train = stats[(stats["split"] == "train") & stats["candidate"]].copy()
train["priorite"] = (
    train["sans_tableau_detecte"].astype(int) * 3
    + 
    (train["colonnes_incompletes"] > 0).astype(int) * 2
    + (train["nb_controles_ok"] < train["nb_controles"]).astype(int) * 2
    + (~train["fiable"]).astype(int)
)
train = train.sample(frac=1, random_state=GRAINE).sort_values("priorite", ascending=False)
train = train.groupby("emetteur").head(MAX_PAR_EMETTEUR_TRAIN).head(PAGES_GOLD_TRAIN)
for r in train.to_dict("records"):
    raison = "sans_tableau_detecte" if r["sans_tableau_detecte"] else \
             "colonnes_incompletes" if r["colonnes_incompletes"] > 0 else \
             "controles_en_echec" if r["nb_controles_ok"] < r["nb_controles"] else \
             "non_verifiable" if not r["fiable"] else "fiable"
    gold.append({**r, "raison": raison})

gold = pd.DataFrame(gold)
gold[["doc_id", "page", "emetteur", "secteur", "periode", "split", "raison", "json", "image"]].to_csv(
    "data/a_annoter.csv", index=False)

# Résumé
print("Émetteurs par split et secteur :")
print(splits.pivot_table(index="secteur", columns="split", values="emetteur", aggfunc="count", fill_value=0).to_string())
print(f"\nPages avec tableau : {stats['a_tableau'].sum()}")
print(f"Pages entièrement fiables          : {stats['fiable'].sum()}")
print(f"Pages silver (train+val)           : {len(silver)}")
print(f"  lignes de valeurs vérifiées       : {silver['nb_lignes_verifiees'].sum()}")
print(f"  mots utilisables pour la loss     : {silver['nb_mots_silver'].sum()} / {silver['nb_mots'].sum()}")
print(f"\nPages à annoter (gold) : {len(gold)}")
print(gold.groupby(["split", "raison"]).size().to_string())
print(f"\nDocuments au tableau en image (OCR plus tard) : {len(docs_image)}")
print("\nÉmetteurs de test (jamais vus à l'entraînement) :")
print(", ".join(splits.loc[splits["split"] == "test", "emetteur"]))