"""
Complète data/sources.csv à partir des noms de fichiers PDF du CMF :
  - emetteur  : nom canonique de la société
  - periode   : AAAA-Tq
  - a_verifier: raisons pour lesquelles une ligne doit être contrôlée à la main

Usage :
    python src/enrichir_sources.py data/sources.csv data/sources.csv
"""
import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

import pandas as pd

# ---------------------------------------------------------------------------
# Noms canoniques des émetteurs (variantes, fautes de frappe, sigles)
# ---------------------------------------------------------------------------
ALIAS = {
    "tunsair": "tunisair",
    "bt": "banque_de_tunisie",
    "nbl": "new_body_line",
    "cc": "carthage_cement",
    "carthage_cem": "carthage_cement",
    "cimentes_bizerte": "ciments_de_bizerte",
    "ciments_bizerte": "ciments_de_bizerte",
    "ciements_bizerte": "ciments_de_bizerte",
    "ciements_de_bizerte": "ciments_de_bizerte",
    "ciments_de_bizrte": "ciments_de_bizerte",
    "les_ciments_de_bizerte": "ciments_de_bizerte",
    "les_ciments_bizerte": "ciments_de_bizerte",
    "les_ciements_de_bizerte": "ciments_de_bizerte",
    "les_ciments_de_bierte": "ciments_de_bizerte",
    "les_ciments_de_bizrete": "ciments_de_bizerte",
    "wifak": "wifak_bank",
    "wib": "wifak_bank",
    "wifak_international_bank": "wifak_bank",
    "bna_bank": "bna",
    "bna_assurance": "bna_assurances",
    "placement_tunisie_sicaf": "placements_de_tunisie_sicaf",
    "placement_de_tunisie_sicaf": "placements_de_tunisie_sicaf",
    "placementde_tunisie_sicaf": "placements_de_tunisie_sicaf",
    "placements_tunisie_sicaf": "placements_de_tunisie_sicaf",
    "air_liquide_tunisie": "air_liquide",
    "tunisie_leasing_factoring": "tlf",
    "tunisie_leasing_et_factoring": "tlf",
    "tunisie_leasingfactoring": "tlf",
    "oth": "one_tech_holding",
    "dh": "delice_holding",
    "poulina_group_holding": "pgh",
    "monoprix": "snmvt",
    "snmvt_monoprix": "snmvt",
    "ennakl": "ennakl_automobiles",
    "ennakl_auto": "ennakl_automobiles",
    "euro_cycles": "eurocycles",
    "eurocyles": "eurocycles",
    "land_or": "landor",
    "tuinvest_sicar": "tuninvest_sicar",
    "tunivest_sicar": "tuninvest_sicar",
    "bhleasing": "bh_leasing",
    "telnet": "telnet_holding",
    "sah_lilas": "sah",
    "star_assu": "star",
    "assurances_maghrebia": "assurances_mag",
    "mag_vie": "assurances_mag_vie",
}

# Sigles probablement mal saisis : remplacés, mais signalés pour contrôle
ALIAS_INCERTAINS = {
    "alt": ("atl", "sigle 'alt' interprété comme ATL"),
    "thg": ("tgh", "sigle 'thg' interprété comme TGH"),
    "bh": ("bh_bank", "sigle 'bh' ambigu (BH Bank, BH Leasing ou BH Assurance ?)"),
}

# Mots à retirer pour isoler le nom de l'émetteur
MOTS_VIDES = {
    "indic", "ind", "indi", "iad", "indicateur", "indicateurs", "d", "dactivite",
    "du", "au", "vdef", "vkg", "en", "attente", "annule", "et", "remplace",
}

MOT_TRIM = r"(?:trimestre|trime|trim|tri|tim|trm|tr|t|emetrim|ertrim)"
ANNEE = r"(?P<y>\d{5}|\d{4}|\d{2})"

# 3_eme_trim_2026 / 2_trim_26 / 1_er_tim_2021 / 4_t_2020 / 2_tr_2024 / 4_emetrim_2025
RE_Q_PUIS_TRIM = re.compile(
    rf"_(?P<q>[1-4])_(?:(?:er|eme|e)_)?{MOT_TRIM}_(?:{ANNEE}_)?"
)
# t_3_2021 / q_4_2021 / tr_3_2020
RE_TRIM_PUIS_Q = re.compile(rf"_(?:t|q|tr)_(?P<q>[1-4])_{ANNEE}_")
# au_31_12_2021 / 31_mars_2021
MOIS_VERS_TRIM = {
    "mars": 1, "03": 1, "juin": 2, "06": 2, "sept": 3, "septembre": 3, "09": 3,
    "dec": 4, "decembre": 4, "12": 4,
}
RE_DATE = re.compile(
    r"_(?:30|31)_(?P<m>" + "|".join(MOIS_VERS_TRIM) + r")_(?P<y>\d{4})_"
)


def normaliser(nom_fichier):
    s = nom_fichier.lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"([a-z])(\d)", r"\1_\2", s)
    s = re.sub(r"(\d)([a-z])", r"\1_\2", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return f"_{s}_"


def annee_complete(y):
    if not y:
        return None
    if len(y) == 5:
        y = y[-4:]
    return int(y) if len(y) == 4 else 2000 + int(y)


def trouver_periode(s):
    """Renvoie (trimestre, annee, debut, fin, nb_correspondances)."""
    for regex, kind in ((RE_DATE, "date"), (RE_TRIM_PUIS_Q, "tq"), (RE_Q_PUIS_TRIM, "qt")):
        matches = list(regex.finditer(s))
        if matches:
            m = matches[0]
            q = MOIS_VERS_TRIM[m.group("m")] if kind == "date" else int(m.group("q"))
            return q, annee_complete(m.group("y")), m.start(), m.end(), len(matches)
    return None, None, None, None, 0


def nettoyer_emetteur(reste):
    tokens = [t for t in reste.split("_") if t and t not in MOTS_VIDES]
    while tokens and tokens[-1].isdigit():
        tokens.pop()
    while tokens and tokens[0].isdigit():
        tokens.pop(0)
    tokens = [t for t in tokens if not t.isdigit()]
    return "_".join(tokens)


def analyser(url):
    nom = Path(unquote(urlparse(url).path)).stem
    s = normaliser(nom)
    remarques = []

    q, annee, debut, fin, nb = trouver_periode(s)
    if q is None:
        emetteur = nettoyer_emetteur(s)
        remarques.append("periode absente du nom de fichier")
    else:
        if nb > 1:
            remarques.append("plusieurs periodes dans le nom")
        reste = s[:debut] + "_" + s[fin:]
        reste_sans_autres = RE_Q_PUIS_TRIM.sub("_", reste)
        emetteur = nettoyer_emetteur(reste_sans_autres)

    if "annule" in s and "remplace" in s:
        remarques.append("version annule-et-remplace")
    if "en_attente" in s:
        remarques.append("document marque 'en attente'")

    if emetteur in ALIAS_INCERTAINS:
        emetteur, note = ALIAS_INCERTAINS[emetteur]
        remarques.append(note)
    emetteur = ALIAS.get(emetteur, emetteur)
    if not emetteur:
        remarques.append("emetteur absent du nom de fichier")

    return pd.Series({
        "emetteur": emetteur,
        "trimestre": q,
        "annee": annee,
        "remarques": remarques,
    })


def main(entree, sortie):
    df = pd.read_csv(entree, dtype=str)
    avant = len(df)
    df = df[df["url"].str.contains("/indicateurs/", na=False)].drop_duplicates(subset="url")
    df = df.reset_index(drop=True)
    exclus = avant - len(df)

    infos = df["url"].apply(analyser)
    df["emetteur"] = infos["emetteur"]
    remarques = infos["remarques"].tolist()

    # Année absente : on reprend celle de la ligne précédente (même bloc sur la page CMF)
    annees = infos["annee"].copy()
    for i in range(len(df)):
        if pd.notna(infos.loc[i, "trimestre"]) and pd.isna(annees.iloc[i]):
            remarques[i].append("annee absente, deduite de la ligne precedente")
    annees = annees.ffill()

    df["periode"] = [
        f"{int(a)}-T{int(q)}" if pd.notna(q) and pd.notna(a) else ""
        for q, a in zip(infos["trimestre"], annees)
    ]

    # Doublons émetteur/période (copies _0, _1, versions corrigées...)
    cle = df["emetteur"] + "|" + df["periode"]
    doublon = cle.duplicated(keep=False) & (df["periode"] != "") & (df["emetteur"] != "")
    for i in df.index[doublon]:
        remarques[i].append("doublon emetteur/periode")

    df["a_verifier"] = [" ; ".join(r) for r in remarques]
    for col in ("type_doc", "date_publication", "texte_lien"):
        if col not in df.columns:
            df[col] = ""
    df["type_doc"] = df["type_doc"].fillna("indicateurs_trimestriels")

    colonnes = ["url", "emetteur", "type_doc", "periode", "date_publication", "texte_lien", "a_verifier"]
    df[colonnes].to_csv(sortie, index=False)

    ok = df[df["periode"] != ""]
    print(f"Lignes en entrée          : {avant}")
    print(f"Exclues (hors indicateurs): {exclus}")
    print(f"PDF retenus               : {len(df)}")
    print(f"Avec période reconnue     : {len(ok)}")
    print(f"Émetteurs distincts       : {df.loc[df['emetteur'] != '', 'emetteur'].nunique()}")
    print(f"Lignes à vérifier         : {(df['a_verifier'] != '').sum()}")
    print("\nPDF par année :")
    print(ok["periode"].str[:4].value_counts().sort_index().to_string())
    print("\nRaisons de vérification :")
    raisons = pd.Series([r for liste in remarques for r in liste])
    print(raisons.value_counts().to_string() if len(raisons) else "aucune")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/sources.csv",
         sys.argv[2] if len(sys.argv) > 2 else "data/sources.csv")