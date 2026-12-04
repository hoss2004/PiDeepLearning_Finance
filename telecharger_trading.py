"""
Copie en local les cours OHLC (ouverture, plus haut, plus bas, clôture, volume) depuis le dépôt du projet,
pour la page « Marché » du site InvestIQ. Les fichiers vont dans data/trading/ (ignoré par git).

    python telecharger_trading.py
"""
import json
import urllib.request
from pathlib import Path

REPO, BRANCHE = "hoss2004/PiDeepLearning_Finance", "Yassine"
DEST = Path(__file__).resolve().parent / "data" / "trading"
FICHIERS = {"data/Tunindex Historical Data 2010-2026.csv": "tunindex.csv",
            "data/raw/bvmt_kaggle/ALL_DATA.csv": "actions_2010_2022.csv"}
DOSSIER_2023 = "data/raw/bvmt_2023_2026/"


def lire(url):
    req = urllib.request.Request(url, headers={"User-Agent": "investiq"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def brut(chemin):
    return f"https://raw.githubusercontent.com/{REPO}/{BRANCHE}/{chemin.replace(' ', '%20')}"


def main():
    (DEST / "actions_2023_2026").mkdir(parents=True, exist_ok=True)
    for src, nom in FICHIERS.items():
        (DEST / nom).write_bytes(lire(brut(src)))
        print("ok", nom)
    arbre = json.loads(lire(f"https://api.github.com/repos/{REPO}/git/trees/{BRANCHE}?recursive=1"))["tree"]
    for t in arbre:
        if t["type"] == "blob" and t["path"].startswith(DOSSIER_2023) and t["path"].endswith(".csv"):
            (DEST / "actions_2023_2026" / Path(t["path"]).name).write_bytes(lire(brut(t["path"])))
    print("ok actions_2023_2026 :", len(list((DEST / "actions_2023_2026").glob("*.csv"))), "fichiers")


if __name__ == "__main__":
    main()
