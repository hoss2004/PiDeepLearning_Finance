"""
Copie en local les données du module « Actionnariat » (graphe des liens entre sociétés, cours, chocs, contagion)
depuis le dépôt du projet. Les fichiers vont dans data/ownership/ (ignoré par git), environ 86 Mo.

    python telecharger_actionnariat.py              # le nécessaire pour la page /actionnariat
    python telecharger_actionnariat.py --documents  # + l'index plein texte des documents (135 Mo, Git LFS)
"""
import json
import sys
import urllib.request
from pathlib import Path

REPO, BRANCHE = "hoss2004/PiDeepLearning_Finance", "Amine"
SOURCE = "bourse_web/data/ownership/"
DEST = Path(__file__).resolve().parent / "data" / "ownership"
LFS = {"ask/docs.sqlite"}                       # fichiers stockés avec Git LFS : servis par media.githubusercontent.com


def lire(url):
    req = urllib.request.Request(url, headers={"User-Agent": "investiq"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def main():
    documents = "--documents" in sys.argv
    arbre = json.loads(lire(f"https://api.github.com/repos/{REPO}/git/trees/{BRANCHE}?recursive=1"))["tree"]
    for t in arbre:
        if t["type"] != "blob" or not t["path"].startswith(SOURCE):
            continue
        rel = t["path"][len(SOURCE):]
        if rel in LFS and not documents:
            continue
        hote = "media.githubusercontent.com/media" if rel in LFS else "raw.githubusercontent.com"
        cible = DEST / rel
        cible.parent.mkdir(parents=True, exist_ok=True)
        cible.write_bytes(lire(f"https://{hote}/{REPO}/{BRANCHE}/{t['path']}"))
        print("ok", rel)
    print("Données installées dans", DEST)


if __name__ == "__main__":
    main()
