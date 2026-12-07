"""
Télécharge le modèle du module 1 (Disclosure Reader, LayoutLMv3) depuis Hugging Face
dans module1_disclosure/modele_disclosure_reader/ (environ 480 Mo, une seule fois).

Usage, depuis la racine du projet :
    python telecharger_disclosure.py
    python telecharger_disclosure.py --repo autre_compte/autre_modele --token hf_xxx   (dépôt privé)
"""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "RakiaY/disclosure-reader-layoutlmv3"
DOSSIER = Path(__file__).resolve().parent / "module1_disclosure" / "modele_disclosure_reader"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default=REPO)
    p.add_argument("--token", default=None, help="jeton Hugging Face, seulement si le dépôt est privé")
    a = p.parse_args()
    if (DOSSIER / "config.json").exists():
        print(f"Modèle déjà présent : {DOSSIER}")
        return
    print(f"Téléchargement de {a.repo} ...")
    snapshot_download(repo_id=a.repo, local_dir=str(DOSSIER), token=a.token)
    print(f"OK : {DOSSIER}\nLancer le site : python -m uvicorn serveur:app --app-dir site --port 8600  puis /documents")


if __name__ == "__main__":
    main()
