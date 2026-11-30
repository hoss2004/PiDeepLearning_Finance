"""
Copie dans data/ les fichiers produits par les notebooks sur Kaggle (facultatif).

Les notebooks (dossier notebooks/) tournent sur Kaggle et y enregistrent leurs sorties sous forme de datasets.
Le site et la démo tournent sur un PC : ils ont besoin de ces sorties en local. Ce script les télécharge,
pour éviter de relancer toute la chaîne (≈ 1 h 30 de GPU pour l'étape LLM).

Prérequis : un compte Kaggle et sa clé API (https://www.kaggle.com/settings → API), puis
    python -m pip install kaggle
    python telecharger_donnees.py
"""
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

DATASETS = {
    "houssemchelbi/dividende-final": "data/dividende-final",      # notebook 06c+06d : dividendes, modèle retenu
    "houssemchelbi/bvmt-06c-dividende-rag": "data/rag",           # notebook 06c : passages et vecteurs du RAG
    "houssemchelbi/clean-data": "data/clean-data",                # notebook 02 : cours et liquidité 2025
}

api = KaggleApi()
api.authenticate()
racine = Path(__file__).resolve().parent
for ref, dossier in DATASETS.items():
    print(f"Téléchargement de {ref} → {dossier}")
    api.dataset_download_files(ref, path=str(racine / dossier), unzip=True, quiet=False)
print("Terminé.")
