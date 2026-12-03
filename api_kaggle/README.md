# Kaggle Notebooks API

API locale (FastAPI) pour consulter vos notebooks Kaggle : liste, contenu, statut, sorties, téléchargement.

## Installation

```powershell
python -m pip install --user -r api_kaggle/requirements.txt
```

Identifiants Kaggle : `~/.kaggle/kaggle.json` ou variables `KAGGLE_USERNAME` / `KAGGLE_KEY`
(sur ce poste, ils sont déjà configurés).

## Lancement

```powershell
python -m uvicorn app:app --app-dir api_kaggle --host 127.0.0.1 --port 8000
```

Documentation interactive : http://127.0.0.1:8000/docs

## Routes

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/health` | Vérifie l'API et le compte Kaggle connecté |
| GET | `/notebooks?search=&page=&page_size=` | Liste vos notebooks (`mine=false&user=xxx` pour un autre compte) |
| GET | `/notebooks/{owner}/{slug}` | Métadonnées + cellules (code, markdown, sorties texte). `?include_outputs=false` pour alléger |
| GET | `/notebooks/{owner}/{slug}/status` | Statut de la dernière exécution enregistrée (`complete`, `running`, `error`, `unknown`…) |
| GET | `/notebooks/{owner}/{slug}/outputs` | Fichiers produits par la dernière exécution enregistrée |
| GET | `/notebooks/{owner}/{slug}/download` | Télécharge le `.ipynb` |

## Exemples

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/notebooks?search=dividende"
Invoke-RestMethod "http://127.0.0.1:8000/notebooks/houssemchelbi/le-dividende-llm-rag"
Invoke-RestMethod "http://127.0.0.1:8000/notebooks/houssemchelbi/rag-entrainement-model/status"
Invoke-RestMethod "http://127.0.0.1:8000/notebooks/houssemchelbi/diversifier-un-portefeuille-d-actions-tunisiennes/outputs"
```

## Remarque

`status` = `unknown` et `outputs` vide signifient que Kaggle n'a aucune version enregistrée
du notebook (il n'a été exécuté qu'en mode interactif). Faites **Save Version → Save & Run All**
sur Kaggle pour qu'ils soient disponibles via l'API.

L'API n'écoute que sur `127.0.0.1` : elle utilise votre clé Kaggle, ne l'exposez pas sur le réseau sans authentification.
